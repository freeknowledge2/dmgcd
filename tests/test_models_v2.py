"""CPU tests of the campaign-I model zoo (B-REDUCED, M1 dual ResNet-34 UNet, M2 DamageFormer) and its losses."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from dmgcd.errors import ConfigMismatchError, DataIntegrityError
from dmgcd.io_utils import sha256_file
from dmgcd.v2.models import (BrightUNetV2, DamageFormerV2, DualResNet34UNet, build_model, count_parameters,
                             load_encoder_weights, loss_for, normalise_pair)

ROOT = Path(__file__).resolve().parents[1]


def _batch(b: int, size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pre = torch.randint(0, 256, (b, 3, size, size), dtype=torch.uint8, generator=g)
    post = torch.randint(0, 256, (b, 1, size, size), dtype=torch.uint8, generator=g)
    mask = torch.randint(0, 4, (b, size, size), generator=g)
    mask[:, :3] = 255
    return pre, post, mask


@pytest.mark.parametrize("name", ["bright_unet", "dual_r34_unet", "damageformer"])
def test_forward_backward_shapes_and_finite_loss(name: str) -> None:
    torch.manual_seed(0)
    model = build_model({"model": name})
    pre, post, mask = _batch(2, 96)
    out = model(pre, post)
    assert out["dmg"].shape == (2, 4, 96, 96)
    if name == "damageformer":
        assert out["loc"].shape == (2, 2, 96, 96)
    loss = loss_for(name, out, mask)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not no_grad, f"parameters without gradient: {no_grad[:5]}"


def test_parameter_counts() -> None:
    counts = {n: count_parameters(build_model({"model": n})) for n in ("bright_unet", "dual_r34_unet", "damageformer")}
    for n in ("bright_unet", "dual_r34_unet"):
        assert counts[n]["total"] == counts[n]["trainable"]
    df = counts["damageformer"]
    assert df["total"] == 67_035_082  # 2x Swin-T (incl. unused norm + ImageNet head) + fusion and heads, as upstream
    unused = 2 * (2 * 768 + 768 * 1000 + 1000)  # final LayerNorm + classifier of both swin_t, frozen
    assert df["trainable"] == df["total"] - unused
    enc = count_parameters(DualResNet34UNet().enc_pre)["total"]
    assert enc == 21_284_672  # ResNet-34 without fc (timm features_only)
    assert 2 * enc < counts["dual_r34_unet"]["total"] < 2 * enc + 6_000_000


def test_normalisation_matches_upstream_formula() -> None:
    pre = torch.full((1, 3, 4, 4), 128, dtype=torch.uint8)
    post = torch.full((1, 1, 4, 4), 50, dtype=torch.uint8)
    a, b = normalise_pair(pre, post)
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    assert torch.allclose(a, (128 - mean) / std) and torch.allclose(b, (50 - mean) / std)
    with pytest.raises(DataIntegrityError):
        normalise_pair(pre.float(), post)
    with pytest.raises(DataIntegrityError):
        normalise_pair(pre, post.expand(-1, 3, -1, -1).contiguous())


def test_damageformer_loss_has_aux_loc_term() -> None:
    torch.manual_seed(1)
    out = {"dmg": torch.randn(2, 4, 16, 16), "loc": torch.randn(2, 2, 16, 16)}
    t = torch.randint(0, 4, (2, 16, 16))
    assert loss_for("damageformer", out, t) > loss_for("dual_r34_unet", out, t)
    assert torch.equal(loss_for("dual_r34_unet", out, t), loss_for("bright_unet", out, t))


def test_encoder_weights_loading_with_sha(tmp_path: Path) -> None:
    import timm

    torch.manual_seed(3)
    src = timm.create_model("resnet34", pretrained=False)  # full classifier model, as fetched (fc dropped on load)
    f = tmp_path / "r34.pth"
    torch.save(src.state_dict(), f)
    digest = sha256_file(f)
    m = DualResNet34UNet(encoder_weights=str(f), encoder_weights_sha256=digest)
    for enc in (m.enc_pre, m.enc_post):
        assert torch.equal(enc.conv1.weight, src.conv1.weight) and torch.equal(enc.layer4[2].conv2.weight, src.layer4[2].conv2.weight)
    assert m.enc_pre.conv1.weight.data_ptr() != m.enc_post.conv1.weight.data_ptr()  # separate weights per modality
    assert [i["unexpected"] for i in m.weights_info] == [[], []]
    with pytest.raises(DataIntegrityError):
        DualResNet34UNet(encoder_weights=str(f), encoder_weights_sha256="0" * 64)
    partial = {k: v for k, v in src.state_dict().items() if not k.startswith("layer4")}
    torch.save(partial, tmp_path / "partial.pth")
    with pytest.raises(DataIntegrityError):
        load_encoder_weights(DualResNet34UNet().enc_pre, tmp_path / "partial.pth", None, drop_prefixes=("fc.",))
    with pytest.raises(DataIntegrityError):
        DualResNet34UNet(encoder_weights=str(tmp_path / "missing.pth"))


def test_swin_weights_loading(tmp_path: Path) -> None:
    from torchvision.models import swin_t

    torch.manual_seed(4)
    src = swin_t(weights=None)
    f = tmp_path / "swin.pth"
    torch.save(src.state_dict(), f)
    m = DamageFormerV2(encoder_weights=str(f), encoder_weights_sha256=sha256_file(f))
    for enc in (m.encoder_1, m.encoder_2):
        for k, v in src.state_dict().items():
            assert torch.equal(enc.swin_transformer.state_dict()[k], v), k


def test_build_model_guards() -> None:
    with pytest.raises(ConfigMismatchError):
        build_model({"model": "dinov3"})
    with pytest.raises(ConfigMismatchError):
        build_model({"model": "bright_unet", "encoder_weights": "x.pth"})
    assert isinstance(build_model({}), BrightUNetV2)


def test_grad_checkpoint_matches_plain_forward_backward() -> None:
    torch.manual_seed(5)
    a = DamageFormerV2()
    b = DamageFormerV2(grad_checkpoint=True)
    b.load_state_dict(a.state_dict())
    pre, post, mask = _batch(1, 64, seed=2)
    torch.manual_seed(9)  # Swin stochastic depth draws random numbers in train mode
    la = loss_for("damageformer", a(pre, post), mask)
    torch.manual_seed(9)
    lb = loss_for("damageformer", b(pre, post), mask)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-6)
    ga = a.encoder_1.swin_transformer.features[0][0].weight.grad
    gb = b.encoder_1.swin_transformer.features[0][0].weight.grad
    assert torch.allclose(ga, gb, atol=1e-5, rtol=1e-4)


@pytest.mark.slow
def test_crop_640_forward_backward_dual_r34() -> None:
    torch.manual_seed(6)
    m = build_model({"model": "dual_r34_unet"})
    pre, post, mask = _batch(1, 640)
    out = m(pre, post)
    assert out["dmg"].shape == (1, 4, 640, 640)
    loss_for("dual_r34_unet", out, mask).backward()


@pytest.mark.slow
def test_crop_640_forward_backward_damageformer() -> None:
    torch.manual_seed(7)
    m = build_model({"model": "damageformer", "grad_checkpoint": True})
    pre, post, mask = _batch(1, 640)
    out = m(pre, post)
    assert out["dmg"].shape == (1, 4, 640, 640) and out["loc"].shape == (1, 2, 640, 640)
    loss_for("damageformer", out, mask).backward()


def test_damageformer_equals_upstream() -> None:
    """Same weights -> same outputs as ``bda_benchmark/model/DamageFormer.py`` (swin_t enum bug patched in the test)."""
    ref = os.environ.get("DMGCD_BRIGHT_REF")
    if not ref:
        pytest.skip("set DMGCD_BRIGHT_REF to a ChenHongruixuan/BRIGHT clone at the locked commit")
    path = Path(ref) / "bda_benchmark" / "model" / "DamageFormer.py"
    spec = importlib.util.spec_from_file_location("upstream_damageformer", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    from torchvision.models import swin_t

    mod.swin_t = lambda weights=None, **kw: swin_t(weights=None, **kw)  # upstream passes the enum class (TypeError)
    torch.manual_seed(8)
    up = mod.DamageFormer().eval()
    ours = DamageFormerV2().eval()
    ours.load_state_dict(up.state_dict(), strict=True)
    pre, post, _ = _batch(2, 96, seed=3)
    a, b = normalise_pair(pre, post)
    with torch.no_grad():
        loc, dam = up(a, b)
        out = ours(pre, post)
    assert torch.allclose(out["loc"], loc, atol=1e-5) and torch.allclose(out["dmg"], dam, atol=1e-5)
