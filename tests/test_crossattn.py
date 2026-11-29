"""Model B: CrossAttn-UNet (shapes, gradients, eval determinism, checkpoint round trip) and the ChangeMamba wrapper."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dmgcd.checkpoint import REQUIRED_KEYS, load_checkpoint, save_checkpoint
from dmgcd.errors import ConfigMismatchError, ModelUnavailableError
from dmgcd.models.changemamba_wrapper import ChangeMambaWrapper, changemamba_status, find_bda_class, parse_output_map
from dmgcd.models.crossattn_unet import BiCrossAttentionFusion, CrossAttnUNet, sincos_pe_2d
from dmgcd.models.registry import MODEL_REGISTRY, build_model
from dmgcd.models.siamese_unet import prior_logit

PRIOR = 0.19


def _cfg(**kw: object) -> SimpleNamespace:
    base = {"model": "crossattn_unet", "encoder": "convnext_tiny", "pretrained": False}
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture(scope="module")
def model() -> CrossAttnUNet:
    torch.manual_seed(0)
    return build_model(_cfg(), bldg_prior=PRIOR)


def _inputs(size: int, b: int = 1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pre = torch.randn(b, 3, size, size, generator=g).contiguous(memory_format=torch.channels_last)
    post = torch.randn(b, 1, size, size, generator=g).contiguous(memory_format=torch.channels_last)
    return pre, post


@pytest.mark.parametrize("size", [128, 512])
def test_shapes_cpu(model: CrossAttnUNet, size: int) -> None:
    model.eval()
    with torch.inference_mode():
        out = model(*_inputs(size))
    assert tuple(out["loc"].shape) == (1, 1, size, size) and tuple(out["dmg"].shape) == (1, 3, size, size)
    assert all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in out.values())
    assert out["loc"].is_contiguous(memory_format=torch.channels_last)


def test_registry_architecture_and_bias(model: CrossAttnUNet) -> None:
    assert MODEL_REGISTRY["crossattn_unet"] is CrossAttnUNet
    assert model.enc_channels == [32, 96, 192, 384, 768]
    assert isinstance(model.fusions[3], BiCrossAttentionFusion) and isinstance(model.fusions[4], BiCrossAttentionFusion)
    assert model.fusions[3].c == 384 and model.fusions[4].c == 768 and model.fusions[4].heads == 8
    assert torch.allclose(model.loc_head.bias, torch.tensor([prior_logit(PRIOR)]))
    names = [n for n, _ in model.named_parameters()]
    assert any(n.startswith("enc_pre.") for n in names) and any(n.startswith("enc_post.") for n in names)  # lr_encoder groups


def test_gradients_reach_every_parameter(model: CrossAttnUNet) -> None:
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(*_inputs(64, b=2))
    (out["loc"].float().mean() + out["dmg"].float().pow(2).mean()).backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing[:5]
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)


def test_eval_mode_is_deterministic(model: CrossAttnUNet) -> None:
    model.eval()
    x = _inputs(64, b=2, seed=3)
    with torch.inference_mode():
        a, b = model(*x), model(*x)
    assert torch.equal(a["loc"], b["loc"]) and torch.equal(a["dmg"], b["dmg"])


def test_checkpoint_round_trip_gives_identical_predictions(model: CrossAttnUNet, tmp_path: Path) -> None:
    model.eval()
    state = {k: None for k in REQUIRED_KEYS} | {"model": model.state_dict(), "step": 7, "config": {"model": "crossattn_unet"}}
    save_checkpoint(tmp_path / "best.pt", state)
    torch.manual_seed(123)  # a differently initialised twin
    twin = build_model(_cfg(), bldg_prior=0.5)
    twin.load_state_dict(load_checkpoint(tmp_path / "best.pt")["model"])
    twin.eval()
    x = _inputs(64, b=1, seed=5)
    with torch.inference_mode():
        a, b = model(*x), twin(*x)
    assert torch.equal(a["loc"], b["loc"]) and torch.equal(a["dmg"], b["dmg"])


def test_fusion_validation_and_pe() -> None:
    with pytest.raises(ConfigMismatchError):
        BiCrossAttentionFusion(100, heads=8)
    with pytest.raises(ConfigMismatchError):
        sincos_pe_2d(2, 2, 6)
    pe = sincos_pe_2d(4, 5, 16)
    assert pe.shape == (20, 16) and float(pe.abs().max()) <= 1.0
    assert len({tuple(r.tolist()) for r in pe}) == 20  # every position distinct
    f = BiCrossAttentionFusion(32, heads=8)
    out = f(torch.randn(2, 32, 3, 4), torch.randn(2, 32, 3, 4))
    assert out.shape == (2, 32, 3, 4)
    with pytest.raises(ValueError):
        f(torch.randn(2, 32, 3, 4), torch.randn(2, 32, 4, 4))


def test_resnet_encoder_is_rejected_with_clear_message() -> None:
    with pytest.raises(ConfigMismatchError, match="reductions"):
        CrossAttnUNet(_cfg(encoder="resnet18"), bldg_prior=PRIOR)


def test_inputs_not_divisible_by_32_rejected(model: CrossAttnUNet) -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        model(torch.randn(1, 3, 48, 48), torch.randn(1, 1, 48, 48))


@pytest.mark.gpu
def test_gpu_fp16_forward_backward_and_memory() -> None:
    from dmgcd.model_b_gate import fp16_steps

    res = fp16_steps(build_model(_cfg(), bldg_prior=PRIOR), batch=8, iters=3, device=torch.device("cuda:0"))
    print(f"crossattn_unet B=8 512^2 FP16: max_mem {res['max_mem_gb']:.2f} GB, {res['it_s']:.2f} it/s")
    assert res["non_finite"] == 0 and res["max_mem_gb"] < 15.0


# ------------------------------------------------------------------------------------------ ChangeMamba wrapper
_FAKE_BDA = '''
import torch
from torch import nn


class ChangeMambaBDA(nn.Module):
    """Stand-in with the ChangeMamba BDA interface: (pre, post) -> (loc 2-class logits, clf 5-class logits)."""

    def __init__(self, width=8):
        super().__init__()
        self.body = nn.Conv2d(6, width, 3, padding=1)
        self.main_clf = nn.Conv2d(width, 2, 1)
        self.aux_clf = nn.Conv2d(width, 5, 1)

    def forward(self, pre, post):
        h = torch.relu(self.body(torch.cat([pre, post], dim=1)))
        return self.main_clf(h), self.aux_clf(h)
'''

OUTPUT_MAP = {"loc": {"output": "0", "channels": [0, 1], "reduce": "diff", "bias_param": "main_clf.bias"},
              "dmg": {"output": "1", "channels": [2, 3, 4], "reduce": "none"}}


def _fake_root(tmp_path: Path, *, gate_status: str = "PASS", pin: bool = True) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git not available")
    root = tmp_path / "root"
    (root / "reports").mkdir(parents=True)
    (root / "reports" / "kernel_gate.json").write_text(json.dumps({"status": gate_status, "binding": True, "platform": "kaggle"}), encoding="utf-8")
    repo = root / "third_party" / "ChangeMamba"
    (repo / "fakecm_pkg").mkdir(parents=True)
    (repo / "fakecm_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "fakecm_pkg" / "bda_model.py").write_text(_FAKE_BDA, encoding="utf-8")
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    full_env = {**os.environ, **env}
    for cmd in (["git", "init", "-q"], ["git", "add", "."], ["git", "commit", "-q", "-m", "fake"]):
        subprocess.run(cmd, cwd=repo, check=True, env=full_env, capture_output=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if pin:
        (root / "third_party" / "CHANGEMAMBA_COMMIT").write_text(head + "\n", encoding="utf-8")
    return root


def test_changemamba_unavailable_in_this_repo() -> None:
    st = changemamba_status()
    assert not st.available
    assert any("kernel gate" in r or "not found" in r for r in st.reasons)
    with pytest.raises(ModelUnavailableError) as ei:
        ChangeMambaWrapper(SimpleNamespace(output_map=OUTPUT_MAP), bldg_prior=PRIOR)
    assert ei.value.exit_code == 2


def test_output_map_validation() -> None:
    with pytest.raises(ConfigMismatchError):
        parse_output_map(None)
    with pytest.raises(ConfigMismatchError, match="needs 3"):
        parse_output_map({"loc": OUTPUT_MAP["loc"], "dmg": {"output": "1", "channels": [1, 2]}})
    with pytest.raises(ConfigMismatchError, match="exactly 2"):
        parse_output_map({"loc": {"output": "0", "channels": [0, 1, 2], "reduce": "diff"}, "dmg": OUTPUT_MAP["dmg"]})
    assert parse_output_map(OUTPUT_MAP)["loc"]["reduce"] == "diff"


def test_find_bda_class_and_missing_class(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("class Other:\n    pass\nclass STMambaBDA(object):\n    x = 1\n", encoding="utf-8")
    module, cls, lines = find_bda_class(tmp_path)
    assert (module, cls) == ("pkg.m", "STMambaBDA") and lines == ["pkg/m.py:3:class STMambaBDA("]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ModelUnavailableError, match="no matches"):
        find_bda_class(empty)


def test_changemamba_wrapper_with_pinned_fake_repo(tmp_path: Path) -> None:
    root = _fake_root(tmp_path)
    st = changemamba_status(root)
    assert st.available, st.reasons
    wrapper = ChangeMambaWrapper(SimpleNamespace(output_map=OUTPUT_MAP, model_kwargs={"width": 4}), bldg_prior=PRIOR, root=root)
    assert wrapper.source["class"] == "ChangeMambaBDA"
    b = wrapper.net.main_clf.bias.detach()
    assert float(b[1] - b[0]) == pytest.approx(prior_logit(PRIOR))
    out = wrapper(torch.randn(2, 3, 32, 32), torch.randn(2, 1, 32, 32))
    assert tuple(out["loc"].shape) == (2, 1, 32, 32) and tuple(out["dmg"].shape) == (2, 3, 32, 32)


def test_changemamba_wrapper_rejects_failed_gate_and_unpinned_repo(tmp_path: Path) -> None:
    root = _fake_root(tmp_path, gate_status="FAIL", pin=False)
    st = changemamba_status(root)
    assert not st.available
    assert any("status FAIL" in r for r in st.reasons) and any("CHANGEMAMBA_COMMIT" in r for r in st.reasons)
    with pytest.raises(ModelUnavailableError):
        ChangeMambaWrapper(SimpleNamespace(output_map=OUTPUT_MAP), bldg_prior=PRIOR, root=root)
