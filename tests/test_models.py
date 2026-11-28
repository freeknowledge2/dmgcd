"""Models: output contract, shared-encoder validation, prior bias, input checks, registry."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from dmgcd.errors import ConfigMismatchError
from dmgcd.models import encoders as enc_mod
from dmgcd.models.decoder import UNetDecoder, gn_groups
from dmgcd.models.fusion import ConcatFusion, DiffConcatFusion
from dmgcd.models.registry import MODEL_REGISTRY, build_model


def _cfg(**kw: object) -> SimpleNamespace:
    base = {"model": "siamese_unet", "encoder": "resnet18", "pretrained": False, "shared_encoder": False, "fusion": "concat"}
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize("fusion", ["concat", "diffconcat"])
def test_output_shapes_and_channels_last(fusion: str) -> None:
    torch.manual_seed(0)
    model = build_model(_cfg(fusion=fusion), bldg_prior=0.1)
    pre, post = torch.randn(2, 3, 128, 128), torch.randn(2, 1, 128, 128)
    out = model(pre, post)
    assert tuple(out["loc"].shape) == (2, 1, 128, 128) and tuple(out["dmg"].shape) == (2, 3, 128, 128)
    conv = model.enc_pre.conv1.weight
    assert conv.is_contiguous(memory_format=torch.channels_last)


def test_loc_bias_is_prior_logit_and_range() -> None:
    model = build_model(_cfg(), bldg_prior=0.2)
    assert math.isclose(float(model.loc_head.bias.detach()), math.log(0.2 / 0.8), rel_tol=1e-6)
    for bad in (0.0005, 0.9995, 0.0, 1.0):
        with pytest.raises(ValueError, match="bldg_prior"):
            build_model(_cfg(), bldg_prior=bad)


def test_shared_encoder_validation() -> None:
    with pytest.raises(ConfigMismatchError, match="shared_encoder"):
        build_model(_cfg(shared_encoder=True), bldg_prior=0.1)
    model = build_model(_cfg(shared_encoder=True, in_chans_post=3), bldg_prior=0.1)
    assert model.enc_post is None
    out = model(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    assert tuple(out["dmg"].shape) == (1, 3, 64, 64)


def test_input_validation() -> None:
    model = build_model(_cfg(), bldg_prior=0.1)
    with pytest.raises(ValueError, match="divisible by 32"):
        model(torch.randn(1, 3, 48, 48), torch.randn(1, 1, 48, 48))
    with pytest.raises(ValueError, match="expected pre"):
        model(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    with pytest.raises(ValueError, match="differ"):
        model(torch.randn(2, 3, 64, 64), torch.randn(1, 1, 64, 64))


def test_registry_unknown_model() -> None:
    with pytest.raises(ConfigMismatchError, match="registered") as ei:
        build_model(_cfg(model="nope"), bldg_prior=0.1)
    assert ei.value.exit_code == 6 and "siamese_unet" in str(ei.value)
    assert "siamese_unet" in MODEL_REGISTRY


def test_encoder_reduction_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import timm

    class _Info:
        def channels(self) -> list[int]:
            return [32, 64, 128, 256, 512]

        def reduction(self) -> list[int]:
            return [4, 8, 16, 32, 32]

    class _Fake(torch.nn.Module):
        feature_info = _Info()

    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _Fake())
    with pytest.raises(ConfigMismatchError, match=r"\[4, 8, 16, 32, 32\]"):
        enc_mod.build_encoder("fake", 3, False)


def test_decoder_groups_and_fusions() -> None:
    assert gn_groups(16) == 16 and gn_groups(48) == 24 and gn_groups(256) == 32 and gn_groups(7) == 7
    dec = UNetDecoder([64, 64, 128, 256, 512])
    feats = [torch.randn(1, c, 64 // r, 64 // r) for c, r in zip([64, 64, 128, 256, 512], [2, 4, 8, 16, 32])]
    assert tuple(dec(feats).shape) == (1, 16, 64, 64)
    a, b = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
    assert tuple(ConcatFusion(8, 8, 8)(a, b).shape) == (1, 8, 4, 4)
    assert tuple(DiffConcatFusion(8, 8, 8)(a, b).shape) == (1, 8, 4, 4)
    with pytest.raises(ValueError):
        DiffConcatFusion(8, 4, 8)
