"""sar_aug_mode (research protocol, gate G2): legacy is the default and unchanged, none skips SAR radiometry,
physical_db works in the dB domain with the legacy random draws."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dmgcd.data.augmentations import (
    SAR_AUG_MODES,
    AugConfig,
    GpuPairAugment,
    apply_gain_db,
    apply_speckle,
    apply_speckle_db,
    gaussian_blur_linear_db,
    load_aug_config,
)
from dmgcd.errors import ConfigMismatchError

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STATS = {"scale": "uint8 [0, 255]", "optical": {"mean": [90.0, 85.0, 80.0], "std": [60.0, 55.0, 50.0]}, "sar": {"mean": [60.0], "std": [40.0]}}


def _batch(b: int = 6, s: int = 32, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {"pre": torch.randint(0, 256, (b, 3, s, s), generator=g, dtype=torch.uint8),
            "post": torch.randint(1, 256, (b, 1, s, s), generator=g, dtype=torch.uint8),
            "mask": torch.zeros(b, s, s, dtype=torch.int64)}


def _cfg(mode: str, geometry: bool = False, **sar_p: float) -> AugConfig:
    c = AugConfig(sar_aug_mode=mode)
    if not geometry:
        for name in ("scale", "misreg", "photometric", "blur", "haze"):
            getattr(c, name).p = 0.0
    for name, p in sar_p.items():
        getattr(c, name).p = p
    return c


def _aug(cfg: AugConfig, seed: int = 0) -> GpuPairAugment:
    return GpuPairAugment(cfg, STATS, use_imagenet_norm=False, seed=seed, device="cpu")


def test_default_is_legacy_and_shipped_aug_yaml_unchanged() -> None:
    assert SAR_AUG_MODES == ("legacy", "physical_db", "none")
    assert AugConfig().sar_aug_mode == "legacy"
    assert load_aug_config(CONFIGS / "aug.yaml").sar_aug_mode == "legacy"
    assert load_aug_config(CONFIGS / "aug_noshift.yaml").sar_aug_mode == "legacy"
    assert load_aug_config(CONFIGS / "aug_sar_none.yaml").sar_aug_mode == "none"
    db = load_aug_config(CONFIGS / "aug_sar_physical_db.yaml")
    assert db.sar_aug_mode == "physical_db" and db.sar_db_span == 30.0
    base = load_aug_config(CONFIGS / "aug.yaml")
    for variant in (db, load_aug_config(CONFIGS / "aug_sar_none.yaml")):
        for name in ("scale", "misreg", "photometric", "speckle", "sar_gain", "sar_blur", "loader"):
            assert getattr(variant, name) == getattr(base, name), name


def test_invalid_mode_and_span_rejected() -> None:
    with pytest.raises(ConfigMismatchError):
        AugConfig(sar_aug_mode="decibel")
    with pytest.raises(ConfigMismatchError):
        AugConfig(sar_db_span=0.0)


def test_legacy_mode_bit_identical_to_default() -> None:
    b = _batch()
    o1 = _aug(AugConfig(), seed=3)(b, train=True)
    o2 = _aug(AugConfig(sar_aug_mode="legacy"), seed=3)(b, train=True)
    assert torch.equal(o1["post"], o2["post"]) and torch.equal(o1["pre"], o2["pre"])


def test_none_leaves_post_untouched() -> None:
    b = _batch()
    aug = _aug(_cfg("none", speckle=1.0, sar_gain=1.0, sar_blur=1.0))
    out = aug(b, train=True)
    ref = aug(b, train=False)
    assert torch.equal(out["post"], ref["post"])
    for k in ("speckle_looks", "sar_gain_db", "sar_blur_sigma"):
        assert torch.equal(out["aug_params"][k], torch.zeros(6))


def test_physical_db_draws_like_legacy() -> None:
    """Same selection and parameters as legacy for the same seed; the generator ends in the same state."""
    b = _batch()
    leg = _aug(_cfg("legacy", geometry=True, speckle=0.5, sar_gain=0.5, sar_blur=0.5), seed=7)
    phy = _aug(_cfg("physical_db", geometry=True, speckle=0.5, sar_gain=0.5, sar_blur=0.5), seed=7)
    ol, op = leg(b, train=True), phy(b, train=True)
    for k in ("speckle_looks", "sar_gain_db", "sar_blur_sigma", "dx", "scale"):
        assert torch.equal(ol["aug_params"][k], op["aug_params"][k]), k
    assert torch.equal(leg.generator.get_state(), phy.generator.get_state())
    assert not torch.equal(ol["post"], op["post"])


def test_db_gain_is_additive_and_speckle_matches_log_of_legacy_gamma() -> None:
    x = torch.full((2, 1, 8, 8), 0.5)
    y = apply_gain_db(x, torch.tensor([3.0, -6.0]), 30.0)
    assert torch.allclose(y[0], torch.full_like(y[0], 0.6)) and torch.allclose(y[1], torch.full_like(y[1], 0.3))
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    amp = apply_speckle(torch.full((1, 1, 16, 16), 0.25), 2.0, g1)          # sqrt(0.0625 * G)
    db = apply_speckle_db(torch.full((1, 1, 16, 16), 0.5), 2.0, g2, 30.0)    # 0.5 + 10 log10(G) / 30
    gamma = (amp / 0.25) ** 2
    ok = (amp < 1.0) & (db > 0.0) & (db < 1.0)
    assert torch.allclose(db[ok], (0.5 + 10.0 * torch.log10(gamma) / 30.0)[ok], atol=1e-4)


def test_db_blur_keeps_constant_image_and_range() -> None:
    x = torch.full((1, 1, 16, 16), 0.4)
    assert torch.allclose(gaussian_blur_linear_db(x, torch.tensor([1.0]), 30.0), x, atol=1e-5)
    r = torch.rand(2, 1, 16, 16, generator=torch.Generator().manual_seed(0))
    y = gaussian_blur_linear_db(r, torch.tensor([0.8, 1.2]), 30.0)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
