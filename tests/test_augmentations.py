"""GpuPairAugment on CPU: invariants per step, sub-pixel shift accuracy, determinism and resume."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from dmgcd.data.augmentations import (
    AugConfig,
    GpuPairAugment,
    apply_gamma,
    apply_haze,
    apply_post_shift,
    apply_speckle,
    load_aug_config,
    normalization_from_stats,
    sample_gamma,
)
from dmgcd.errors import ConfigMismatchError

STATS = {"scale": "uint8 [0, 255]", "optical": {"mean": [90.0, 85.0, 80.0], "std": [60.0, 55.0, 50.0]}, "sar": {"mean": [60.0], "std": [40.0]}}


def _batch(b: int = 4, s: int = 64, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pre = torch.randint(0, 256, (b, 3, s, s), generator=g, dtype=torch.uint8)
    post = torch.randint(0, 256, (b, 1, s, s), generator=g, dtype=torch.uint8)
    mask = torch.zeros(b, s, s, dtype=torch.int64)
    mask[:, 10:20, 30:44] = 1
    mask[:, 40:50, 5:15] = 3
    mask[:, 0, 0] = 255
    return {"pre": pre, "post": post, "mask": mask}


def _cfg(**probs: float) -> AugConfig:
    """Config with every random step off except those given (name -> p)."""
    c = AugConfig()
    for name in ("scale", "misreg", "photometric", "blur", "haze", "speckle", "sar_gain", "sar_blur"):
        getattr(c, name).p = 0.0
    for name, p in probs.items():
        getattr(c, name).p = p
    return c


def _aug(cfg: AugConfig, seed: int = 0, imagenet: bool = False) -> GpuPairAugment:
    return GpuPairAugment(cfg, STATS, use_imagenet_norm=imagenet, seed=seed, device="cpu")


def _denorm_pre(aug: GpuPairAugment, x: torch.Tensor) -> torch.Tensor:
    return x * aug.pre_std + aug.pre_mean


def test_eval_is_conversion_plus_normalisation_and_deterministic() -> None:
    b = _batch()
    aug = _aug(AugConfig(), imagenet=True)
    o1, o2 = aug(b, train=False), aug(b, train=False)
    assert torch.equal(o1["pre"], o2["pre"]) and torch.equal(o1["post"], o2["post"])
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    assert torch.allclose(o1["pre"], (b["pre"].float() / 255 - mean) / std, atol=1e-6)
    assert torch.allclose(o1["post"], (b["post"].float() / 255 - 60 / 255) / (40 / 255), atol=1e-5)
    assert torch.equal(o1["mask"], b["mask"])
    assert o1["pre"].is_contiguous(memory_format=torch.channels_last)
    assert o1["pre"].dtype == torch.float32 and o1["mask"].dtype == torch.int64


def test_photometry_and_speckle_leave_mask_bitwise_unchanged() -> None:
    b = _batch()
    aug = _aug(_cfg(photometric=1.0, blur=1.0, haze=1.0, speckle=1.0, sar_gain=1.0, sar_blur=1.0))
    out = aug(b, train=True)
    ref = _aug(AugConfig())(b, train=False)
    assert torch.equal(out["mask"], b["mask"])
    assert not torch.allclose(out["pre"], ref["pre"]) and not torch.allclose(out["post"], ref["post"])
    assert torch.isfinite(out["pre"]).all() and torch.isfinite(out["post"]).all()


def test_misregistration_moves_post_only() -> None:
    b = _batch()
    cfg = _cfg(misreg=1.0)
    out = _aug(cfg)(b, train=True)
    ref = _aug(cfg)(b, train=False)
    assert torch.equal(out["pre"], ref["pre"]) and torch.equal(out["mask"], b["mask"])
    assert not torch.equal(out["post"], ref["post"])
    dx, dy = out["aug_params"]["dx"], out["aug_params"]["dy"]
    assert (dx.abs() <= 4.0).all() and (dy.abs() <= 4.0).all() and (dx != 0).all()


def _phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    r = fb * np.conj(fa)
    corr = np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12)).real
    py, px = np.unravel_index(int(corr.argmax()), corr.shape)
    h, w = a.shape
    return float(px if px <= w // 2 else px - w), float(py if py <= h // 2 else py - h)


@pytest.mark.parametrize("dx,dy", [(4, 0), (-4, 3), (0, -2), (1, 1), (-3, -4), (2, -1)])
def test_post_shift_matches_phase_correlation(dx: int, dy: int) -> None:
    rng = np.random.default_rng(1)
    tex = rng.random((1, 1, 96, 96)).astype(np.float32)
    shifted = apply_post_shift(torch.from_numpy(tex), float(dx), float(dy)).numpy()[0, 0]
    ex, ey = _phase_shift(tex[0, 0], shifted)
    assert abs(ex - dx) < 0.5 and abs(ey - dy) < 0.5
    assert np.allclose(shifted[max(dy, 0) + 2 : 90, max(dx, 0) + 2 : 90],
                       tex[0, 0][max(dy, 0) + 2 - dy : 90 - dy, max(dx, 0) + 2 - dx : 90 - dx], atol=1e-5)


def test_shared_scale_keeps_mask_on_pre_and_fills_255() -> None:
    s = 64
    pre = torch.zeros(1, 3, s, s, dtype=torch.uint8)
    pre[:, :, 20:30, 36:46] = 255
    mask = torch.zeros(1, s, s, dtype=torch.int64)
    mask[:, 20:30, 36:46] = 2
    b = {"pre": pre, "post": pre[:, :1].clone(), "mask": mask}
    cfg = _cfg(scale=1.0)
    cfg.scale.min = cfg.scale.max = 0.8
    aug = _aug(cfg)
    out = aug(b, train=True)
    m = out["mask"][0]
    bright = _denorm_pre(aug, out["pre"])[0, 0] > 0.5
    assert (m[0, :] == 255).all() and (m[:, -1] == 255).all()  # zoom-out exposes outside -> ignore
    ys, xs = torch.nonzero(m == 2, as_tuple=True)
    by, bx = torch.nonzero(bright, as_tuple=True)
    assert abs(ys.float().mean() - by.float().mean()) < 1.0 and abs(xs.float().mean() - bx.float().mean()) < 1.0
    assert out["aug_params"]["scale"][0] == pytest.approx(0.8)


def test_state_dict_resume_reproduces_next_call() -> None:
    b = _batch(seed=3)
    a1 = _aug(AugConfig(), seed=0)
    a1(b, train=True)
    sd = copy.deepcopy(a1.state_dict())
    expected = a1(b, train=True)
    a2 = _aug(AugConfig(), seed=999)
    a2.load_state_dict(sd)
    got = a2(b, train=True)
    for k in ("pre", "post", "mask"):
        assert torch.equal(got[k], expected[k])
    for k, v in expected["aug_params"].items():
        assert torch.equal(got["aug_params"][k], v)
    assert a2.seed == 0


def test_all_steps_on_stay_finite_and_in_contract() -> None:
    b = _batch(b=3, s=48)
    out = _aug(_cfg(scale=1.0, misreg=1.0, photometric=1.0, blur=1.0, haze=1.0, speckle=1.0, sar_gain=1.0, sar_blur=1.0))(b, train=True)
    assert out["pre"].shape == (3, 3, 48, 48) and out["post"].shape == (3, 1, 48, 48) and out["mask"].shape == (3, 48, 48)
    assert torch.isfinite(out["pre"]).all() and torch.isfinite(out["post"]).all()
    assert set(torch.unique(out["mask"]).tolist()) <= {0, 1, 2, 3, 255}


def test_speckle_preserves_mean_intensity_and_gamma_sampler() -> None:
    g = torch.Generator().manual_seed(0)
    flat = torch.full((1, 1, 256, 256), 0.5)
    sp = apply_speckle(flat, 2.0, g)
    assert abs(float((sp**2).mean()) - 0.25) < 0.0125
    k = torch.full((200000,), 2.0)
    x = sample_gamma(k, torch.Generator().manual_seed(1))
    assert abs(float(x.mean()) - 2.0) < 0.03 and abs(float(x.var()) - 2.0) < 0.08
    assert torch.equal(x, sample_gamma(k, torch.Generator().manual_seed(1)))
    with pytest.raises(ValueError):
        sample_gamma(torch.tensor([0.5]), torch.Generator())


def test_public_photometric_helpers() -> None:
    x = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(apply_gamma(x, 1.0), x)
    assert torch.allclose(apply_haze(x, 0.0, torch.Generator().manual_seed(0)), x)
    hazy = apply_haze(x, 0.6, torch.Generator().manual_seed(0))
    assert (hazy >= x - 1e-6).all() and float(hazy.mean()) > float(x.mean())


def test_config_and_stats(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_aug_config(repo_root / "configs" / "aug.yaml")
    assert cfg.misreg.max_shift_px == 4.0 and cfg.loader.num_workers is None and cfg.sampler.chunk == 65536
    bad = tmp_path / "bad.yaml"
    bad.write_text("scale: {p: 1.5}\n", encoding="utf-8")
    with pytest.raises(ConfigMismatchError, match="scale.p"):
        load_aug_config(bad)
    norm = normalization_from_stats(STATS, use_imagenet_norm=False)
    assert norm["pre_mean"][0] == pytest.approx(90 / 255) and norm["post_std"][0] == pytest.approx(40 / 255)
    with pytest.raises(ConfigMismatchError):
        normalization_from_stats({"optical": {}}, use_imagenet_norm=False)
