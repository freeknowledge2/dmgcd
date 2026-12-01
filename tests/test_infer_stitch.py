"""Sliding-window inference equals a whole-scene forward pass in the interior (no seams), CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("rasterio")

from dmgcd.data.preprocess import normalize_optical, normalize_sar
from dmgcd.inference import Temperature, probs_from_logits
from dmgcd.infer import InferenceConfig, global_norm_params, hann_weights, run_inference, window_starts
from infer_helpers import NORM, ToyModel, toy_forward, write_pair


def test_window_starts_and_weights() -> None:
    assert window_starts(1300, 256, 192) == [0, 192, 384, 576, 768, 960, 1044]
    assert window_starts(200, 256, 192) == [0]
    assert window_starts(256, 256, 192) == [0]
    w = hann_weights(256)
    assert w.dtype == np.float32 and float(w.min()) == pytest.approx(1e-12, abs=1e-12) and float(w.max()) <= 1.0
    e = hann_weights(256, (True, False, True, False))
    assert float(e[0, 0]) == 1.0 and float(e[-1, -1]) == pytest.approx(1e-12, abs=1e-12)


def test_stitched_equals_whole_scene(tmp_path: Path) -> None:
    import rasterio

    pre_p, post_p = write_pair(tmp_path / "pair", 1300, 1700)
    model = ToyModel().eval()
    out = tmp_path / "out"
    cfg = InferenceConfig(tile=256, overlap=64, batch=4, debug_probs_npy=True)
    summary = run_inference(pre_p, post_p, toy_forward(model), out, norm=NORM, temperature=Temperature(), tau=0.5, track="R-noncommercial",
                            gsd_range=(0.5, 1.5), cfg=cfg)
    got = np.load(out / "probs_debug.npy")
    # reference: the same global normalisation, one forward pass over the whole scene
    with rasterio.open(pre_p) as pre, rasterio.open(post_p) as post:
        p_pre, p_post = global_norm_params(pre, post)
        a8, _ = normalize_optical(pre.read(), pre.nodata, p_pre)
        b8, _ = normalize_sar(post.read(), post.nodata, p_post)
    pre_n = (a8.astype(np.float32) / 255.0 - np.array(NORM["pre_mean"], np.float32).reshape(3, 1, 1)) / np.array(NORM["pre_std"], np.float32).reshape(3, 1, 1)
    post_n = (b8.astype(np.float32) / 255.0 - 0.5) / 0.2
    with torch.inference_mode():
        o = model(torch.from_numpy(pre_n)[None], torch.from_numpy(post_n)[None])
        q, s = probs_from_logits(o["loc"], o["dmg"])
    want = np.concatenate([q.numpy(), s[0].numpy()], axis=0)
    inner = (slice(None), slice(8, -8), slice(8, -8))
    assert got.shape == want.shape == (4, 1300, 1700)
    assert float(np.abs(got[inner] - want[inner]).max()) < 1e-3
    assert summary["windows"] == 7 * 9 and not any(out.glob("*.f32"))
    with rasterio.open(out / "damage_class.tif") as d:
        assert d.tags()["dmgcd_track"] == "R-noncommercial" and d.overviews(1) == [2, 4, 8] and d.nodata == 255
