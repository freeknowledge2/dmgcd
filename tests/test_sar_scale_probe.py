"""dmgcd.data.sar_scale_probe: the heuristic separates simulated linear-amplitude and dB 8-bit stretches (no torch)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dmgcd.data.sar_scale_probe import AMPLITUDE_SKEW_MIN, DB_SKEW_MAX, summarise, tile_stats, verdict
from dmgcd.errors import DataIntegrityError


def _scene(rng: np.random.Generator, looks: float, sigma: float, db: bool, n: int = 128) -> np.ndarray:
    texture = rng.lognormal(0.0, sigma, (n, n))
    intensity = texture * rng.gamma(looks, 1.0 / looks, (n, n))
    x = 10.0 * np.log10(intensity) if db else np.sqrt(intensity)
    lo, hi = np.percentile(x, [1, 99])
    return np.clip(1 + (x - lo) / (hi - lo) * 254, 1, 255).astype(np.uint8)


@pytest.mark.parametrize("db", [False, True])
def test_simulated_scales_are_classified(db: bool) -> None:
    rng = np.random.default_rng(0)
    rows, hist = [], np.zeros(256, dtype=np.int64)
    for i in range(12):
        t = _scene(rng, looks=float(rng.uniform(1, 4)), sigma=float(rng.uniform(0.5, 1.5)), db=db)
        hist += np.bincount(t.reshape(-1), minlength=256)
        rows.append({"tile_id": f"t{i}", "event": "e1" if i % 2 else "e2", **tile_stats(t)})
    res = summarise(rows, hist)
    assert res["verdict"] == ("DB_LIKE" if db else "LINEAR_AMPLITUDE_LIKE")
    assert res["recommended_sar_aug_mode"] == ("physical_db" if db else "legacy")
    assert res["n_tiles"] == 12 and set(res["per_event"]) == {"e1", "e2"} and len(res["histogram"]) == 256
    assert res["percentiles"]["p1"] <= res["percentiles"]["p50"] <= res["percentiles"]["p99"]


def test_verdict_thresholds_and_edge_cases() -> None:
    assert verdict(AMPLITUDE_SKEW_MIN) == "LINEAR_AMPLITUDE_LIKE" and verdict(DB_SKEW_MAX) == "DB_LIKE"
    assert verdict(0.5) == "UNDETERMINED" and verdict(math.nan) == "UNDETERMINED"
    s = tile_stats(np.zeros((8, 8), dtype=np.uint8))
    assert s["n_valid"] == 0 and math.isnan(s["skew_v"])
    with pytest.raises(DataIntegrityError):
        summarise([{"tile_id": "t", "event": "e", **s}], np.zeros(256, dtype=np.int64))
