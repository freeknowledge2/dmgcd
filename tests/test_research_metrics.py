"""dmgcd.research_metrics: protocol metrics vs hand counts and the official BRIGHT Evaluator, macro over events,
paired event-stratified cluster bootstrap (NumPy only, no torch)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from dmgcd.errors import DataIntegrityError
from dmgcd.research_metrics import (
    COUNT_COLUMNS,
    MIN_SUPPORT_PX,
    event_set,
    macro_event,
    paired_macro_bootstrap,
    per_event_metrics,
    research_metrics,
    research_metrics_batch,
    run_tiles,
    support_warnings,
)

C = np.array([[1000, 10, 0, 5], [20, 500, 30, 10], [5, 40, 60, 20], [2, 10, 8, 80]], dtype=np.int64)


def _f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn)


class OfficialEvaluator:
    """The formulas of ``bda_benchmark/util_func/metrics.py`` (ChenHongruixuan/BRIGHT, Apache-2.0), reduced to the
    methods the benchmark reports: IoU / mIoU on all pixels, Damage_F1_score on GT building pixels."""

    def __init__(self, conf: np.ndarray) -> None:
        self.confusion_matrix = conf.astype(np.float64)

    def Intersection_over_Union(self) -> np.ndarray:  # noqa: N802 (official name)
        cm = self.confusion_matrix
        return np.diag(cm) / (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm) + 1e-7)

    def Damage_F1_score(self) -> np.ndarray:  # noqa: N802
        cm = self.confusion_matrix
        tps = np.diag(cm)[1:]
        fns = cm.sum(axis=1)[1:] - tps
        fps = cm.sum(axis=0)[1:] - tps
        p = tps / (tps + fps + 1e-7)
        r = tps / (tps + fns + 1e-7)
        return 2 * p * r / (p + r + 1e-7)


def test_primary_metrics_match_hand_counts() -> None:
    m = research_metrics(C)
    tp = 60 + 20 + 8 + 80
    assert m["F1_any_damage"] == pytest.approx(_f1(tp, 30 + 10, 5 + 40 + 2 + 10))
    assert m["F1_destroyed"] == pytest.approx(_f1(80, 10 + 20, 2 + 10 + 8))
    assert m["F1_damaged_aux"] == pytest.approx(_f1(60, 30 + 8, 5 + 40 + 20))
    assert m["F1_intact"] == pytest.approx(_f1(500, 40 + 10, 20 + 30 + 10))
    assert m["F1_loc"] == pytest.approx(_f1(C[1:, 1:].sum(), C[0, 1:].sum(), C[1:, 0].sum()))
    assert m["FPR_any_damage"] == pytest.approx(40 / 560)
    assert (m["px_gt_any_damage"], m["px_gt_destroyed"], m["px_gt_building"]) == (225, 100, 785)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_official_metrics_match_bright_evaluator(seed: int) -> None:
    rng = np.random.default_rng(seed)
    gt, pr = rng.integers(0, 4, (96, 96)), rng.integers(0, 4, (96, 96))
    full = np.bincount(gt.ravel() * 4 + pr.ravel(), minlength=16).reshape(4, 4)
    m = research_metrics(full)
    ev = OfficialEvaluator(full)
    iou = ev.Intersection_over_Union()
    assert m["mIoU_official"] == pytest.approx(np.nanmean(iou), abs=1e-12)
    for k, name in enumerate(("IoU_background", "IoU_intact", "IoU_damaged", "IoU_destroyed")):
        assert m[name] == pytest.approx(iou[k], abs=1e-12)
    sel = gt > 0
    bld = np.bincount(gt[sel] * 4 + pr[sel], minlength=16).reshape(4, 4)
    f1 = OfficialEvaluator(bld).Damage_F1_score()
    assert m["F1_clf_official"] == pytest.approx(len(f1) / np.sum(1.0 / f1), abs=1e-9)


def test_undefined_without_gt_positives_and_zero_with_misses() -> None:
    c = np.zeros((4, 4))
    c[0, 0], c[1, 1], c[1, 3] = 100, 50, 5                       # no GT damaged/destroyed, 5 false "destroyed"
    m = research_metrics(c)
    assert math.isnan(m["F1_any_damage"]) and math.isnan(m["F1_destroyed"]) and math.isnan(m["F1_damaged_aux"])
    assert m["FPR_any_damage"] == pytest.approx(5 / 55)
    c[3, 0] = 10                                                  # destroyed buildings missed as background
    m = research_metrics(c)
    assert m["F1_destroyed"] == 0.0 and m["F1_any_damage"] == 0.0
    assert m["F1_clf_official"] == 0.0                           # a class F1 of 0 makes the official harmonic mean 0


def test_batch_equals_single_and_accepts_layouts() -> None:
    stack = np.stack([C, C * 2, np.eye(4, dtype=np.int64) * 7])
    batch = research_metrics_batch(stack.reshape(3, 16))
    for i in range(3):
        single = research_metrics(stack[i])
        for k, v in single.items():
            assert (math.isnan(v) and math.isnan(batch[k][i])) or v == pytest.approx(batch[k][i])
    with pytest.raises(DataIntegrityError):
        research_metrics(np.zeros((3, 3)))
    with pytest.raises(DataIntegrityError):
        research_metrics(-C)


def _tiles(rows: list[tuple[str, str, np.ndarray]]) -> pd.DataFrame:
    out = []
    for i, (event, raw, conf) in enumerate(rows):
        out.append({"tile_id": f"t{i}", "raw_id": raw, "event": event, **dict(zip(COUNT_COLUMNS, np.asarray(conf).reshape(16).tolist()))})
    return pd.DataFrame(out)


def _conf(intact: int, dmg: int, dmg_hit: float) -> np.ndarray:
    """A tile with ``intact`` intact and ``dmg`` destroyed GT pixels; ``dmg_hit`` share of the destroyed ones found."""
    c = np.zeros((4, 4), dtype=np.int64)
    c[0, 0] = 1000
    c[1, 1] = intact
    hit = int(round(dmg * dmg_hit))
    c[3, 3], c[3, 1] = hit, dmg - hit
    return c


def test_per_event_macro_and_support() -> None:
    big = MIN_SUPPORT_PX * 2
    df = _tiles([("e1", "e1_1", _conf(big, big, 0.5)), ("e1", "e1_2", _conf(big, big, 0.5)),
                 ("e2", "e2_1", _conf(big, big, 1.0)),
                 ("e3", "e3_1", _conf(big, 10, 1.0))])                   # e3: destroyed below the support threshold
    pe = per_event_metrics(df)
    assert list(pe["event"]) == ["e1", "e2", "e3"] and pe.loc[pe.event == "e1", "n_raw"].item() == 2
    assert event_set(pe, "F1_destroyed") == ["e1", "e2"]
    mac = macro_event(pe, "F1_destroyed")
    assert mac["n_events"] == 2 and mac["mean"] == pytest.approx((pe.F1_destroyed[0] + pe.F1_destroyed[1]) / 2)
    assert mac["per_event"]["e2"] == pytest.approx(1.0)
    warn = support_warnings(pe)
    assert any("excluded from the macro mean" in w and "e3" in w for w in warn)
    assert math.isnan(macro_event(pe, "F1_destroyed", events=[])["mean"])


def _model(hit: dict[str, float], noise: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(noise)
    rows = []
    for e, h in hit.items():
        for i in range(12):
            rows.append((e, f"{e}_{i}", _conf(20000, 15000, float(np.clip(h + rng.normal(0, 0.05), 0, 1)))))
    return _tiles(rows)


def test_paired_bootstrap_identical_better_and_mismatch() -> None:
    base = run_tiles("A_s0", _model({"e1": 0.4, "e2": 0.5}))
    same = paired_macro_bootstrap([base], [base], "F1_any_damage", n_boot=200)
    assert same["diff"] == 0.0 and same["ci_low"] == 0.0 and same["ci_high"] == 0.0 and same["events"] == ["e1", "e2"]
    better = [run_tiles("X_s0", _model({"e1": 0.8, "e2": 0.9}, 1)), run_tiles("X_s1", _model({"e1": 0.8, "e2": 0.9}, 2))]
    worse = [run_tiles("Y_s0", _model({"e1": 0.4, "e2": 0.5}, 3)), run_tiles("Y_s1", _model({"e1": 0.4, "e2": 0.5}, 4))]
    res = paired_macro_bootstrap(better, worse, "F1_destroyed", n_boot=300, seed=1)
    assert res["diff"] > 0.1 and res["ci_low"] > 0 and res["frac_positive"] == 1.0
    assert set(res["per_event_diff"]) == {"e1", "e2"} and all(v > 0 for v in res["per_event_diff"].values())
    assert set(res["x_per_run"]) == {"X_s0", "X_s1"}
    rev = paired_macro_bootstrap(worse, better, "F1_destroyed", n_boot=300, seed=1)
    assert rev["diff"] == pytest.approx(-res["diff"]) and rev["ci_high"] < 0
    other = run_tiles("Z_s0", _model({"e1": 0.4, "e3": 0.5}))
    with pytest.raises(DataIntegrityError):
        paired_macro_bootstrap([base], [other], "F1_any_damage", n_boot=10)
    with pytest.raises(DataIntegrityError):
        paired_macro_bootstrap([base], [base], "score", n_boot=10)


def test_bootstrap_resamples_within_events() -> None:
    """Every resample keeps every event (stratified): the macro value never becomes NaN."""
    rt = run_tiles("A_s0", _model({"e1": 0.4, "e2": 0.5, "e3": 0.6}))
    res = paired_macro_bootstrap([rt], [run_tiles("B_s0", _model({"e1": 0.5, "e2": 0.5, "e3": 0.5}, 7))], "F1_any_damage", n_boot=100)
    assert res["n_clusters"] == 36 and len(res["events"]) == 3 and math.isfinite(res["ci_low"])
    assert (res["n_boot"], res["n_boot_valid"], res["n_boot_incomplete"], res["n_boot_undefined"]) == (100, 100, 0, 0)
    assert res["n_boot_undefined_per_event"] == {"e1": 0, "e2": 0, "e3": 0}


def _one_positive_scene(event: str, n: int, hit: int) -> list[tuple[str, str, np.ndarray]]:
    """One scene with 20 000 destroyed pixels (``hit`` of them found) and ``n - 1`` scenes without any damage."""
    pos, neg = np.zeros((4, 4), dtype=np.int64), np.zeros((4, 4), dtype=np.int64)
    pos[3, 3], pos[3, 1] = hit, 20_000 - hit
    neg[1, 1] = 5_000
    return [(event, f"{event}_0", pos)] + [(event, f"{event}_{i}", neg) for i in range(1, n)]


def test_bootstrap_reports_replicates_with_undefined_events() -> None:
    """Both events have damage in one scene of two, so a replicate misses it with probability 1/4 per event."""
    x = run_tiles("X", _tiles(_one_positive_scene("e1", 2, 15_000) + _one_positive_scene("e2", 2, 5_000)))
    y = run_tiles("Y", _tiles(_one_positive_scene("e1", 2, 10_000) + _one_positive_scene("e2", 2, 10_000)))
    res = paired_macro_bootstrap([x], [y], "F1_any_damage", n_boot=4000, seed=3)
    per = res["n_boot_undefined_per_event"]
    assert res["n_boot"] == 4000 and res["n_boot_valid"] + res["n_boot_undefined"] == 4000
    assert per["e1"] + per["e2"] == res["n_boot_incomplete"] + 2 * res["n_boot_undefined"]
    for got, expected in ((per["e1"], 1 / 4), (per["e2"], 1 / 4), (res["n_boot_incomplete"], 3 / 8), (res["n_boot_undefined"], 1 / 16)):
        assert got / 4000 == pytest.approx(expected, abs=0.04)
    # e1 gains, e2 loses: a replicate that keeps one event estimates that event, so the interval spans both effects
    d = res["per_event_diff"]
    assert d["e1"] > 0 > d["e2"]
    assert res["ci_low"] == pytest.approx(d["e2"]) and res["ci_high"] == pytest.approx(d["e1"])


def test_bootstrap_without_any_defined_replicate_is_nan_not_zero() -> None:
    neg = np.zeros((4, 4), dtype=np.int64)
    neg[1, 1] = 5_000
    r = run_tiles("R", _tiles([("e1", "s0", neg), ("e1", "s1", neg)]))
    res = paired_macro_bootstrap([r], [r], "F1_any_damage", n_boot=50, events=["e1"])
    assert (res["n_boot"], res["n_boot_valid"], res["n_boot_incomplete"], res["n_boot_undefined"]) == (50, 0, 0, 50)
    assert math.isnan(res["diff"]) and math.isnan(res["ci_low"]) and math.isnan(res["p_boot"])


def test_run_tiles_rejects_scene_in_two_events() -> None:
    df = _tiles([("e1", "s1", C), ("e2", "s1", C)])
    with pytest.raises(DataIntegrityError):
        run_tiles("bad", df)
