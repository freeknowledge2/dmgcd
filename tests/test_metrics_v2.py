"""CPU tests of protocol 2.0 metrics (:mod:`dmgcd.metrics_v2`), cases required by Phase 01 task P01-5."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

from dmgcd.errors import DataIntegrityError
from dmgcd.metrics_v2 import (
    CalibrationHistogram,
    EventAccumulator,
    component_counts,
    confusion_from_arrays,
    event_table,
    f1_from_iou,
    iter_event_deltas,
    macro_summary,
    object_confusion,
    object_metrics,
    pixel_metrics_v2,
    validate_mask,
)


def _scene() -> np.ndarray:
    """64x64 GT: background, two intact, one damaged and one destroyed building (separated)."""
    g = np.zeros((64, 64), dtype=np.uint8)
    g[5:15, 5:15] = 1
    g[5:15, 30:40] = 1
    g[30:40, 5:15] = 2
    g[30:40, 30:40] = 3
    return g


def test_perfect_prediction() -> None:
    g = _scene()
    m = pixel_metrics_v2(confusion_from_arrays(g, g))
    for k in ("F1_intact", "F1_damaged", "F1_destroyed", "F1_loc", "F1_any_damage"):
        assert m[k] == pytest.approx(1.0)
    assert m["mIoU_official"] == pytest.approx(1.0, abs=1e-6)
    assert m["FP_bg_DD_rate"] == 0.0 and m["FPR_intact_to_DD"] == 0.0
    om = object_metrics(object_confusion(g, g)[0])
    assert om["objF1_DD"] == pytest.approx(1.0)


def test_all_background_prediction() -> None:
    g = _scene()
    m = pixel_metrics_v2(confusion_from_arrays(g, np.zeros_like(g)))
    assert m["F1_damaged"] == 0.0 and m["F1_destroyed"] == 0.0 and m["F1_loc"] == 0.0
    assert m["FP_bg_DD_rate"] == 0.0
    oc, _ = object_confusion(g, np.zeros_like(g))
    assert oc[1:, 0].sum() == 4                  # every object missed
    assert object_metrics(oc)["obj_missed_rate"] == 1.0


def test_all_intact_prediction() -> None:
    g = _scene()
    m = pixel_metrics_v2(confusion_from_arrays(g, np.ones_like(g)))
    assert m["F1_damaged"] == 0.0 and m["F1_destroyed"] == 0.0
    assert m["F1_intact"] > 0 and m["FPR_intact_to_DD"] == 0.0


def test_all_damaged_prediction_penalised_on_background() -> None:
    g = _scene()
    m = pixel_metrics_v2(confusion_from_arrays(g, np.full_like(g, 2)))
    # recall 1 but precision tiny: FP counted on background and on the other classes
    assert m["R_damaged"] == 1.0
    assert m["P_damaged"] == pytest.approx(100 / g.size)
    assert m["FP_bg_DD_rate"] == 1.0 and m["FPR_intact_to_DD"] == 1.0


def test_false_damage_outside_buildings_lowers_ef1() -> None:
    g = _scene()
    p = g.copy()
    p[50:60, 50:60] = 2                           # damage predicted on pure background
    m_clean = pixel_metrics_v2(confusion_from_arrays(g, g))
    m_fp = pixel_metrics_v2(confusion_from_arrays(g, p))
    assert m_fp["F1_damaged"] < m_clean["F1_damaged"]
    assert m_fp["FP_bg_DD_rate"] > 0
    # the 1.x metric on GT-building pixels does not see this error
    assert m_fp["F1_any_damage"] == pytest.approx(1.0)


def test_missing_class_is_nan_not_zero() -> None:
    g = _scene()
    g[g == 3] = 1
    m = pixel_metrics_v2(confusion_from_arrays(g, g))
    assert math.isnan(m["F1_destroyed"])
    assert m["IoU_destroyed"] == 0.0            # upstream formula: 0/(0+eps)


def test_ignore_pixels_dropped_and_invalid_values_rejected() -> None:
    g = _scene()
    g[0:4, :] = 255
    p = np.full_like(g, 3)
    c = confusion_from_arrays(g, p)
    assert c.sum() == (g != 255).sum()
    bad = g.copy()
    bad[0, 0] = 7
    with pytest.raises(DataIntegrityError):
        validate_mask(bad)
    with pytest.raises(DataIntegrityError):
        confusion_from_arrays(_scene(), np.full((64, 64), 4))


def test_f1_equals_dice_of_iou_on_all_pixels() -> None:
    rng = np.random.default_rng(0)
    g = rng.integers(0, 4, size=(128, 128))
    p = rng.integers(0, 4, size=(128, 128))
    m = pixel_metrics_v2(confusion_from_arrays(g, p))
    for k in ("damaged", "destroyed", "intact"):
        assert m[f"F1_{k}"] == pytest.approx(f1_from_iou(m[f"IoU_{k}"]), rel=1e-6)


def test_minimal_support_and_event_aggregation_with_guard() -> None:
    acc = EventAccumulator()
    g = _scene()
    acc.add("ev_a", g, g)                         # 1 damaged + 1 destroyed component
    g_nodmg = np.zeros((64, 64), dtype=np.uint8)
    g_nodmg[5:15, 5:15] = 1
    p_nodmg = g_nodmg.copy()
    p_nodmg[40:50, 40:50] = 3                     # false alarm in an event without damage
    acc.add("ev_b", g_nodmg, p_nodmg)
    rows = event_table(acc, min_components=1)
    s = macro_summary(rows)
    assert s["n_events_primary"] == 1 and s["events_excluded"] == ["ev_b"]
    assert s["eF1_DD"] == pytest.approx(1.0)
    assert s["FAR_DD_noDamageEvents"] == pytest.approx(100 / g_nodmg.size)
    # raising the support threshold excludes every event, eF1-DD becomes NaN and both events enter the guard
    s2 = macro_summary(event_table(acc, min_components=2))
    assert math.isnan(s2["eF1_DD"]) and s2["n_events_excluded"] == 2
    with pytest.raises(DataIntegrityError):
        event_table(acc, min_components=0)


def test_event_macro_weights_events_equally() -> None:
    acc = EventAccumulator()
    big = np.zeros((128, 128), dtype=np.uint8)
    big[10:110, 10:110] = 2
    pred_big = big.copy()
    acc.add("big", big, pred_big)                 # F1_damaged 1.0, large event
    small = np.zeros((64, 64), dtype=np.uint8)
    small[10:20, 10:20] = 2
    acc.add("small", small, np.zeros_like(small)) # F1_damaged 0.0
    s = macro_summary(event_table(acc, min_components=1))
    assert s["eF1_DD"] == pytest.approx(0.5)


def test_tile_boundary_building_counts_and_exclusion() -> None:
    g = np.zeros((32, 32), dtype=np.uint8)
    g[10:20, 24:32] = 2                           # building cut by the right edge
    g[2:6, 2:6] = 1
    oc, info = object_confusion(g, g)
    assert info["n_objects"] == 2 and info["n_border"] == 1
    oc2, info2 = object_confusion(g, g, exclude_border=True)
    assert info2["n_objects"] == 1 and info2["n_excluded_border"] == 1
    # the same building split into two tiles becomes two components (documented overcount)
    left, right = g[:, :28], g[:, 28:]
    assert component_counts(left)[2] + component_counts(right)[2] == 2


def test_touching_buildings_same_class_merge_different_class_split() -> None:
    g = np.zeros((32, 32), dtype=np.uint8)
    g[5:10, 5:10] = 2
    g[5:10, 10:15] = 2                            # touches the first, same class -> one component
    g[20:25, 5:10] = 2
    g[20:25, 10:15] = 3                           # touches, different class -> two components
    cc = component_counts(g)
    assert cc[2] == 2 and cc[3] == 1
    inst = np.zeros_like(g, dtype=np.int32)
    inst[5:10, 5:10], inst[5:10, 10:15], inst[20:25, 5:10], inst[20:25, 10:15] = 1, 2, 3, 4
    _, info = object_confusion(g, g, instances=inst)
    assert info["n_objects"] == 4                 # instance labels replace the component proxy


def test_shifted_prediction_degrades_pixel_more_than_object() -> None:
    g = _scene()
    p = np.roll(g, 3, axis=1)                     # 3-pixel shift of the whole map
    m = pixel_metrics_v2(confusion_from_arrays(g, p))
    om = object_metrics(object_confusion(g, p)[0])
    assert m["F1_damaged"] < 1.0
    assert om["objF1_damaged"] == pytest.approx(1.0)  # majority vote inside the footprint still right


def test_object_vote_conditional_ignores_background() -> None:
    g = np.zeros((16, 16), dtype=np.uint8)
    g[2:12, 2:12] = 3
    p = np.zeros_like(g)
    p[2:5, 2:12] = 3                              # 30% destroyed, 70% background
    oc_cond, _ = object_confusion(g, p, conditional=True)
    oc_all, _ = object_confusion(g, p, conditional=False)
    assert oc_cond[3, 3] == 1 and oc_all[3, 0] == 1


def test_calibration_histogram_ece() -> None:
    h = CalibrationHistogram(n_bins=10)
    prob = np.zeros((4, 2, 2))
    prob[2] = 0.95
    prob[0] = 0.05
    t = np.array([[2, 2], [2, 0]])               # 3 of 4 correct at confidence 0.95
    h.update(prob, t)
    assert h.ece() == pytest.approx(abs(0.75 - 0.95))
    h2 = CalibrationHistogram(n_bins=10)
    h2.merge(h)
    assert h2.ece() == pytest.approx(h.ece())
    assert math.isnan(CalibrationHistogram().ece())


def test_iter_event_deltas() -> None:
    rx = [{"event": "a", "eF1_DD": 0.5}, {"event": "b", "eF1_DD": math.nan}]
    ry = [{"event": "a", "eF1_DD": 0.3}, {"event": "b", "eF1_DD": 0.1}]
    assert iter_event_deltas(rx, ry) == {"a": pytest.approx(0.2)}


def _official_iou(conf: np.ndarray) -> np.ndarray:
    """Formula of ``Evaluator.Intersection_over_Union`` (BRIGHT @ 59269142), restated independently."""
    return np.diag(conf) / (conf.sum(axis=1) + conf.sum(axis=0) - np.diag(conf) + 1e-7)


def test_parity_with_official_iou_formula() -> None:
    rng = np.random.default_rng(1)
    g = rng.integers(0, 4, size=(64, 64))
    p = rng.integers(0, 4, size=(64, 64))
    c = confusion_from_arrays(g, p)
    m = pixel_metrics_v2(c)
    ref = _official_iou(c.astype(np.float64))
    assert [m["IoU_background"], m["IoU_intact"], m["IoU_damaged"], m["IoU_destroyed"]] == pytest.approx(ref.tolist())
    assert m["mIoU_official"] == pytest.approx(float(np.nanmean(ref)))


def _upstream_evaluator():  # pragma: no cover - only with a local clone
    ref = os.environ.get("DMGCD_BRIGHT_REF")
    if not ref:
        return None
    path = Path(ref) / "bda_benchmark" / "util_func" / "metrics.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("bright_metrics_ref", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.Evaluator


def test_parity_with_upstream_evaluator_when_clone_available() -> None:
    evaluator_cls = _upstream_evaluator()
    if evaluator_cls is None:
        pytest.skip("set DMGCD_BRIGHT_REF to a ChenHongruixuan/BRIGHT clone to run the upstream parity check")
    rng = np.random.default_rng(2)
    g = rng.integers(0, 4, size=(96, 96))
    g[:5] = 255
    p = rng.integers(0, 4, size=(96, 96))
    ev = evaluator_cls(num_class=4)
    ev.add_batch(g, p)
    m = pixel_metrics_v2(confusion_from_arrays(g, p))
    up = ev.Intersection_over_Union()
    assert [m["IoU_background"], m["IoU_intact"], m["IoU_damaged"], m["IoU_destroyed"]] == pytest.approx(up.tolist())
    assert m["mIoU_official"] == pytest.approx(float(ev.Mean_Intersection_over_Union()))
    # upstream Damage_F1_score is defined on GT-building pixels only: a different metric, compared for the record
    gb = g[(g >= 1) & (g <= 3)]
    pb = p[(g >= 1) & (g <= 3)]
    ev2 = evaluator_cls(num_class=4)
    ev2.add_batch(gb, pb)
    f1_bld = ev2.Damage_F1_score()
    assert f1_bld[1] >= m["F1_damaged"] - 1e-9   # removing background FP can only raise class F1
