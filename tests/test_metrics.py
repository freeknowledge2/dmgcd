"""DamageMetrics vs sklearn.metrics.confusion_matrix and hand-written formulas (20 random cases)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix

from dmgcd.metrics import DamageMetrics, metrics_from_confusion


def _logits_for(pred: np.ndarray) -> dict[str, torch.Tensor]:
    """Logits whose decoded prediction equals ``pred`` (0..3) with tau = 0.5."""
    b, h, w = pred.shape
    loc = np.where(pred > 0, 3.0, -3.0).astype(np.float32)[:, None]
    dmg = np.full((b, 3, h, w), -2.0, np.float32)
    for c in (1, 2, 3):
        dmg[:, c - 1][pred == c] = 2.0
    return {"loc": torch.from_numpy(loc).half(), "dmg": torch.from_numpy(dmg).half()}


def _manual(cm: np.ndarray) -> dict[str, float]:
    tp = cm[1:, 1:].sum()
    fp = cm[0, 1:].sum()
    fn = cm[1:, 0].sum()
    f1_loc = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else math.nan
    f1s = []
    for c in (1, 2, 3):
        tpc = cm[c, c]
        fpc = cm[1:, c].sum() - tpc
        fnc = cm[c, :].sum() - tpc
        f1s.append(math.nan if cm[c, :].sum() == 0 and cm[1:, c].sum() == 0 else 2 * tpc / (2 * tpc + fpc + fnc))
    present = [v for v in f1s if not math.isnan(v)]
    f1_dmg = len(present) / sum(1 / (v + 1e-6) for v in present)
    return {"F1_loc": f1_loc, "F1_dmg": f1_dmg, "F1_c": f1s, "score": 0.3 * f1_loc + 0.7 * f1_dmg}


@pytest.mark.parametrize("case", range(20))
def test_against_sklearn_and_formulas(case: int) -> None:
    rng = np.random.default_rng(case)
    b, h, w = 2, 16, 16
    gt = rng.choice([0, 1, 2, 3, 255], size=(b, h, w), p=[0.4, 0.2, 0.15, 0.15, 0.1])
    pred = np.where(rng.random((b, h, w)) < 0.6, np.where(gt == 255, 0, gt), rng.integers(0, 4, (b, h, w)))
    m = DamageMetrics(device="cpu")
    for i in range(b):  # two updates accumulate
        m.update(_logits_for(pred[i : i + 1]), torch.from_numpy(gt[i : i + 1]).long())
    valid = gt != 255
    ref = confusion_matrix(gt[valid], pred[valid], labels=[0, 1, 2, 3])
    assert np.array_equal(m.confusion().numpy(), ref)
    res = m.compute()
    man = _manual(ref)
    assert math.isclose(res["F1_loc"], man["F1_loc"], rel_tol=1e-9)
    assert math.isclose(res["F1_dmg"], man["F1_dmg"], rel_tol=1e-9)
    assert math.isclose(res["score"], man["score"], rel_tol=1e-9)
    for a, e in zip(res["F1_c"], man["F1_c"]):
        assert (math.isnan(a) and math.isnan(e)) or math.isclose(a, e, rel_tol=1e-9)
    diag = np.diag(ref)
    iou = diag / (ref.sum(0) + ref.sum(1) - diag)
    assert np.allclose(res["IoU"], iou) and math.isclose(res["mIoU_4"], iou.mean()) and math.isclose(res["mIoU_dmg"], iou[1:].mean())


def test_absent_class_and_reset() -> None:
    cm = np.array([[50, 2, 1, 0], [3, 20, 2, 0], [1, 2, 10, 0], [0, 0, 0, 0]])
    res = metrics_from_confusion(cm)
    assert math.isnan(res["F1_c"][2]) and res["absent_classes"] == [3] and res["f1_dmg_partial"]
    f1 = [v for v in res["F1_c"] if not math.isnan(v)]
    assert math.isclose(res["F1_dmg"], 2 / sum(1 / (v + 1e-6) for v in f1))
    m = DamageMetrics()
    m.update(_logits_for(np.ones((1, 4, 4), np.int64)), torch.ones(1, 4, 4, dtype=torch.long))
    assert int(m.confusion().sum()) == 16
    m.reset()
    assert int(m.confusion().sum()) == 0
    m.all_reduce()  # no process group: no-op


def test_tau_threshold() -> None:
    m = DamageMetrics(tau=0.5)
    out = {"loc": torch.tensor([[[[0.1, -0.1]]]]), "dmg": torch.tensor([[[[1.0, 1.0]], [[0.0, 0.0]], [[0.0, 0.0]]]])}
    assert m.predict(out).tolist() == [[[1, 0]]]
    with pytest.raises(ValueError):
        DamageMetrics(tau=1.0)
