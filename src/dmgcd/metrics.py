"""``DamageMetrics``: 4x4 confusion matrix on the GPU and xView2-style localisation/damage scores.

Prediction: ``0`` where ``sigmoid(loc) < tau``, otherwise ``argmax(dmg) + 1``. Pixels with GT 255 are ignored.
- IoU_c for classes 0..3, ``mIoU_4`` and ``mIoU_dmg`` (classes 1..3); a class with empty union -> nan
  (excluded from the means).
- ``F1_loc``: building (1..3) vs background on all valid pixels.
- ``F1_c`` (c = 1..3) on pixels whose GT is a building: TP = C[c,c], FP = sum_{g in 1..3, g != c} C[g,c],
  FN = sum_{p != c} C[c,p] (a missed building counts as FN of its class).
- ``F1_dmg`` = harmonic mean of F1_1..3 (eps = 1e-6); a class absent in both GT and prediction gets nan,
  is listed in ``absent_classes`` and F1_dmg uses the present classes only.
- ``score = 0.3 * F1_loc + 0.7 * F1_dmg``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

__all__ = ["DamageMetrics", "metrics_from_confusion"]

_EPS = 1e-6


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else math.nan


def metrics_from_confusion(conf: Tensor | Any) -> dict[str, Any]:
    """All scores from a 4x4 confusion matrix ``conf[gt, pred]`` (pixel counts)."""
    c = torch.as_tensor(conf, dtype=torch.float64).cpu()
    if tuple(c.shape) != (4, 4):
        raise ValueError(f"confusion matrix must be 4x4, got {tuple(c.shape)}")
    diag = torch.diagonal(c)
    union = c.sum(1) + c.sum(0) - diag
    iou = [float(diag[k] / union[k]) if union[k] > 0 else math.nan for k in range(4)]
    tp_loc = float(c[1:, 1:].sum())
    fp_loc = float(c[0, 1:].sum())
    fn_loc = float(c[1:, 0].sum())
    f1_loc = _f1(tp_loc, fp_loc, fn_loc)
    bld = c[1:, :]  # rows with GT building
    f1_c: list[float] = []
    absent: list[int] = []
    for k in (1, 2, 3):
        tp = float(c[k, k])
        gt_k = float(c[k, :].sum())
        pred_k = float(bld[:, k].sum())
        if gt_k == 0 and pred_k == 0:
            f1_c.append(math.nan)
            absent.append(k)
            continue
        f1_c.append(_f1(tp, pred_k - tp, gt_k - tp))
    present = [v for v in f1_c if not math.isnan(v)]
    f1_dmg = len(present) / sum(1.0 / (v + _EPS) for v in present) if present else math.nan
    f1_loc_v = 0.0 if math.isnan(f1_loc) else f1_loc
    f1_dmg_v = 0.0 if math.isnan(f1_dmg) else f1_dmg

    def _nanmean(vals: list[float]) -> float:
        ok = [v for v in vals if not math.isnan(v)]
        return sum(ok) / len(ok) if ok else math.nan

    return {
        "IoU": iou,
        "mIoU_4": _nanmean(iou),
        "mIoU_dmg": _nanmean(iou[1:]),
        "F1_loc": f1_loc,
        "F1_c": f1_c,
        "F1_dmg": f1_dmg,
        "absent_classes": absent,
        "f1_dmg_partial": bool(absent),
        "score": 0.3 * f1_loc_v + 0.7 * f1_dmg_v,
        "pixels": int(c.sum()),
    }


class DamageMetrics:
    """Accumulates a 4x4 int64 confusion matrix (``torch.bincount(gt*4 + pred, minlength=16)``).

    Args:
        num_classes: must be 4 (background + 3 damage levels).
        ignore_index: GT value excluded from the matrix.
        tau: localisation threshold on ``sigmoid(loc)``.
        device: where the matrix lives (the model's device; no host sync per batch).
    """

    def __init__(self, num_classes: int = 4, ignore_index: int = 255, tau: float = 0.5, device: str | torch.device = "cpu") -> None:
        if num_classes != 4:
            raise ValueError(f"DamageMetrics supports num_classes=4 only, got {num_classes}")
        if not 0.0 < tau < 1.0:
            raise ValueError(f"tau must be in (0, 1), got {tau}")
        self.num_classes = num_classes
        self.ignore_index = int(ignore_index)
        self.tau = float(tau)
        self.device = torch.device(device)
        self.conf = torch.zeros(16, dtype=torch.int64, device=self.device)

    def reset(self) -> None:
        """Zero the confusion matrix."""
        self.conf.zero_()

    @torch.no_grad()
    def predict(self, out: dict[str, Tensor]) -> Tensor:
        """Class map ``(B, H, W)`` int64 from logits."""
        loc = torch.sigmoid(out["loc"].float())[:, 0]
        dmg = out["dmg"].float().argmax(dim=1) + 1
        return torch.where(loc < self.tau, torch.zeros_like(dmg), dmg)

    @torch.no_grad()
    def update(self, out: dict[str, Tensor], mask: Tensor) -> None:
        """Add one batch (``mask`` int64 ``(B, H, W)`` with 0..3 and ``ignore_index``)."""
        pred = self.predict(out)
        gt = mask.to(pred.device)
        valid = gt != self.ignore_index
        idx = gt[valid].long() * 4 + pred[valid]
        self.conf += torch.bincount(idx, minlength=16).to(self.conf.device)

    def all_reduce(self) -> None:
        """Sum the matrix over DDP ranks (no-op without an initialised process group)."""
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.conf, op=dist.ReduceOp.SUM)

    def confusion(self) -> Tensor:
        """``(4, 4)`` matrix ``[gt, pred]`` on the CPU."""
        return self.conf.view(4, 4).cpu().clone()

    def compute(self) -> dict[str, Any]:
        """Scores of :func:`metrics_from_confusion` plus the confusion matrix as a nested list."""
        conf = self.confusion()
        res = metrics_from_confusion(conf)
        res["confusion"] = conf.tolist()
        return res
