"""Boundary-tolerant (relaxed) pixel counts: a prediction within ``r`` pixels of the ground truth counts as a hit.

Optical pre and SAR post images are co-registered only to a few pixels, and building outlines in the BRIGHT masks
are drawn on the optical image; strict pixel F1 therefore also measures the registration error. The relaxed
F1 with a disk of radius ``r`` (3 px by default) separates "found the building" from "drew its outline
exactly".

* ``dilate(m, r)``: disk dilation by ``F.conv2d`` with a float32 disk kernel (padding ``r``) ``> 0``.
* :func:`relaxed_counts`: ``tp_p = |pred ∧ dil(gt) ∧ valid|``, ``n_pred = |pred ∧ valid|``,
  ``tp_r = |gt ∧ dil(pred) ∧ valid|``, ``n_gt = |gt ∧ valid|`` per sample.
* :func:`relaxed_scores`: ``P_r = tp_p / n_pred``, ``R_r = tp_r / n_gt``, ``F1_r`` (harmonic mean); a zero
  denominator gives NaN plus a flag (``undefined_P`` / ``undefined_R``), never an exception.
* :func:`relaxed_class_counts`: the counts for classes 1..3 and for "building" (1 ∪ 2 ∪ 3) of a 4-class
  prediction, as a ``(B, 4, 4)`` tensor ``[target, (tp_p, n_pred, tp_r, n_gt)]`` with targets in
  :data:`RELAXED_TARGETS` order.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "RELAXED_TARGETS",
    "COUNT_NAMES",
    "disk_kernel",
    "dilate",
    "relaxed_counts",
    "relaxed_scores",
    "relaxed_class_counts",
    "relaxed_columns",
    "scores_from_columns",
]

RELAXED_TARGETS = ("intact", "damaged", "destroyed", "building")
COUNT_NAMES = ("tp_p", "n_pred", "tp_r", "n_gt")


def disk_kernel(r: int, device: torch.device | str = "cpu") -> Tensor:
    """``(1, 1, 2r+1, 2r+1)`` float32 kernel, 1 inside the disk ``x² + y² <= r²``.

    Raises:
        ValueError: ``r < 0``.
    """
    if r < 0:
        raise ValueError(f"dilation radius must be >= 0, got {r}")
    c = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    disk = (c.view(-1, 1) ** 2 + c.view(1, -1) ** 2 <= r * r).to(torch.float32)
    return disk.view(1, 1, 2 * r + 1, 2 * r + 1)


def dilate(mask: Tensor, r: int) -> Tensor:
    """Disk dilation of a boolean ``(B, H, W)`` mask (zero padding outside the image)."""
    if mask.ndim != 3:
        raise ValueError(f"mask must be (B, H, W), got {tuple(mask.shape)}")
    if r == 0:
        return mask.bool()
    k = disk_kernel(r, mask.device)
    out = F.conv2d(mask.to(torch.float32).unsqueeze(1), k, padding=r)
    return out.squeeze(1) > 0


def relaxed_counts(pred_c: Tensor, gt_c: Tensor, valid: Tensor, r: int = 3) -> dict[str, Tensor]:
    """Per-sample relaxed counts of one binary target.

    Args:
        pred_c, gt_c, valid: boolean ``(B, H, W)``.
        r: tolerance radius in pixels.

    Returns:
        ``{"tp_p", "n_pred", "tp_r", "n_gt"}``, each an int64 ``(B,)`` tensor.

    Raises:
        ValueError: shapes differ or are not ``(B, H, W)``.
    """
    if not (pred_c.shape == gt_c.shape == valid.shape) or pred_c.ndim != 3:
        raise ValueError(f"pred {tuple(pred_c.shape)}, gt {tuple(gt_c.shape)}, valid {tuple(valid.shape)} must all be (B, H, W)")
    p, g, v = pred_c.bool(), gt_c.bool(), valid.bool()
    dims = (1, 2)
    return {
        "tp_p": (p & dilate(g, r) & v).sum(dims).to(torch.int64),
        "n_pred": (p & v).sum(dims).to(torch.int64),
        "tp_r": (g & dilate(p, r) & v).sum(dims).to(torch.int64),
        "n_gt": (g & v).sum(dims).to(torch.int64),
    }


def relaxed_scores(tp_p: float, n_pred: float, tp_r: float, n_gt: float) -> dict[str, Any]:
    """``P_r``, ``R_r``, ``F1_r`` from (summed) relaxed counts; NaN + flag where a denominator is 0."""
    p = float(tp_p) / float(n_pred) if n_pred > 0 else math.nan
    r = float(tp_r) / float(n_gt) if n_gt > 0 else math.nan
    if math.isnan(p) or math.isnan(r):
        f1 = math.nan
    else:
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"P_r": p, "R_r": r, "F1_r": f1, "undefined_P": n_pred <= 0, "undefined_R": n_gt <= 0}


def relaxed_class_counts(pred: Tensor, gt: Tensor, r: int = 3, ignore_index: int = 255) -> Tensor:
    """Relaxed counts of classes 1..3 and of "building" for 4-class maps ``pred``, ``gt`` ``(B, H, W)``.

    Pixels with ``gt == ignore_index`` are not valid.

    Returns:
        int64 ``(B, 4, 4)``: ``[:, t, :]`` = ``(tp_p, n_pred, tp_r, n_gt)`` of target ``RELAXED_TARGETS[t]``.
    """
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"pred {tuple(pred.shape)} and gt {tuple(gt.shape)} must both be (B, H, W)")
    valid = gt != ignore_index
    gt_v = torch.where(valid, gt, torch.zeros_like(gt))
    out = []
    for k in (1, 2, 3):
        c = relaxed_counts(pred == k, gt_v == k, valid, r)
        out.append(torch.stack([c[n] for n in COUNT_NAMES], dim=1))
    c = relaxed_counts(pred > 0, gt_v > 0, valid, r)
    out.append(torch.stack([c[n] for n in COUNT_NAMES], dim=1))
    return torch.stack(out, dim=1)


def relaxed_columns() -> list[str]:
    """Per-tile column names of :func:`relaxed_class_counts` (``r_<target>_<count>``), in tensor order."""
    return [f"r_{t}_{n}" for t in RELAXED_TARGETS for n in COUNT_NAMES]


def scores_from_columns(sums: dict[str, float] | Any) -> dict[str, dict[str, Any]]:
    """``{target: relaxed_scores}`` from summed per-tile ``r_*`` columns (a mapping or a pandas Series)."""
    out = {}
    for t in RELAXED_TARGETS:
        vals = [float(np.asarray(sums[f"r_{t}_{n}"])) for n in COUNT_NAMES]
        out[t] = relaxed_scores(*vals)
    return out

