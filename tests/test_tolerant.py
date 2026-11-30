"""Boundary-tolerant counts: 2 px shift is a perfect relaxed match at r = 3, 5 px is not; empty -> NaN + flag."""

from __future__ import annotations

import math

import numpy as np
import torch

from dmgcd.tolerant import COUNT_NAMES, RELAXED_TARGETS, dilate, disk_kernel, relaxed_class_counts, relaxed_columns, relaxed_counts, relaxed_scores, scores_from_columns


def _square(shift: int = 0, size: int = 64) -> torch.Tensor:
    m = torch.zeros(1, size, size, dtype=torch.bool)
    m[0, 20:40, 20 + shift:40 + shift] = True
    return m


def _f1(pred: torch.Tensor, gt: torch.Tensor, r: int) -> tuple[float, dict]:
    c = relaxed_counts(pred, gt, torch.ones_like(gt), r)
    s = relaxed_scores(*(float(c[n][0]) for n in COUNT_NAMES))
    return s["F1_r"], s


def test_disk_kernel_and_dilation() -> None:
    k = disk_kernel(3)
    assert k.shape == (1, 1, 7, 7) and k.dtype == torch.float32 and int(k.sum()) == 29
    m = torch.zeros(1, 9, 9, dtype=torch.bool)
    m[0, 4, 4] = True
    d = dilate(m, 2)
    assert int(d.sum()) == 13 and bool(d[0, 4, 6]) and not bool(d[0, 6, 6])


def test_shift_2px_relaxed_perfect_strict_not() -> None:
    gt, pred = _square(0), _square(2)
    strict, _ = _f1(pred, gt, 0)
    relaxed, _ = _f1(pred, gt, 3)
    assert strict < 1.0 and relaxed == 1.0


def test_shift_5px_relaxed_below_one() -> None:
    relaxed, _ = _f1(_square(5), _square(0), 3)
    assert relaxed < 1.0


def test_empty_gives_nan_with_flags() -> None:
    empty = torch.zeros(1, 16, 16, dtype=torch.bool)
    f1, s = _f1(empty, empty, 3)
    assert math.isnan(f1) and s["undefined_P"] and s["undefined_R"]
    f1, s = _f1(_square(0, 64), torch.zeros(1, 64, 64, dtype=torch.bool), 3)
    assert math.isnan(f1) and not s["undefined_P"] and s["undefined_R"] and s["P_r"] == 0.0


def test_ignore_pixels_and_class_counts() -> None:
    gt = torch.zeros(2, 32, 32, dtype=torch.int64)
    gt[:, 5:15, 5:15] = 2
    gt[1, 20:30, 20:30] = 255
    pred = torch.zeros_like(gt)
    pred[:, 6:16, 5:15] = 2
    pred[1, 20:30, 20:30] = 3  # under ignore: not counted
    c = relaxed_class_counts(pred, gt, 3)
    assert c.shape == (2, len(RELAXED_TARGETS), 4)
    dmg, bld, destroyed = c[:, 1], c[:, 3], c[:, 2]
    assert torch.equal(dmg[0], dmg[1]) and int(destroyed[1, 1]) == 0
    assert int(dmg[0, 0]) == int(dmg[0, 1]) == 100 and int(dmg[0, 2]) == int(dmg[0, 3]) == 100
    assert torch.equal(bld, dmg)
    sums = dict(zip(relaxed_columns(), c.sum(0).reshape(-1).tolist()))
    res = scores_from_columns(sums)
    assert res["damaged"]["F1_r"] == 1.0 and math.isnan(res["intact"]["F1_r"])
    assert len(relaxed_columns()) == 16 and np.isfinite(res["building"]["F1_r"])
