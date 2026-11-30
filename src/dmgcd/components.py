"""Component-level evaluation per tile (CPU, ``scipy.ndimage.label``, 8-connectivity).

BRIGHT masks have about 211 thousand connected components for more than 380 thousand buildings (authors' count):
adjacent buildings merge into one component. All "per-building" numbers here are therefore **component**
metrics and are reported as ``component_*``, never ``building_*``.

Rules (one tile at a time):

* GT component = 8-connected region of ``gt ∈ {1, 2, 3}`` (``255`` = ignore is not part of any component);
  its class is the mode of its GT values (ties -> the lower class).
* It is **detected** when at least 50 % of its pixels have ``pred >= 1``; the predicted class is then the mode
  of ``pred`` over its pixels with ``pred >= 1`` (ties -> the lower class), otherwise ``0`` (missed).
* ``touches_tile_border``: any pixel in the first/last row or column. Border and interior components are
  counted separately (tiles cut buildings at their edges).
* False component = 8-connected region of ``pred >= 1`` on valid pixels (``gt != 255``) without any pixel of
  GT building; its class is the mode of ``pred``.

Output per tile (:class:`ComponentCounts`): confusion GT{1,2,3} x pred{0,1,2,3} and false components per
class, both split into border / interior, plus the number and median area of GT components (the
``small_components`` tag of the error gallery).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "LOCATIONS",
    "ComponentCounts",
    "tile_components",
    "component_columns",
    "counts_to_row",
    "sum_component_columns",
    "component_metrics",
]

LOCATIONS = ("border", "interior")
_STRUCT = np.ones((3, 3), dtype=np.int32)


@dataclass
class ComponentCounts:
    """Component counts of one tile.

    Attributes:
        conf: int64 ``(2, 3, 4)`` = ``[location, gt class - 1, pred class]`` (location 0 border, 1 interior).
        false: int64 ``(2, 3)`` = ``[location, pred class - 1]`` false components.
        n_gt: number of GT components.
        median_area: median pixel area of the GT components (NaN without components).
    """

    conf: np.ndarray
    false: np.ndarray
    n_gt: int
    median_area: float


def _touches_border(labels: np.ndarray, n: int) -> np.ndarray:
    """Boolean ``(n + 1,)``: label touches the first/last row/column (index 0 = background)."""
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    out = np.zeros(n + 1, dtype=bool)
    out[np.unique(edge)] = True
    out[0] = False
    return out


def _mode_per_label(labels: np.ndarray, values: np.ndarray, n: int, num_values: int, where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(mode, count)`` of ``values`` per label over the pixels selected by ``where`` (ties -> lower value)."""
    lab = labels[where].astype(np.int64)
    val = values[where].astype(np.int64)
    hist = np.bincount(lab * num_values + val, minlength=(n + 1) * num_values).reshape(n + 1, num_values)
    return hist.argmax(axis=1), hist.sum(axis=1)


def tile_components(gt: np.ndarray, pred: np.ndarray, ignore_index: int = 255) -> ComponentCounts:
    """Component counts of one tile (``gt`` and ``pred`` int ``(H, W)``, classes 0..3, ``gt`` may hold 255).

    Raises:
        ValueError: shapes differ, not 2-D, or ``pred`` outside 0..3.
    """
    from scipy import ndimage

    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.shape != pred.shape or gt.ndim != 2:
        raise ValueError(f"gt {gt.shape} and pred {pred.shape} must both be (H, W)")
    if pred.size and (pred.min() < 0 or pred.max() > 3):
        raise ValueError(f"pred values must be in 0..3, got {int(pred.min())}..{int(pred.max())}")
    valid = gt != ignore_index
    bld = valid & (gt >= 1) & (gt <= 3)
    conf = np.zeros((2, 3, 4), dtype=np.int64)
    false = np.zeros((2, 3), dtype=np.int64)

    labels, n = ndimage.label(bld, structure=_STRUCT)
    median_area = math.nan
    if n:
        gt_cls, area = _mode_per_label(labels, gt, n, 4, bld)
        p_cls, p_cnt = _mode_per_label(labels, pred, n, 4, bld & (pred >= 1))
        border = _touches_border(labels, n)
        ids = np.arange(1, n + 1)
        detected = p_cnt[ids] * 2 >= area[ids]
        pred_cls = np.where(detected, p_cls[ids], 0)
        loc = np.where(border[ids], 0, 1)
        np.add.at(conf, (loc, gt_cls[ids] - 1, pred_cls), 1)
        median_area = float(np.median(area[ids]))

    pred_fg = valid & (pred >= 1)
    plabels, pn = ndimage.label(pred_fg, structure=_STRUCT)
    if pn:
        overlap = np.zeros(pn + 1, dtype=bool)
        overlap[np.unique(plabels[pred_fg & bld])] = True
        f_cls, _ = _mode_per_label(plabels, pred, pn, 4, pred_fg)
        border = _touches_border(plabels, pn)
        ids = np.arange(1, pn + 1)
        is_false = ~overlap[ids]
        if is_false.any():
            fid = ids[is_false]
            np.add.at(false, (np.where(border[fid], 0, 1), f_cls[fid] - 1), 1)
    return ComponentCounts(conf=conf, false=false, n_gt=int(n), median_area=median_area)


def component_columns() -> list[str]:
    """Per-tile columns: ``cc_<b|i>_<gt><pred>`` (24), ``cf_<b|i>_<cls>`` (6), ``comp_n_gt``, ``comp_median_area``."""
    cc = [f"cc_{loc[0]}_{g}{p}" for loc in LOCATIONS for g in (1, 2, 3) for p in range(4)]
    cf = [f"cf_{loc[0]}_{k}" for loc in LOCATIONS for k in (1, 2, 3)]
    return [*cc, *cf, "comp_n_gt", "comp_median_area"]


def counts_to_row(c: ComponentCounts) -> dict[str, Any]:
    """Flatten :class:`ComponentCounts` into the columns of :func:`component_columns`."""
    row: dict[str, Any] = {}
    for li, loc in enumerate(LOCATIONS):
        for g in (1, 2, 3):
            for p in range(4):
                row[f"cc_{loc[0]}_{g}{p}"] = int(c.conf[li, g - 1, p])
        for k in (1, 2, 3):
            row[f"cf_{loc[0]}_{k}"] = int(c.false[li, k - 1])
    row["comp_n_gt"] = c.n_gt
    row["comp_median_area"] = c.median_area
    return {k: row[k] for k in component_columns()}


def sum_component_columns(df: Any, location: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Summed ``(conf (3, 4), false (3,))`` of per-tile rows; ``location`` = ``"border"``, ``"interior"`` or None (both)."""
    locs = LOCATIONS if location is None else (location,)
    conf = np.zeros((3, 4), dtype=np.int64)
    false = np.zeros(3, dtype=np.int64)
    for loc in locs:
        for g in (1, 2, 3):
            for p in range(4):
                conf[g - 1, p] += int(df[f"cc_{loc[0]}_{g}{p}"].sum())
        for k in (1, 2, 3):
            false[k - 1] += int(df[f"cf_{loc[0]}_{k}"].sum())
    return conf, false


def _prf(tp: float, n_pred: float, n_gt: float) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred > 0 else math.nan
    r = tp / n_gt if n_gt > 0 else math.nan
    f1 = math.nan if math.isnan(p) or math.isnan(r) else (2 * p * r / (p + r) if p + r > 0 else 0.0)
    return p, r, f1


def component_metrics(conf: np.ndarray, false: np.ndarray) -> dict[str, Any]:
    """Component precision / recall / F1 per class and for "building" (any class) from summed counts.

    Class ``k``: TP = GT components of class ``k`` detected as ``k``; predicted = components predicted as ``k``
    (matched GT components + false components of class ``k``). Building: detected GT components vs all GT
    components and vs detected + all false components. NaN where undefined.
    """
    conf = np.asarray(conf, dtype=np.float64).reshape(3, 4)
    false = np.asarray(false, dtype=np.float64).reshape(3)
    out: dict[str, Any] = {}
    for i, name in enumerate(("intact", "damaged", "destroyed")):
        p, r, f1 = _prf(conf[i, i + 1], conf[:, i + 1].sum() + false[i], conf[i].sum())
        out[f"component_P_{name}"], out[f"component_R_{name}"], out[f"component_F1_{name}"] = p, r, f1
    detected = conf[:, 1:].sum()
    p, r, f1 = _prf(detected, detected + false.sum(), conf.sum())
    out.update(component_P_building=p, component_R_building=r, component_F1_building=f1,
               component_n_gt=int(conf.sum()), component_n_false=int(false.sum()))
    return out
