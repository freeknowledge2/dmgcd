"""Metrics of research protocol 2.0 (DMGCD 2.0, owner decision D4, option P). NumPy/SciPy only, works on CPU.

Primary metric **eF1-DD** (event-macro F1 of the classes damaged and destroyed):

* per event ``e`` and class ``c`` in {2 damaged, 3 destroyed}, on **all valid pixels** (GT != 255):
  ``TP = #(GT=c & pred=c)``, ``FN = #(GT=c & pred!=c)``, ``FP = #(GT!=c & pred=c)``. False positives therefore
  include background and intact pixels, unlike the 1.x metrics of :mod:`dmgcd.research_metrics`, which only
  looked at GT-building pixels. Because FP and FN are taken over all valid pixels, ``F1_c = 2 IoU_c / (1 + IoU_c)``
  (Dice); this identity is tested and lets 1.x per-event IoU tables be converted to the 2.0 metric;
* ``F1_c,e`` is *supported* when the event has at least ``min_components`` GT components of class ``c``
  (support counted in buildings, not pixels; the threshold is fixed in the protocol before training);
* ``eF1_DD(e)`` = mean of the supported ``F1_c,e``; ``eF1-DD`` = mean of ``eF1_DD(e)`` over the events that have
  at least one supported class, every event with weight 1;
* an event without any supported damage class is reported, counted (``n_events_excluded``) and **always** enters the
  false-alarm guard ``FAR_DD_noDamageEvents`` (share of valid non-damage pixels predicted 2|3 in those events). A
  macro summary cannot be produced without this guard (:func:`macro_summary` always returns it).

Mandatory secondary metrics (D4): per-class F1/precision/recall on all valid pixels, official BRIGHT IoU per class and
mIoU (same formula as ``bda_benchmark/util_func/metrics.py`` of ChenHongruixuan/BRIGHT @ 59269142, eps 1e-7),
``F1_loc`` (building vs background), ``F1_any_damage`` (1.x definition, GT-building pixels, for continuity),
background false positives ``FP_bg_DD_rate`` = #(GT=0 & pred in {2,3}) / #(GT=0), ``FPR_intact_to_DD`` =
#(GT=1 & pred in {2,3}) / #(GT=1) on all events, object metrics on GT footprints (*oracle localization /
conditional damage classification*, :func:`object_confusion`), ECE from streamed histograms
(:class:`CalibrationHistogram`).

Object proxy: without instance labels, a "building" is a connected component (4-connectivity) of pixels sharing
one GT class in {1,2,3}. Touching buildings of the same class merge into one component (undercount), one building
cut by a tile edge yields one component per tile (overcount); :func:`object_confusion` reports how many components
touch the tile border so that both effects are visible. When instance labels exist (e.g. BRIGHT challenge instance
masks), pass them as ``instances`` and they replace the proxy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage

from dmgcd.errors import DataIntegrityError

__all__ = [
    "N_CLASSES",
    "IGNORE",
    "DAMAGE_CLASSES",
    "EPS_OFFICIAL",
    "validate_mask",
    "confusion_from_arrays",
    "pixel_metrics_v2",
    "f1_from_iou",
    "component_counts",
    "object_confusion",
    "object_metrics",
    "CalibrationHistogram",
    "EventAccumulator",
    "event_table",
    "macro_summary",
    "iter_event_deltas",
]

N_CLASSES = 4
IGNORE = 255
DAMAGE_CLASSES = (2, 3)
EPS_OFFICIAL = 1e-7
_ALLOWED_GT = (0, 1, 2, 3, IGNORE)
_STRUCT4 = ndimage.generate_binary_structure(2, 1)


def validate_mask(gt: np.ndarray, *, name: str = "gt") -> np.ndarray:
    """Return ``gt`` as an integer array after checking that it only holds 0, 1, 2, 3 or 255.

    Raises:
        DataIntegrityError: other values (protocol: mask 0 bg, 1 intact, 2 damaged, 3 destroyed, 255 ignore).
    """
    arr = np.asarray(gt)
    if arr.dtype.kind not in "iu":
        if arr.dtype.kind == "f" and np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)):
            arr = arr.astype(np.int64)
        else:
            raise DataIntegrityError(f"{name} must hold integer class ids, got dtype {arr.dtype}", context={"dtype": str(arr.dtype)})
    bad = ~np.isin(arr, _ALLOWED_GT)
    if bad.any():
        vals = np.unique(arr[bad])[:8].tolist()
        raise DataIntegrityError(f"{name} holds values {vals}, expected only {list(_ALLOWED_GT)}", context={"bad_values": vals})
    return arr


def confusion_from_arrays(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """4x4 int64 confusion ``conf[gt, pred]`` over valid pixels (GT != 255).

    Raises:
        DataIntegrityError: shape mismatch, invalid GT values or predictions outside 0..3 on valid pixels.
    """
    g = validate_mask(gt)
    p = np.asarray(pred)
    if g.shape != p.shape:
        raise DataIntegrityError(f"gt shape {g.shape} != pred shape {p.shape}", context={"gt": list(g.shape), "pred": list(p.shape)})
    valid = g != IGNORE
    pv = p[valid].astype(np.int64)
    if pv.size and (pv.min() < 0 or pv.max() >= N_CLASSES):
        raise DataIntegrityError(f"predictions must be in 0..3, got range [{pv.min()}, {pv.max()}]", context={"min": int(pv.min()), "max": int(pv.max())})
    idx = g[valid].astype(np.int64) * N_CLASSES + pv
    return np.bincount(idx, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES).astype(np.int64)


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else math.nan


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else math.nan


def f1_from_iou(iou: float | np.ndarray) -> float | np.ndarray:
    """Dice/F1 of a class from its IoU on the same pixels: ``2 IoU / (1 + IoU)`` (exact when FP/FN share the pixel set)."""
    iou_arr = np.asarray(iou, dtype=np.float64)
    out = 2 * iou_arr / (1 + iou_arr)
    return float(out) if out.ndim == 0 else out


def pixel_metrics_v2(conf: np.ndarray) -> dict[str, float]:
    """All pixel metrics of protocol 2.0 from one 4x4 confusion (rows GT, columns prediction; 255 already dropped).

    Class F1 values are NaN when the class has no GT pixel (they say nothing then; false alarms are reported by the
    rate metrics). Official IoU/mIoU keep the upstream eps and are 0 (not NaN) for absent classes, as upstream.
    """
    c = np.asarray(conf, dtype=np.float64)
    if c.shape != (N_CLASSES, N_CLASSES) or (c < 0).any():
        raise DataIntegrityError(f"confusion must be a non-negative 4x4 matrix, got shape {c.shape}", context={"shape": list(c.shape)})
    out: dict[str, float] = {}
    row = c.sum(axis=1)
    col = c.sum(axis=0)
    diag = np.diag(c)
    names = ("background", "intact", "damaged", "destroyed")
    for k in range(1, N_CLASSES):
        tp, fp, fn = diag[k], col[k] - diag[k], row[k] - diag[k]
        out[f"P_{names[k]}"] = _ratio(tp, tp + fp) if row[k] > 0 else math.nan
        out[f"R_{names[k]}"] = _ratio(tp, tp + fn)
        out[f"F1_{names[k]}"] = _f1(tp, fp, fn) if row[k] > 0 else math.nan
    iou = diag / (row + col - diag + EPS_OFFICIAL)
    for k in range(N_CLASSES):
        out[f"IoU_{names[k]}"] = float(iou[k])
    out["mIoU_official"] = float(iou.mean())
    tp_loc = c[1:, 1:].sum()
    out["F1_loc"] = _f1(tp_loc, c[0, 1:].sum(), c[1:, 0].sum()) if row[1:].sum() > 0 else math.nan
    gt_any = c[2:, :].sum()
    tp_any = c[2:, 2:].sum()
    out["F1_any_damage"] = _f1(tp_any, c[1, 2:].sum(), gt_any - tp_any) if gt_any > 0 else math.nan
    out["FP_bg_DD_rate"] = _ratio(c[0, 2:].sum(), row[0])
    out["FPR_intact_to_DD"] = _ratio(c[1, 2:].sum(), row[1])
    out["FAR_DD_nonDamage"] = _ratio(c[:2, 2:].sum(), row[:2].sum())
    out["px_valid"] = float(c.sum())
    for k in range(N_CLASSES):
        out[f"px_gt_{names[k]}"] = float(row[k])
    return out


def component_counts(gt: np.ndarray) -> dict[int, int]:
    """Number of 4-connected GT components of each class 1, 2, 3 (building proxy; 255 and 0 are not buildings)."""
    g = validate_mask(gt)
    out: dict[int, int] = {}
    for k in (1, 2, 3):
        _, n = ndimage.label(g == k, structure=_STRUCT4)
        out[k] = int(n)
    return out


def _vote(pred_px: np.ndarray, *, conditional: bool) -> int:
    counts = np.bincount(pred_px.astype(np.int64), minlength=N_CLASSES)[:N_CLASSES]
    if conditional:
        sub = counts[1:]
        if sub.sum() == 0:
            return 0
        return 1 + int(np.argmax(sub))          # ties -> the less severe class (argmax returns the first maximum)
    return int(np.argmax(counts))               # ties -> the lower class id, background first


def object_confusion(gt: np.ndarray, pred: np.ndarray, *, instances: np.ndarray | None = None,
                     conditional: bool = True, exclude_border: bool = False) -> tuple[np.ndarray, dict[str, int]]:
    """Object-level confusion on GT footprints (oracle localization / conditional damage classification).

    Every GT object (component of one class in {1,2,3}, or an instance id > 0 of ``instances``) gets the GT class of
    its pixels (majority, ties to the less severe class) and a predicted class by majority vote of the predicted
    pixels inside its footprint. ``conditional=True`` votes among the building classes 1..3 only (the footprint is
    given by the oracle; an object whose pixels are all predicted background becomes class 0 = "missed");
    ``conditional=False`` votes among 0..3. Pixels with GT 255 are never part of an object.

    Returns:
        ``(conf, info)``: 4x4 int64 confusion ``conf[gt_class, pred_class]`` (row 0 unused) and counts
        ``{"n_objects", "n_border", "n_excluded_border"}``.
    """
    g = validate_mask(gt)
    p = np.asarray(pred)
    if g.shape != p.shape:
        raise DataIntegrityError(f"gt shape {g.shape} != pred shape {p.shape}", context={"gt": list(g.shape), "pred": list(p.shape)})
    conf = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    info = {"n_objects": 0, "n_border": 0, "n_excluded_border": 0}
    building = (g >= 1) & (g <= 3)
    labels_list: list[np.ndarray] = []
    if instances is not None:
        inst = np.asarray(instances)
        if inst.shape != g.shape:
            raise DataIntegrityError(f"instances shape {inst.shape} != gt shape {g.shape}", context={})
        labels_list.append(np.where(building, inst, 0).astype(np.int64))
    else:
        for k in (1, 2, 3):
            lab, _ = ndimage.label(g == k, structure=_STRUCT4)
            labels_list.append(lab)
    h, w = g.shape
    for lab in labels_list:
        if lab.max() == 0:
            continue
        slices = ndimage.find_objects(lab)
        for obj_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            m = lab[sl] == obj_id
            touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
            info["n_border"] += int(touches)
            if touches and exclude_border:
                info["n_excluded_border"] += 1
                continue
            gt_px = g[sl][m]
            gt_counts = np.bincount(gt_px.astype(np.int64), minlength=N_CLASSES)[1:N_CLASSES]
            gt_cls = 1 + int(np.argmax(gt_counts))
            pr_cls = _vote(p[sl][m], conditional=conditional)
            conf[gt_cls, pr_cls] += 1
            info["n_objects"] += 1
    return conf, info


def object_metrics(conf_obj: np.ndarray) -> dict[str, float]:
    """Object F1/precision/recall of classes 1..3 from an object confusion (missed objects count as FN)."""
    c = np.asarray(conf_obj, dtype=np.float64)
    out: dict[str, float] = {}
    names = {1: "intact", 2: "damaged", 3: "destroyed"}
    for k, nm in names.items():
        tp = c[k, k]
        fn = c[k, :].sum() - tp
        fp = c[1:, k].sum() - tp
        out[f"objF1_{nm}"] = _f1(tp, fp, fn) if c[k, :].sum() > 0 else math.nan
        out[f"objP_{nm}"] = _ratio(tp, tp + fp) if c[k, :].sum() > 0 else math.nan
        out[f"objR_{nm}"] = _ratio(tp, tp + fn)
        out[f"n_obj_gt_{nm}"] = float(c[k, :].sum())
    out["obj_missed_rate"] = _ratio(c[1:, 0].sum(), c[1:, :].sum())
    defined = [out[f"objF1_{names[k]}"] for k in DAMAGE_CLASSES if not math.isnan(out[f"objF1_{names[k]}"])]
    out["objF1_DD"] = float(np.mean(defined)) if defined else math.nan
    return out


@dataclass
class CalibrationHistogram:
    """Streaming reliability histogram (no pixel predictions stored): counts, confidence and accuracy sums per bin.

    ``update(prob, target)`` takes class probabilities ``(C, ...)`` (FP32) and integer targets; pixels with target 255
    are dropped. ECE uses the max-probability class, 15 equal-width bins by default.
    """

    n_bins: int = 15
    counts: np.ndarray = field(init=False)
    conf_sum: np.ndarray = field(init=False)
    acc_sum: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.n_bins < 1:
            raise DataIntegrityError(f"n_bins must be >= 1, got {self.n_bins}", context={})
        self.counts = np.zeros(self.n_bins, dtype=np.int64)
        self.conf_sum = np.zeros(self.n_bins, dtype=np.float64)
        self.acc_sum = np.zeros(self.n_bins, dtype=np.float64)

    def update(self, prob: np.ndarray, target: np.ndarray, *, mask: np.ndarray | None = None) -> None:
        """Add pixels. ``prob``: ``(C, H, W)``; ``target``: ``(H, W)``; optional boolean ``mask`` restricts pixels."""
        pr = np.asarray(prob, dtype=np.float64)
        t = np.asarray(target)
        if pr.shape[1:] != t.shape:
            raise DataIntegrityError(f"prob shape {pr.shape} does not match target {t.shape}", context={})
        keep = t != IGNORE
        if mask is not None:
            keep &= np.asarray(mask, dtype=bool)
        if not keep.any():
            return
        conf = pr.max(axis=0)[keep]
        pred = pr.argmax(axis=0)[keep]
        correct = (pred == t[keep]).astype(np.float64)
        b = np.clip((conf * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
        self.counts += np.bincount(b, minlength=self.n_bins)
        self.conf_sum += np.bincount(b, weights=conf, minlength=self.n_bins)
        self.acc_sum += np.bincount(b, weights=correct, minlength=self.n_bins)

    def merge(self, other: "CalibrationHistogram") -> None:
        """Add the bins of another histogram with the same ``n_bins``."""
        if other.n_bins != self.n_bins:
            raise DataIntegrityError(f"cannot merge histograms with {other.n_bins} and {self.n_bins} bins", context={})
        self.counts += other.counts
        self.conf_sum += other.conf_sum
        self.acc_sum += other.acc_sum

    def ece(self) -> float:
        """Expected calibration error; NaN without pixels."""
        n = self.counts.sum()
        if n == 0:
            return math.nan
        nz = self.counts > 0
        gap = np.abs(self.acc_sum[nz] / self.counts[nz] - self.conf_sum[nz] / self.counts[nz])
        return float((self.counts[nz] / n * gap).sum())


@dataclass
class EventAccumulator:
    """Accumulates pixel and object confusions and GT component counts per event, tile by tile."""

    conditional_objects: bool = True
    exclude_border_objects: bool = False
    pixel: dict[str, np.ndarray] = field(default_factory=dict)
    objects: dict[str, np.ndarray] = field(default_factory=dict)
    components: dict[str, dict[int, int]] = field(default_factory=dict)
    border: dict[str, int] = field(default_factory=dict)

    def add(self, event: str, gt: np.ndarray, pred: np.ndarray, *, instances: np.ndarray | None = None) -> None:
        """Add one tile of ``event`` (GT mask and predicted class map, both ``(H, W)``)."""
        conf = confusion_from_arrays(gt, pred)
        oc, info = object_confusion(gt, pred, instances=instances, conditional=self.conditional_objects,
                                    exclude_border=self.exclude_border_objects)
        cc = component_counts(gt)
        self.pixel[event] = self.pixel.get(event, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + conf
        self.objects[event] = self.objects.get(event, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + oc
        prev = self.components.get(event, {1: 0, 2: 0, 3: 0})
        self.components[event] = {k: prev[k] + cc[k] for k in (1, 2, 3)}
        self.border[event] = self.border.get(event, 0) + info["n_border"]

    def add_counts(self, event: str, conf: np.ndarray, components: Mapping[int, int],
                   conf_obj: np.ndarray | None = None) -> None:
        """Add precomputed counts (e.g. per-tile confusions stored by an evaluation run)."""
        c = np.asarray(conf, dtype=np.int64).reshape(N_CLASSES, N_CLASSES)
        self.pixel[event] = self.pixel.get(event, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + c
        if conf_obj is not None:
            o = np.asarray(conf_obj, dtype=np.int64).reshape(N_CLASSES, N_CLASSES)
            self.objects[event] = self.objects.get(event, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + o
        prev = self.components.get(event, {1: 0, 2: 0, 3: 0})
        self.components[event] = {k: prev[k] + int(components.get(k, 0)) for k in (1, 2, 3)}


def event_table(acc: EventAccumulator, *, min_components: int) -> list[dict[str, Any]]:
    """One row per event: all pixel metrics, object metrics, component counts and the support flags of eF1-DD."""
    if min_components < 1:
        raise DataIntegrityError(f"min_components must be >= 1, got {min_components}", context={})
    rows: list[dict[str, Any]] = []
    names = {2: "damaged", 3: "destroyed"}
    for ev in sorted(acc.pixel):
        m: dict[str, Any] = {"event": ev}
        m.update(pixel_metrics_v2(acc.pixel[ev]))
        if ev in acc.objects:
            m.update(object_metrics(acc.objects[ev]))
        comp = acc.components.get(ev, {1: 0, 2: 0, 3: 0})
        supported = []
        for k in DAMAGE_CLASSES:
            m[f"n_comp_{names[k]}"] = int(comp[k])
            ok = comp[k] >= min_components and not math.isnan(m[f"F1_{names[k]}"])
            m[f"supported_{names[k]}"] = bool(ok)
            if ok:
                supported.append(m[f"F1_{names[k]}"])
        m["n_comp_intact"] = int(comp[1])
        m["eF1_DD"] = float(np.mean(supported)) if supported else math.nan
        m["in_primary"] = bool(supported)
        m["n_border_objects"] = int(acc.border.get(ev, 0))
        rows.append(m)
    return rows


def macro_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Event-macro summary: eF1-DD, the false-alarm guard on excluded events and macro secondary metrics.

    The guard ``FAR_DD_noDamageEvents`` (pooled over the excluded events) is always present, NaN only when no event is
    excluded; an evaluation report must not drop events from eF1-DD without reporting it.
    """
    prim = [r for r in rows if r["in_primary"]]
    excl = [r for r in rows if not r["in_primary"]]
    out: dict[str, Any] = {
        "eF1_DD": float(np.mean([r["eF1_DD"] for r in prim])) if prim else math.nan,
        "n_events_primary": len(prim),
        "n_events_excluded": len(excl),
        "events_excluded": [r["event"] for r in excl],
    }
    if excl:
        num = sum(r["FAR_DD_nonDamage"] * (r["px_gt_background"] + r["px_gt_intact"]) for r in excl
                  if not math.isnan(r["FAR_DD_nonDamage"]))
        den = sum(r["px_gt_background"] + r["px_gt_intact"] for r in excl)
        out["FAR_DD_noDamageEvents"] = num / den if den > 0 else math.nan
    else:
        out["FAR_DD_noDamageEvents"] = math.nan
    keys = ("F1_damaged", "F1_destroyed", "F1_intact", "F1_loc", "F1_any_damage", "IoU_background", "IoU_intact",
            "IoU_damaged", "IoU_destroyed", "mIoU_official", "FP_bg_DD_rate", "FPR_intact_to_DD", "objF1_damaged",
            "objF1_destroyed", "objF1_DD")
    for k in keys:
        vals = [r[k] for r in rows if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))]
        out[f"macro_{k}"] = float(np.mean(vals)) if vals else math.nan
        out[f"n_events_{k}"] = len(vals)
    return out


def iter_event_deltas(rows_x: Iterable[Mapping[str, Any]], rows_y: Iterable[Mapping[str, Any]],
                      metric: str = "eF1_DD") -> dict[str, float]:
    """Per-event paired difference ``x - y`` of ``metric`` over events present and defined in both tables."""
    ry = {r["event"]: r for r in rows_y}
    out: dict[str, float] = {}
    for r in rows_x:
        o = ry.get(r["event"])
        if o is None:
            continue
        a, b = r.get(metric, math.nan), o.get(metric, math.nan)
        if not (math.isnan(a) or math.isnan(b)):
            out[r["event"]] = float(a) - float(b)
    return out
