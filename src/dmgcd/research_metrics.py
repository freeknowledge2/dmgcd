"""Research protocol metrics (gate G0, ``RESEARCH_PROTOCOL.md``): primary damage metrics, official BRIGHT metrics,
macro averaging over events and the paired cluster bootstrap. NumPy only (works on CPU without torch).

Input everywhere: 4x4 confusion matrices ``conf[gt, pred]`` (classes 0 background, 1 intact, 2 damaged,
3 destroyed; pixels with GT 255 already dropped), as one matrix, an ``(N, 4, 4)`` / ``(N, 16)`` stack, or per-tile
rows with :data:`COUNT_COLUMNS` (``per_tile_counts*.parquet`` of :mod:`dmgcd.evaluate_run`, ``per_tile.parquet`` of
:mod:`dmgcd.eval`).

Primary metrics (on pixels whose GT is a building, rows 1..3; a building predicted as background counts as a miss):

* ``F1_any_damage``: binary "damaged or destroyed" (GT 2|3) vs "intact" — TP = GT 2|3 & pred 2|3, FN = GT 2|3 &
  pred 0|1, FP = GT 1 & pred 2|3;
* ``F1_destroyed``: class 3 — TP = C[3,3], FN = GT 3 & pred != 3, FP = GT 1|2 & pred 3;
* ``F1_damaged_aux``: class 2 (auxiliary only: its GT comes from 1–2 events, see the protocol);
* ``F1_intact``, ``F1_loc`` (building vs background on all valid pixels).

A class F1 is **undefined (NaN) when the GT has no positive pixel** in the group (an event without destroyed
buildings says nothing about F1_destroyed). False alarms in such groups are reported separately as
``FPR_any_damage`` = FP / GT-intact pixels.

Official BRIGHT metrics (``bda_benchmark/util_func/metrics.py`` and ``script/standard_ML/infer_UNet.py`` of
ChenHongruixuan/BRIGHT, read 2026-12-01): ``IoU_c = C[c,c] / (row_c + col_c - C[c,c] + 1e-7)`` for the 4 classes on
all valid pixels, ``mIoU_official`` = their mean; ``F1_clf_official`` = harmonic mean of the per-class F1 of classes
1..3 on GT building pixels (precision/recall with eps 1e-7, a zero F1 makes the harmonic mean 0).

Macro over events: the metric of every event (its tiles pooled), then the mean over the events where it is defined
and supported (GT positives >= :data:`MIN_SUPPORT_PX`; the event set is fixed on the full sample and reused in every
bootstrap resample). Paired cluster bootstrap: scenes (``raw_id``) are resampled with replacement **within each
event**, the same resample for every run of both models; per resample the macro value of each run, the mean over the
runs (seeds) of a model, and the difference ``x - y``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from dmgcd.errors import DataIntegrityError

__all__ = [
    "COUNT_COLUMNS",
    "PRIMARY_METRICS",
    "AUX_METRICS",
    "OFFICIAL_METRICS",
    "ALL_METRICS",
    "MIN_SUPPORT_PX",
    "DOMINANT_EVENT_SHARE",
    "SUPPORT_OF",
    "as_stack",
    "research_metrics_batch",
    "research_metrics",
    "per_event_metrics",
    "support_warnings",
    "macro_event",
    "event_set",
    "RunTiles",
    "run_tiles",
    "paired_macro_bootstrap",
    "describe_seeds",
]

COUNT_COLUMNS = [f"c_{g}{p}" for g in range(4) for p in range(4)]
PRIMARY_METRICS = ("F1_any_damage", "F1_destroyed")
AUX_METRICS = ("F1_damaged_aux", "F1_intact", "F1_loc", "FPR_any_damage")
OFFICIAL_METRICS = ("mIoU_official", "IoU_background", "IoU_intact", "IoU_damaged", "IoU_destroyed", "F1_clf_official")
ALL_METRICS = (*PRIMARY_METRICS, *AUX_METRICS, *OFFICIAL_METRICS)
# GT pixels of the positive class an event needs before its F1 enters a macro mean (~1600 m2 at 0.4 m GSD)
MIN_SUPPORT_PX = 10_000
# an event holding more than this share of a split's GT pixels of a class dominates the pooled value of that class
DOMINANT_EVENT_SHARE = 0.5
# GT-positive pixel count that decides whether a metric is defined / supported
SUPPORT_OF = {"F1_any_damage": "px_gt_any_damage", "F1_destroyed": "px_gt_destroyed", "F1_damaged_aux": "px_gt_damaged",
              "F1_intact": "px_gt_intact", "F1_loc": "px_gt_building", "FPR_any_damage": "px_gt_intact"}
_EPS_OFFICIAL = 1e-7


def as_stack(conf: Any) -> np.ndarray:
    """``(N, 4, 4)`` float64 array from one matrix, a stack or a per-tile DataFrame with :data:`COUNT_COLUMNS`.

    Raises:
        DataIntegrityError: missing count columns, wrong shape or negative counts.
    """
    if isinstance(conf, pd.DataFrame):
        missing = [c for c in COUNT_COLUMNS if c not in conf.columns]
        if missing:
            raise DataIntegrityError(f"per-tile table lacks confusion columns {missing[:4]}", context={"missing": missing})
        arr = conf[COUNT_COLUMNS].to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(conf, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None]
    arr = arr.reshape(-1, 4, 4) if arr.size % 16 == 0 and arr.size else arr
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise DataIntegrityError(f"confusion must be (4,4), (N,4,4) or (N,16), got shape {np.shape(conf)}", context={"shape": list(np.shape(conf))})
    if (arr < 0).any():
        raise DataIntegrityError("confusion counts must be >= 0", context={"min": float(arr.min())})
    return arr


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, gt_pos: np.ndarray) -> np.ndarray:
    d = 2 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(d > 0, 2 * tp / np.where(d > 0, d, 1.0), np.nan)
    return np.where(gt_pos > 0, f1, np.nan)


def research_metrics_batch(conf: Any) -> dict[str, np.ndarray]:
    """All protocol metrics and supports, vectorised over a stack of confusions (one value per matrix)."""
    c = as_stack(conf)
    bld = c[:, 1:, :]                                    # rows with a GT building
    out: dict[str, np.ndarray] = {}
    gt_any = c[:, 2:, :].sum(axis=(1, 2))
    tp_any = c[:, 2:, 2:].sum(axis=(1, 2))
    fp_any = c[:, 1, 2:].sum(axis=1)
    out["F1_any_damage"] = _f1(tp_any, fp_any, gt_any - tp_any, gt_any)
    gt_intact = c[:, 1, :].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["FPR_any_damage"] = np.where(gt_intact > 0, fp_any / np.where(gt_intact > 0, gt_intact, 1.0), np.nan)
    per_class = {}
    for k, name in ((1, "F1_intact"), (2, "F1_damaged_aux"), (3, "F1_destroyed")):
        tp = c[:, k, k]
        gt_k = c[:, k, :].sum(axis=1)
        pred_k = bld[:, :, k].sum(axis=1)
        per_class[k] = _f1(tp, pred_k - tp, gt_k - tp, gt_k)
        out[name] = per_class[k]
    tp_loc = c[:, 1:, 1:].sum(axis=(1, 2))
    gt_bldg = bld.sum(axis=(1, 2))
    pred_bldg_total = c[:, :, 1:].sum(axis=(1, 2))
    out["F1_loc"] = _f1(tp_loc, pred_bldg_total - tp_loc, gt_bldg - tp_loc, gt_bldg)
    diag = np.diagonal(c, axis1=1, axis2=2)
    union = c.sum(axis=2) + c.sum(axis=1) - diag
    iou = diag / (union + _EPS_OFFICIAL)
    for k, name in enumerate(("IoU_background", "IoU_intact", "IoU_damaged", "IoU_destroyed")):
        out[name] = iou[:, k]
    out["mIoU_official"] = iou.mean(axis=1)
    f1s = []
    for k in (1, 2, 3):
        tp = c[:, k, k]
        fn = c[:, k, :].sum(axis=1) - tp
        fp = bld[:, :, k].sum(axis=1) - tp
        prec = tp / (tp + fp + _EPS_OFFICIAL)
        rec = tp / (tp + fn + _EPS_OFFICIAL)
        f1s.append(2 * prec * rec / (prec + rec + _EPS_OFFICIAL))
    f1m = np.stack(f1s, axis=1)
    safe = np.where(f1m > 0, f1m, 1.0)
    out["F1_clf_official"] = np.where((f1m > 0).all(axis=1), 3.0 / (1.0 / safe).sum(axis=1), 0.0)
    out["px_gt_building"] = gt_bldg
    out["px_gt_intact"] = gt_intact
    out["px_gt_damaged"] = c[:, 2, :].sum(axis=1)
    out["px_gt_destroyed"] = c[:, 3, :].sum(axis=1)
    out["px_gt_any_damage"] = gt_any
    out["px_valid"] = c.sum(axis=(1, 2))
    return out


def research_metrics(conf: Any) -> dict[str, float]:
    """:func:`research_metrics_batch` of the SUM of the given confusions (one pooled value per metric)."""
    pooled = as_stack(conf).sum(axis=0, keepdims=True)
    return {k: float(v[0]) for k, v in research_metrics_batch(pooled).items()}


def per_event_metrics(tiles: pd.DataFrame, *, min_support_px: int = MIN_SUPPORT_PX) -> pd.DataFrame:
    """One row per event (its tiles pooled): every metric, supports, ``n_tiles``, ``n_raw`` and ``low_support_<m>``.

    Raises:
        DataIntegrityError: ``event`` / ``raw_id`` / count columns missing or no tiles.
    """
    for col in ("event", "raw_id"):
        if col not in tiles.columns:
            raise DataIntegrityError(f"per-tile table lacks column {col!r}", context={"columns": list(tiles.columns)[:20]})
    if tiles.empty:
        raise DataIntegrityError("per-tile table is empty", context={})
    rows = []
    for event, g in tiles.groupby("event", sort=True):
        m = research_metrics(g)
        row: dict[str, Any] = {"event": str(event), "n_tiles": int(len(g)), "n_raw": int(g["raw_id"].nunique()), **m}
        for metric, sup in SUPPORT_OF.items():
            row[f"low_support_{metric}"] = bool(m[sup] < min_support_px)
        rows.append(row)
    return pd.DataFrame(rows)


def support_warnings(per_event: pd.DataFrame) -> list[str]:
    """Human-readable warnings: dominant events per class and events excluded from macro means for low support."""
    out = []
    for cls in ("px_gt_damaged", "px_gt_destroyed", "px_gt_any_damage"):
        total = float(per_event[cls].sum())
        if total <= 0:
            out.append(f"{cls}: no GT pixels in this split")
            continue
        share = per_event.set_index("event")[cls] / total
        top = share.idxmax()
        if share.max() > DOMINANT_EVENT_SHARE:
            out.append(f"{cls}: event {top} holds {share.max():.1%} of the split's GT pixels (pooled value = mostly this event)")
    for metric in PRIMARY_METRICS + ("F1_damaged_aux",):
        low = per_event.loc[per_event[f"low_support_{metric}"], "event"].tolist()
        if low:
            out.append(f"{metric}: excluded from the macro mean for < {MIN_SUPPORT_PX} GT pixels: {', '.join(low)}")
    return out


def event_set(per_event: pd.DataFrame, metric: str) -> list[str]:
    """Events whose ``metric`` is defined and supported (enter the macro mean)."""
    ok = per_event[metric].notna() & ~per_event[f"low_support_{metric}"] if f"low_support_{metric}" in per_event else per_event[metric].notna()
    return per_event.loc[ok, "event"].astype(str).tolist()


def macro_event(per_event: pd.DataFrame, metric: str, events: Sequence[str] | None = None) -> dict[str, Any]:
    """Macro statistics of ``metric`` over events: mean, median, q25, q75, IQR, the event list and per-event values.

    ``events`` fixes the event set (default: :func:`event_set`); an empty set gives NaN statistics.
    """
    use = list(events) if events is not None else event_set(per_event, metric)
    vals = per_event.set_index("event").reindex(use)[metric].to_numpy(dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return {"metric": metric, "mean": math.nan, "median": math.nan, "q25": math.nan, "q75": math.nan, "iqr": math.nan,
                "n_events": 0, "events": use, "per_event": {}}
    q25, med, q75 = (float(x) for x in np.percentile(vals, [25, 50, 75]))
    pe = per_event.set_index("event")[metric]
    return {"metric": metric, "mean": float(vals.mean()), "median": med, "q25": q25, "q75": q75, "iqr": q75 - q25,
            "n_events": int(vals.size), "events": use, "per_event": {e: float(pe[e]) for e in use if not math.isnan(float(pe[e]))}}


# --------------------------------------------------------------------------------------- bootstrap
@dataclass(frozen=True)
class RunTiles:
    """Per-scene confusion sums of one run on one split (rows sorted by ``(event, raw_id)``)."""

    name: str
    keys: tuple[tuple[str, str], ...]
    counts: np.ndarray            # (n_raw, 16) float64
    events: np.ndarray            # (n_raw,) event of each scene


def run_tiles(name: str, tiles: pd.DataFrame) -> RunTiles:
    """Aggregate per-tile rows of one run to per-scene sums.

    Raises:
        DataIntegrityError: missing columns or a scene listed under two events.
    """
    for col in ("event", "raw_id", *COUNT_COLUMNS):
        if col not in tiles.columns:
            raise DataIntegrityError(f"{name}: per-tile table lacks column {col!r}", context={"run": name})
    per_raw_events = tiles.groupby("raw_id")["event"].nunique()
    if (per_raw_events > 1).any():
        bad = per_raw_events[per_raw_events > 1].index.tolist()[:5]
        raise DataIntegrityError(f"{name}: scenes listed under several events: {bad}", context={"run": name, "scenes": bad})
    g = tiles.groupby(["event", "raw_id"], sort=True)[COUNT_COLUMNS].sum()
    keys = tuple((str(e), str(r)) for e, r in g.index)
    return RunTiles(name=name, keys=keys, counts=g.to_numpy(dtype=np.float64), events=np.array([k[0] for k in keys]))


def _per_event_resamples(rt: RunTiles, weights: np.ndarray, events: Sequence[str], metric: str) -> np.ndarray:
    """``(n_boot, n_events)`` metric values; NaN where a replicate has no positive GT pixel of that event."""
    vals = []
    for e in events:
        idx = np.flatnonzero(rt.events == e)
        conf = weights[:, idx] @ rt.counts[idx]                       # (n_boot, 16)
        vals.append(research_metrics_batch(conf)[metric])
    return np.stack(vals, axis=1) if vals else np.empty((weights.shape[0], 0))


def _macro(per_event: np.ndarray) -> np.ndarray:
    """Mean over the events defined in each replicate (NaN when none is)."""
    ok = ~np.isnan(per_event)
    return np.where(ok.any(axis=1), np.nansum(per_event, axis=1) / np.maximum(ok.sum(axis=1), 1), np.nan)


def _point_macro(rt: RunTiles, events: Sequence[str], metric: str) -> float:
    return float(_macro(_per_event_resamples(rt, np.ones((1, rt.counts.shape[0])), events, metric))[0])


def paired_macro_bootstrap(runs_x: Sequence[RunTiles], runs_y: Sequence[RunTiles], metric: str, *, n_boot: int = 1000, seed: int = 0,
                           events: Sequence[str] | None = None,
                           event_filter: Callable[[pd.DataFrame], list[str]] | None = None) -> dict[str, Any]:
    """Paired, event-stratified cluster bootstrap of ``mean_x(macro metric) - mean_y(macro metric)``.

    Args:
        runs_x, runs_y: runs (e.g. seeds) of the two models on the SAME split and scenes.
        metric: one of :data:`ALL_METRICS`.
        events: fixed event set; default = events supported in EVERY run (:func:`event_set` on the pooled tiles).
        event_filter: alternative to ``events``: callable on a per-event table of the first x run.

    Returns:
        ``{metric, diff, x_mean, y_mean, x_per_run, y_per_run, median, ci_low, ci_high, frac_positive, p_boot, n_boot,
        n_boot_valid, n_boot_incomplete, n_boot_undefined, n_boot_undefined_per_event, seed, events, n_clusters,
        per_event_diff}``.

        An event can lose all its positive GT pixels in a replicate. Such a replicate averages over the remaining
        events (``n_boot_incomplete``: defined in some events but not all, or not in every run), so it estimates a
        different mean than the point estimate. A replicate without any defined value in some run is dropped
        (``n_boot_undefined``); the CI and ``frac_positive`` use the other ``n_boot_valid`` = ``n_boot`` −
        ``n_boot_undefined`` replicates.

    Raises:
        DataIntegrityError: runs on different scenes, no runs, or an unknown metric.
    """
    if metric not in ALL_METRICS:
        raise DataIntegrityError(f"unknown metric {metric!r}; known {ALL_METRICS}", context={"metric": metric})
    runs = [*runs_x, *runs_y]
    if not runs_x or not runs_y:
        raise DataIntegrityError("paired bootstrap needs at least one run per model", context={"n_x": len(runs_x), "n_y": len(runs_y)})
    ref = runs[0]
    for r in runs[1:]:
        if r.keys != ref.keys:
            only_ref = sorted(set(ref.keys) - set(r.keys))[:3]
            only_r = sorted(set(r.keys) - set(ref.keys))[:3]
            raise DataIntegrityError(f"bootstrap: {ref.name} and {r.name} were evaluated on different scenes (only {ref.name}: {only_ref}, "
                                     f"only {r.name}: {only_r})", context={"a": ref.name, "b": r.name})
    if events is None:
        sets = []
        for r in runs:
            pe = _per_event_from_run(r)
            sets.append(set(event_filter(pe) if event_filter is not None else event_set(pe, metric)))
        events = sorted(set.intersection(*sets)) if sets else []
    events = list(events)
    n = ref.counts.shape[0]
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n))
    for e in sorted(set(ref.events.tolist())):
        idx = np.flatnonzero(ref.events == e)
        draws = rng.integers(0, idx.size, size=(n_boot, idx.size))
        for b in range(n_boot):
            weights[b, idx] = np.bincount(draws[b], minlength=idx.size)
    ex = [_per_event_resamples(r, weights, events, metric) for r in runs_x]
    ey = [_per_event_resamples(r, weights, events, metric) for r in runs_y]
    diffs = np.mean([_macro(v) for v in ex], axis=0) - np.mean([_macro(v) for v in ey], axis=0)
    valid = ~np.isnan(diffs)
    diffs = diffs[valid]
    undefined = np.any([np.isnan(v) for v in (*ex, *ey)], axis=0)     # (n_boot, n_events): undefined in at least one run
    x_point = [_point_macro(r, events, metric) for r in runs_x]
    y_point = [_point_macro(r, events, metric) for r in runs_y]
    point = float(np.mean(x_point) - np.mean(y_point)) if events else math.nan
    per_event_diff = {}
    for e in events:
        xe = np.mean([_point_macro(r, [e], metric) for r in runs_x])
        ye = np.mean([_point_macro(r, [e], metric) for r in runs_y])
        per_event_diff[e] = float(xe - ye)
    if diffs.size == 0:
        lo = med = hi = frac = p = math.nan
    else:
        lo, med, hi = (float(v) for v in np.percentile(diffs, [2.5, 50, 97.5]))
        frac = float((diffs > 0).mean())
        p = float(min(1.0, 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"metric": metric, "diff": point, "x_mean": float(np.mean(x_point)) if events else math.nan,
            "y_mean": float(np.mean(y_point)) if events else math.nan, "x_per_run": dict(zip([r.name for r in runs_x], x_point)),
            "y_per_run": dict(zip([r.name for r in runs_y], y_point)), "median": med, "ci_low": lo, "ci_high": hi, "frac_positive": frac,
            "p_boot": p, "n_boot": int(n_boot), "n_boot_valid": int(valid.sum()),
            "n_boot_incomplete": int((valid & undefined.any(axis=1)).sum()), "n_boot_undefined": int((~valid).sum()),
            "n_boot_undefined_per_event": {e: int(undefined[:, i].sum()) for i, e in enumerate(events)}, "seed": int(seed), "events": events,
            "n_clusters": int(n), "per_event_diff": per_event_diff}


def _per_event_from_run(rt: RunTiles) -> pd.DataFrame:
    frame = pd.DataFrame(rt.counts, columns=COUNT_COLUMNS)
    frame["event"] = rt.events
    frame["raw_id"] = [k[1] for k in rt.keys]
    return per_event_metrics(frame)


def describe_seeds(values: Mapping[str, float]) -> dict[str, Any]:
    """Mean ± SD (ddof=1) over runs; n=1 has SD NaN."""
    v = np.array([x for x in values.values() if x is not None and not math.isnan(x)], dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()) if v.size else math.nan, "sd": float(v.std(ddof=1)) if v.size > 1 else math.nan,
            "per_run": dict(values)}
