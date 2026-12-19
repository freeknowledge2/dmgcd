"""Research gates G0-G3 of ``RESEARCH_PROTOCOL.md``: baseline recomputation and the protocol decisions.

``python -m dmgcd.gates g0 --runs-root <dir> --models A_r34,B,A_noshift --out <dir>``
``python -m dmgcd.gates g1 --sar <run>,<run> --optical <run>,<run> --out <dir>``
``python -m dmgcd.gates g2 --run <run> --round 0 --out <dir>``
``python -m dmgcd.gates g3 --candidate <run>,... --baseline <run>,... --out <dir>``
``python -m dmgcd.gates e1 --reference <per_tile.parquet> [--ours <run>] --out <dir>``  (protocol 1.1)

A ``<run>`` is either a training run directory with ``per_tile_counts.parquet`` / ``per_tile_counts_last.parquet``
(:mod:`dmgcd.evaluate_run`, column ``split``) or a :mod:`dmgcd.eval` label directory with ``<split>/per_tile.parquet``
(for ``last`` the label directory ``<run>_last`` is used when it exists). The scientific default checkpoint is
``last.pt`` (the val_iid selection of ``best.pt`` is noisy, Stage 4/5); ``best`` is reported as an auxiliary column.

Decisions (thresholds in :data:`G1`, :data:`G2`, :data:`G3`; all on ``last.pt`` unless ``--checkpoint`` says otherwise):

* **G1** (Δ = optical+SAR − optical-only, macro-event ``F1_any_damage``, paired event-stratified cluster bootstrap):
  PASS when Δ ≥ 0.02 with CI lower bound > 0 on at least one of test_iid / ood_test; STOP_I2 when Δ(ood_test) < 0.02
  and no split has a CI lower bound > 0 (the CI covers 0 on both — or lies entirely below 0: SAR harms); otherwise
  INCONCLUSIVE (protocol: add seed 2 to both arms once, then INCONCLUSIVE counts as STOP_I2).
* **G2** (official BRIGHT metrics, pooled over the test split of the official standard split): PASS when
  IoU_damaged ≥ 0.30 and mIoU ≥ 0.60; IoU_damaged < 0.25 -> REPAIR in round 0 (one diagnostic round) and STOP_I3 in
  round ≥ 1; otherwise BORDERLINE (round 0: the same single diagnostic round; round ≥ 1: PASS_WITH_CAVEAT).
* **G3** (Δ = candidate − baseline A_r34 on ood_test, macro-event ``F1_any_damage``): PASS when Δ ≥ 0.05, the CI
  lower bound > 0 and the per-event Δ is > 0 on at least 2 OOD events; otherwise STOP_I4.
* **E1** (protocol 1.1, diagnostic, does not revise G2): the published BRIGHT UNet evaluated on our official test tiles
  (:mod:`dmgcd.bright_reference`). INVALID when its F1_loc < 0.80 (input format mismatch, not interpretable);
  COMPOSITION when its pooled IoU_damaged U < 0.30 (the reference itself misses the G2 PASS threshold on the 11-event
  test); PIPELINE_GAP when U ≥ 0.35 and, if ``--ours`` is given, the paired cluster-bootstrap CI of
  Δ = U − IoU_damaged(ours) has a lower bound > 0; otherwise MIXED. The code names are those of protocol 1.1. They
  label the outcome of the comparison; one reference model on one test set does not identify the cause.

Every decision needs defined inputs: a missing, non-numeric, NaN, infinite or out-of-range value (metrics: [0, 1],
differences and their CI bounds: [-1, 1]) raises :class:`DataIntegrityError` and no decision is written.

Outputs (``--out``): ``decision.json`` / ``g0_baseline.json``, CSV tables and a Markdown report; ``report.json`` via
``@cli_entry``. Exit codes: 0 OK (any decision), 3 inconsistent per-tile data, 6 missing evaluation files, 1 other.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import logging
import math
import numbers
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from dmgcd.data.tables import atomic_write_csv, read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, ResumeError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.logging_utils import setup_logging
from dmgcd.research_metrics import (
    ALL_METRICS,
    COUNT_COLUMNS,
    OFFICIAL_METRICS,
    PRIMARY_METRICS,
    describe_seeds,
    macro_event,
    paired_macro_bootstrap,
    per_event_metrics,
    research_metrics,
    research_metrics_batch,
    run_tiles,
    support_warnings,
)

__all__ = [
    "PROTOCOL_VERSION",
    "G1",
    "G2",
    "G3",
    "G1Thresholds",
    "G2Thresholds",
    "G3Thresholds",
    "E1",
    "E1Thresholds",
    "PROTOCOL_VERSION_E1",
    "decide_e1",
    "pooled_paired_bootstrap",
    "load_tiles",
    "decide_g1",
    "decide_g2",
    "decide_g3",
    "g0_baseline",
    "main",
]

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "1.0 (2026-12-01)"
PROTOCOL_VERSION_E1 = "1.1 (2026-12-15)"
DEFAULT_SPLITS = ("test_iid", "ood_test")
RUN_NAME = re.compile(r"^(?P<model>.+)_s(?P<seed>\d+)$")


@dataclass(frozen=True)
class G1Thresholds:
    """G1: optical+SAR vs optical-only."""

    metric: str = "F1_any_damage"
    min_delta: float = 0.02
    decision_split: str = "ood_test"
    splits: tuple[str, ...] = DEFAULT_SPLITS


@dataclass(frozen=True)
class G2Thresholds:
    """G2: calibration against the official BRIGHT benchmark (standard split, test)."""

    pass_iou_damaged: float = 0.30
    pass_miou: float = 0.60
    repair_iou_damaged: float = 0.25
    split: str = "test_iid"


@dataclass(frozen=True)
class G3Thresholds:
    """G3: one improvement over A_r34, written into the protocol before its training."""

    metric: str = "F1_any_damage"
    min_delta: float = 0.05
    min_events_improved: int = 2
    split: str = "ood_test"


@dataclass(frozen=True)
class E1Thresholds:
    """E1 (protocol 1.1): published BRIGHT UNet on the 11-event official test split (diagnostic of the G2 threshold)."""

    metric: str = "IoU_damaged"
    composition_below: float = 0.30
    pipeline_gap_from: float = 0.35
    min_f1_loc_valid: float = 0.80
    split: str = "test_iid"


G1 = G1Thresholds()
G2 = G2Thresholds()
G3 = G3Thresholds()
E1 = E1Thresholds()


# ------------------------------------------------------------------------------------------ loading
def load_tiles(run: Path, checkpoint: str, split: str) -> pd.DataFrame:
    """Per-tile confusion rows of one run / checkpoint / split (see the module docstring for the layouts).

    Raises:
        ResumeError: no evaluation file for this checkpoint (run ``dmgcd.evaluate_run`` / ``dmgcd.eval`` first).
        DataIntegrityError: the file has no tiles of ``split`` or lacks columns.
    """
    if checkpoint not in ("best", "last"):
        raise ValueError(f"checkpoint must be best or last, got {checkpoint!r}")
    run = Path(run)
    counts = run / ("per_tile_counts.parquet" if checkpoint == "best" else "per_tile_counts_last.parquet")
    candidates = [counts]
    label = run if checkpoint == "best" or run.name.endswith("_last") else run.with_name(f"{run.name}_last")
    candidates.append(label / split / "per_tile.parquet")
    for path in candidates:
        if path.is_file():
            df = read_parquet(path)
            if "split" in df.columns:
                df = df[df["split"] == split]
            if df.empty:
                raise DataIntegrityError(f"{path}: no tiles of split {split}", context={"path": str(path), "split": split})
            missing = [c for c in ("tile_id", "raw_id", "event", *COUNT_COLUMNS) if c not in df.columns]
            if missing:
                raise DataIntegrityError(f"{path}: missing columns {missing[:5]}", context={"path": str(path)})
            return df.reset_index(drop=True)
    raise ResumeError(f"no per-tile evaluation of {run} ({checkpoint}, {split}); looked for {[str(c) for c in candidates]}",
                      context={"run": str(run), "checkpoint": checkpoint, "split": split})


def _collect(runs_root: Path, models: Sequence[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for model in models:
        dirs = sorted(d for d in Path(runs_root).iterdir() if d.is_dir() and RUN_NAME.match(d.name) and RUN_NAME.match(d.name).group("model") == model)
        if not dirs:
            raise ResumeError(f"no runs {model}_s<seed> in {runs_root}", context={"runs_root": str(runs_root), "model": model})
        out[model] = dirs
    return out


def _paths(spec: str) -> list[Path]:
    return [Path(p) for p in spec.split(",") if p.strip()]


# ------------------------------------------------------------------------------------------ decisions
def _checked(values: Mapping[str, Any], key: str, low: float, where: str) -> float:
    """``values[key]`` as a float in ``[low, 1]``; a gate must not turn missing or undefined data into a decision."""
    x = values.get(key)
    if not _finite(x) or not low <= float(x) <= 1.0:
        raise DataIntegrityError(f"{where}: {key} = {x!r}, expected a finite number in [{low:g}, 1]; no decision is possible",
                                 context={"where": where, "key": key, "value": repr(x)})
    return float(x)


def _check_delta(d: Mapping[str, Any], where: str) -> None:
    """A difference of two metrics and its CI: finite, in [-1, 1], bounds in order."""
    _, lo, hi = (_checked(d, k, -1.0, where) for k in ("diff", "ci_low", "ci_high"))
    if lo > hi:
        raise DataIntegrityError(f"{where}: ci_low {lo} > ci_high {hi}", context={"where": where})


def _passes(d: dict[str, Any], min_delta: float) -> bool:
    return d["diff"] >= min_delta and d["ci_low"] > 0


def decide_g1(deltas: dict[str, dict[str, Any]], thr: G1Thresholds = G1) -> dict[str, Any]:
    """G1 decision from ``{split: paired_macro_bootstrap result}`` (Δ = SAR − optical-only).

    Returns:
        ``{gate, decision, reasons, thresholds}`` with decision PASS, STOP_I2 or INCONCLUSIVE.

    Raises:
        DataIntegrityError: a split of ``thr.splits`` is missing, or its Δ / CI is undefined or impossible.
    """
    missing = [s for s in thr.splits if s not in deltas]
    if missing:
        raise DataIntegrityError(f"G1 needs results for {list(thr.splits)}, missing {missing}", context={"missing": missing})
    reasons = []
    for s in thr.splits:
        d = deltas[s]
        _check_delta(d, f"G1 {s}")
        reasons.append(f"{s}: Δ{thr.metric} = {_fmt(d['diff'])} (95% CI [{_fmt(d['ci_low'])}; {_fmt(d['ci_high'])}], "
                       f"share of resamples with Δ > 0: {_fmt(d.get('frac_positive'), 2)}, events {d.get('events')})"
                       + _incomplete_note(d))
    passing = [s for s in thr.splits if _passes(deltas[s], thr.min_delta)]
    ood = deltas[thr.decision_split]
    any_ci_positive = any(deltas[s]["ci_low"] > 0 for s in thr.splits)
    if passing:
        decision = "PASS"
        reasons.append(f"PASS: Δ ≥ {thr.min_delta} and CI lower bound > 0 on {passing}")
    elif ood["diff"] < thr.min_delta and not any_ci_positive:
        decision = "STOP_I2"
        harmful = [s for s in thr.splits if deltas[s]["ci_high"] < 0]
        reasons.append(f"STOP_I2: Δ({thr.decision_split}) < {thr.min_delta} and no split has a CI lower bound > 0"
                       + (f"; the CI lies below 0 on {harmful}" if harmful else "; the CI covers 0 on every split"))
    else:
        decision = "INCONCLUSIVE"
        reasons.append("INCONCLUSIVE: neither PASS nor STOP_I2 holds; next step in the protocol: add seed 2 to both arms once and "
                       "re-run this gate; a second INCONCLUSIVE counts as STOP_I2")
    return {"gate": "G1", "decision": decision, "reasons": reasons, "thresholds": asdict(thr), "protocol": PROTOCOL_VERSION}


def decide_g2(metrics: dict[str, float], round_: int = 0, thr: G2Thresholds = G2) -> dict[str, Any]:
    """G2 decision from pooled official metrics (``IoU_damaged``, ``mIoU_official``) of the official test split.

    Returns:
        ``{gate, decision, reasons, thresholds, round}``; decision PASS, REPAIR, STOP_I3, BORDERLINE or PASS_WITH_CAVEAT.

    Raises:
        DataIntegrityError: a metric is missing, undefined or outside [0, 1], or ``round_`` is not an integer ≥ 0.
    """
    iou_d, miou = (_checked(metrics, k, 0.0, "G2") for k in ("IoU_damaged", "mIoU_official"))
    if isinstance(round_, bool) or not isinstance(round_, numbers.Integral) or round_ < 0:
        raise DataIntegrityError(f"G2: round must be an integer >= 0, got {round_!r}", context={"round": repr(round_)})
    reasons = [f"IoU_damaged = {iou_d:.4f}, mIoU = {miou:.4f} (round {round_})"]
    if iou_d >= thr.pass_iou_damaged and miou >= thr.pass_miou:
        decision = "PASS"
        reasons.append(f"PASS: IoU_damaged ≥ {thr.pass_iou_damaged} and mIoU ≥ {thr.pass_miou}: both project thresholds are met")
    elif iou_d < thr.repair_iou_damaged:
        decision = "REPAIR" if round_ == 0 else "STOP_I3"
        reasons.append(f"IoU_damaged < {thr.repair_iou_damaged}: " + ("one diagnostic round allowed (sar_aug_mode none vs physical_db, "
                       "DamageLoss weights, pre/post normalisation)" if round_ == 0 else "still below after the diagnostic round -> STOP_I3"))
    else:
        decision = "BORDERLINE" if round_ == 0 else "PASS_WITH_CAVEAT"
        reasons.append("between the REPAIR and PASS thresholds: " + ("the same single diagnostic round" if round_ == 0 else
                       "G3 allowed, the report must state the remaining gap to the literature"))
    return {"gate": "G2", "decision": decision, "reasons": reasons, "thresholds": asdict(thr), "round": int(round_), "protocol": PROTOCOL_VERSION}


def decide_g3(delta: dict[str, Any], thr: G3Thresholds = G3) -> dict[str, Any]:
    """G3 decision from the paired bootstrap of candidate − baseline on ood_test.

    Returns:
        ``{gate, decision, reasons, thresholds}``; decision PASS or STOP_I4.

    Raises:
        DataIntegrityError: Δ, its CI or a per-event Δ is missing, undefined or outside [-1, 1].
    """
    _check_delta(delta, "G3")
    per_event = delta.get("per_event_diff")
    if per_event is None:
        raise DataIntegrityError("G3: per_event_diff is missing; no decision is possible", context={"where": "G3"})
    improved = sorted(e for e in per_event if _checked(per_event, e, -1.0, "G3 per_event_diff") > 0)
    ok_delta = delta["diff"] >= thr.min_delta
    ok_ci = delta["ci_low"] > 0
    ok_events = len(improved) >= thr.min_events_improved
    reasons = [f"Δ{thr.metric} = {_fmt(delta['diff'])} (≥ {thr.min_delta}: {ok_delta}), CI [{_fmt(delta['ci_low'])}; {_fmt(delta['ci_high'])}] "
               f"(low > 0: {ok_ci}), improved events {improved} (≥ {thr.min_events_improved}: {ok_events})" + _incomplete_note(delta)]
    decision = "PASS" if ok_delta and ok_ci and ok_events else "STOP_I4"
    return {"gate": "G3", "decision": decision, "reasons": reasons, "thresholds": asdict(thr), "protocol": PROTOCOL_VERSION}


def pooled_paired_bootstrap(ref: pd.DataFrame, ours: pd.DataFrame, metric: str, *, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Paired cluster bootstrap of a **pooled** metric, Δ = metric(ref) − metric(ours), on the same tiles.

    Scenes (``raw_id``) are resampled with replacement within each event (as in the protocol's macro bootstrap);
    each resample weights the per-scene confusion sums of both tables identically.

    Returns:
        ``{ref, ours, diff, ci_low, ci_high, frac_positive, n_scenes, n_boot, n_boot_valid, n_boot_undefined, seed}``;
        the CI uses the ``n_boot_valid`` replicates in which both values are defined.

    Raises:
        DataIntegrityError: the two tables do not cover the same tiles, or a tile has a different event / raw_id.
    """
    cols = ["tile_id", "raw_id", "event"]
    for name, df in (("reference", ref), ("ours", ours)):
        missing = [c for c in (*cols, *COUNT_COLUMNS) if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"{name} per-tile table lacks columns {missing[:5]}", context={"table": name, "missing": missing})
    a = ref.set_index("tile_id").sort_index()
    b = ours.set_index("tile_id").sort_index()
    if not a.index.equals(b.index):
        only_a, only_b = sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))
        raise DataIntegrityError(f"reference and ours cover different tiles ({len(only_a)} only in reference, {len(only_b)} only in ours)",
                                 context={"only_reference": only_a[:5], "only_ours": only_b[:5]})
    if not (a["raw_id"].astype(str).equals(b["raw_id"].astype(str)) and a["event"].astype(str).equals(b["event"].astype(str))):
        raise DataIntegrityError("reference and ours disagree on raw_id / event of the same tiles", context={})
    sa = a.groupby("raw_id", sort=True)[COUNT_COLUMNS].sum()
    sb = b.groupby("raw_id", sort=True)[COUNT_COLUMNS].sum()
    ev = a.groupby("raw_id", sort=True)["event"].first()
    ma, mb = sa.to_numpy(np.float64), sb.to_numpy(np.float64)
    point_a = float(research_metrics(ma.sum(axis=0).reshape(4, 4))[metric])
    point_b = float(research_metrics(mb.sum(axis=0).reshape(4, 4))[metric])
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(ev.to_numpy() == e) for e in sorted(ev.unique())]
    w = np.zeros((n_boot, len(ev)), dtype=np.float64)
    for g in groups:
        draws = rng.integers(0, g.size, size=(n_boot, g.size))
        for i in range(n_boot):
            w[i] += np.bincount(g[draws[i]], minlength=len(ev))
    va = research_metrics_batch(w @ ma)[metric]
    vb = research_metrics_batch(w @ mb)[metric]
    d = va - vb
    d = d[np.isfinite(d)]
    lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5])) if d.size else (math.nan, math.nan)
    return {"metric": metric, "ref": point_a, "ours": point_b, "diff": point_a - point_b, "ci_low": lo, "ci_high": hi,
            "frac_positive": float((d > 0).mean()) if d.size else math.nan, "n_scenes": int(len(ev)), "n_boot": int(n_boot),
            "n_boot_valid": int(d.size), "n_boot_undefined": int(n_boot - d.size), "seed": int(seed)}


def decide_e1(ref_metrics: dict[str, float], delta: dict[str, Any] | None = None, thr: E1Thresholds = E1) -> dict[str, Any]:
    """E1 decision (protocol 1.1) from the pooled metrics of the published BRIGHT UNet on the official test tiles.

    Args:
        ref_metrics: :func:`research_metrics` of the reference (needs ``IoU_damaged`` and ``F1_loc``).
        delta: optional :func:`pooled_paired_bootstrap` of reference − ours (``IoU_damaged``).

    Returns:
        ``{gate, decision, reasons, thresholds, protocol}``; decision INVALID, COMPOSITION, PIPELINE_GAP or MIXED.

    Raises:
        DataIntegrityError: a metric or Δ is missing, undefined or out of range.
    """
    u, f1_loc = (_checked(ref_metrics, k, 0.0, "E1 reference") for k in (thr.metric, "F1_loc"))
    reasons = [f"reference {thr.metric} = {_fmt(u, 4)}, F1_loc = {_fmt(f1_loc, 4)}"]
    if delta is not None:
        _check_delta(delta, "E1 reference − ours")
        reasons.append(f"Δ = reference − ours = {_fmt(delta['diff'], 4)}, 95% CI [{_fmt(delta['ci_low'], 4)}; {_fmt(delta['ci_high'], 4)}]")
    if f1_loc < thr.min_f1_loc_valid:
        decision = "INVALID"
        reasons.append(f"INVALID: reference F1_loc < {thr.min_f1_loc_valid}: the input may not match what the weights expect; not interpretable")
    elif u < thr.composition_below:
        decision = "COMPOSITION"
        reasons.append(f"COMPOSITION: the published model also stays below {thr.composition_below} on this test set. One model does not show "
                       "that the threshold is out of reach, and the result does not identify the cause (G2 = STOP_I3 stays as recorded)")
    elif u >= thr.pipeline_gap_from and (delta is None or delta["ci_low"] > 0):
        decision = "PIPELINE_GAP"
        reasons.append(f"PIPELINE_GAP: the published model reaches ≥ {thr.pipeline_gap_from} on the same tiles. The two models "
                       "differ in architecture, training data and preprocessing, so the result does not identify the cause of the gap")
    else:
        decision = "MIXED"
        reasons.append("MIXED: none of the other rules holds; the result does not identify the cause")
    return {"gate": "E1", "decision": decision, "reasons": reasons, "thresholds": asdict(thr), "protocol": PROTOCOL_VERSION_E1}


# ------------------------------------------------------------------------------------------ G0
def g0_baseline(models: dict[str, list[Path]], splits: Sequence[str], checkpoints: Sequence[str], *, n_boot: int = 1000,
                seed: int = 0) -> dict[str, Any]:
    """Recompute every protocol metric for existing runs: per event, macro over events, pooled; model comparisons.

    Returns:
        ``{per_event: DataFrame, macro: DataFrame, pooled: DataFrame, comparisons: list, warnings: dict, missing: list}``.
    """
    per_event_rows, macro_rows, pooled_rows, comparisons, missing = [], [], [], [], []
    warnings: dict[str, list[str]] = {}
    loaded: dict[tuple[str, str, str], list[tuple[Path, pd.DataFrame]]] = {}
    for model, runs in models.items():
        for ck in checkpoints:
            for split in splits:
                for run in runs:
                    try:
                        df = load_tiles(run, ck, split)
                    except ResumeError as exc:
                        missing.append(str(exc))
                        continue
                    loaded.setdefault((model, ck, split), []).append((run, df))
    for (model, ck, split), items in sorted(loaded.items()):
        per_run_macro: dict[str, dict[str, float]] = {m: {} for m in ALL_METRICS}
        event_tables = []
        for run, df in items:
            pe = per_event_metrics(df)
            pe.insert(0, "split", split)
            pe.insert(0, "checkpoint", ck)
            pe.insert(0, "run", run.name)
            pe.insert(0, "model", model)
            per_event_rows.append(pe)
            event_tables.append(pe)
            pooled = research_metrics(df)
            pooled_rows.append({"model": model, "run": run.name, "checkpoint": ck, "split": split, **pooled})
            for m in ALL_METRICS:
                per_run_macro[m][run.name] = macro_event(pe, m)["mean"]
        key = f"{model}/{ck}/{split}"
        warnings[key] = support_warnings(event_tables[0])
        mean_pe = pd.concat(event_tables).groupby("event")[list(ALL_METRICS)].mean()
        for m in ALL_METRICS:
            d = describe_seeds(per_run_macro[m])
            vals = mean_pe[m].dropna().to_numpy()
            q25, med, q75 = (float(x) for x in np.percentile(vals, [25, 50, 75])) if vals.size else (math.nan,) * 3
            macro_rows.append({"model": model, "checkpoint": ck, "split": split, "metric": m, "n_runs": d["n"], "macro_mean": d["mean"],
                               "macro_sd": d["sd"], "per_run": ";".join(f"{k}={v:.4f}" for k, v in d["per_run"].items() if _finite(v)),
                               "event_median": med, "event_q25": q25, "event_q75": q75, "event_iqr": q75 - q25})
    names = list(models)
    for ck in checkpoints:
        for split in splits:
            for other in names[1:]:
                a, b = loaded.get((names[0], ck, split)), loaded.get((other, ck, split))
                if not a or not b:
                    continue
                ra = [run_tiles(r.name, df) for r, df in a]
                rb = [run_tiles(r.name, df) for r, df in b]
                for m in PRIMARY_METRICS:
                    res = paired_macro_bootstrap(ra, rb, m, n_boot=n_boot, seed=seed)
                    comparisons.append({"x": names[0], "y": other, "checkpoint": ck, "split": split, **res})
    return {"per_event": pd.concat(per_event_rows, ignore_index=True) if per_event_rows else pd.DataFrame(),
            "macro": pd.DataFrame(macro_rows), "pooled": pd.DataFrame(pooled_rows), "comparisons": comparisons, "warnings": warnings,
            "missing": missing}


def _g0_markdown(res: dict[str, Any], splits: Sequence[str]) -> str:
    macro, pe = res["macro"], res["per_event"]
    lines = [f"# G0: linia bazowa w protokole badawczym {PROTOCOL_VERSION}", "",
             "Makro po zdarzeniach (średnia ± SD po seedach). `last` jest punktem raportowania naukowego, `best` jest pomocniczy.", ""]
    if macro.empty:
        return "\n".join(lines + ["Brak danych."])
    for m in (*PRIMARY_METRICS, "F1_damaged_aux", "mIoU_official", "IoU_damaged"):
        lines += [f"## {m}", "", "| model | split | last | best |", "|---|---|---|---|"]
        for model in macro["model"].unique():
            for split in splits:
                cells = []
                for ck in ("last", "best"):
                    r = macro[(macro.model == model) & (macro.split == split) & (macro.metric == m) & (macro.checkpoint == ck)]
                    cells.append("–" if r.empty else f"{_fmt(r.macro_mean.iloc[0])} ± {_fmt(r.macro_sd.iloc[0])} (n={int(r.n_runs.iloc[0])})")
                lines.append(f"| {model} | {split} | {cells[0]} | {cells[1]} |")
        lines.append("")
    if not pe.empty:
        lines += ["## Per zdarzenie (last, średnia po seedach)", ""]
        cols = ["F1_any_damage", "F1_destroyed", "F1_damaged_aux", "F1_loc", "px_gt_any_damage"]
        sub = pe[pe.checkpoint == "last"]
        if not sub.empty:
            t = sub.groupby(["model", "split", "event"])[cols].mean().reset_index()
            lines += ["| model | split | event | " + " | ".join(cols) + " |", "|" + "---|" * (3 + len(cols))]
            for _, r in t.iterrows():
                lines.append(f"| {r.model} | {r.split} | {r.event} | " + " | ".join(_fmt(r[c]) if c != "px_gt_any_damage" else f"{int(r[c])}" for c in cols) + " |")
            lines.append("")
    if res["comparisons"]:
        lines += ["## Porównania (sparowany bootstrap po scenach w obrębie zdarzeń, Δ = x − y)", "",
                  "| x − y | checkpoint | split | metric | Δ | 95% CI | P(Δ>0) |", "|---|---|---|---|---|---|---|"]
        for c in res["comparisons"]:
            lines.append(f"| {c['x']} − {c['y']} | {c['checkpoint']} | {c['split']} | {c['metric']} | {_fmt(c['diff'])} | "
                         f"[{_fmt(c['ci_low'])}; {_fmt(c['ci_high'])}] | {_fmt(c['frac_positive'], 2)} |")
        lines.append("")
    lines += ["## Ostrzeżenia o liczebności", ""] + [f"- {k}: {w}" for k, ws in res["warnings"].items() for w in ws]
    if res["missing"]:
        lines += ["", "## Brakujące pliki ewaluacji", ""] + [f"- {m}" for m in res["missing"]]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------ helpers
def _finite(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x))


def _incomplete_note(d: Mapping[str, Any]) -> str:
    """Text for bootstrap replicates in which the metric was undefined in some or all events ('' when there are none)."""
    inc, und = int(d.get("n_boot_incomplete") or 0), int(d.get("n_boot_undefined") or 0)
    if not inc and not und:
        return ""
    return (f"; CI from {d.get('n_boot_valid')} of {d.get('n_boot')} resamples: {und} were undefined and dropped, {inc} average over "
            "fewer events than the point estimate")


def _fmt(x: Any, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}" if _finite(x) else "nan"


def _bootstraps(x: list[Path], y: list[Path], checkpoint: str, splits: Sequence[str], metrics: Sequence[str], n_boot: int, seed: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in splits:
        rx = [run_tiles(p.name, load_tiles(p, checkpoint, split)) for p in x]
        ry = [run_tiles(p.name, load_tiles(p, checkpoint, split)) for p in y]
        out[split] = {m: paired_macro_bootstrap(rx, ry, m, n_boot=n_boot, seed=seed) for m in metrics}
    return out


def _write_decision(out: Path, payload: dict[str, Any], md: list[str]) -> None:
    payload["computed_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    atomic_write_json(out / "decision.json", payload)
    atomic_write_text(out / f"{payload['gate'].lower()}_report.md", "\n".join(md) + "\n")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.gates", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="gate", required=True)
    g0 = sub.add_parser("g0", help="recompute the protocol metrics of existing runs (baseline)")
    g0.add_argument("--runs-root", type=Path, default=None)
    g0.add_argument("--models", default="A_r34,B,A_noshift", help="comma list; the first one is compared with the others")
    g0.add_argument("--runs", action="append", default=[], metavar="MODEL=DIR,DIR", help="explicit runs (instead of --runs-root)")
    g0.add_argument("--checkpoints", default="last,best")
    g1 = sub.add_parser("g1", help="optical+SAR vs optical-only")
    g1.add_argument("--sar", required=True, help="comma list of optical+SAR runs (A_r34 seeds)")
    g1.add_argument("--optical", required=True, help="comma list of optical-only runs (same seeds)")
    g2 = sub.add_parser("g2", help="official BRIGHT metrics on the official standard split")
    g2.add_argument("--run", type=Path, required=True)
    g2.add_argument("--round", type=int, default=0, help="0 = first training, 1 = after the single diagnostic round")
    g3 = sub.add_parser("g3", help="improvement vs A_r34 named in the protocol")
    g3.add_argument("--candidate", required=True)
    g3.add_argument("--baseline", required=True)
    e1 = sub.add_parser("e1", help="protocol 1.1: published BRIGHT UNet on the official test tiles (diagnostic of the G2 threshold)")
    e1.add_argument("--reference", type=Path, required=True, help="per_tile.parquet of python -m dmgcd.bright_reference eval")
    e1.add_argument("--ours", type=Path, default=None, help="optional dmgcd run on the same split (round 0 of G2), for the paired Δ")
    for s in (g0, g1, g2, g3, e1):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--log-level", default="INFO")
        if s is not g0:
            s.add_argument("--checkpoint", default="last", choices=("last", "best"))
        if s is not g2:
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
    g0.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    return p.parse_args(argv)


@cli_entry("out", command="gates")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out, args.log_level)
    if args.gate == "g0":
        if args.runs:
            models = {}
            for spec in args.runs:
                name, _, dirs = spec.partition("=")
                models[name] = _paths(dirs)
        elif args.runs_root is not None:
            models = _collect(args.runs_root, [m for m in args.models.split(",") if m])
        else:
            raise ValueError("g0 needs --runs-root or --runs")
        splits = [s for s in args.splits.split(",") if s]
        res = g0_baseline(models, splits, [c for c in args.checkpoints.split(",") if c], n_boot=args.n_boot, seed=args.seed)
        if res["macro"].empty:
            raise ResumeError("G0: no per-tile evaluation file found for any run", context={"missing": res["missing"][:10]})
        atomic_write_csv(res["per_event"], out / "g0_per_event.csv")
        atomic_write_csv(res["macro"], out / "g0_macro.csv")
        atomic_write_csv(res["pooled"], out / "g0_pooled.csv")
        atomic_write_json(out / "g0_baseline.json", {"protocol": PROTOCOL_VERSION, "models": {k: [str(p) for p in v] for k, v in models.items()},
                                                     "splits": splits, "comparisons": res["comparisons"], "warnings": res["warnings"],
                                                     "missing": res["missing"], "macro": res["macro"].to_dict(orient="records")})
        atomic_write_text(out / "g0_report.md", _g0_markdown(res, splits))
        prim = res["macro"][(res["macro"].checkpoint == "last") & res["macro"].metric.isin(PRIMARY_METRICS)]
        summary = ["G0 baseline (last.pt, macro over events):"] + [
            f"  {r.model:10s} {r.split:9s} {r.metric:14s} {_fmt(r.macro_mean)} ± {_fmt(r.macro_sd)} (n={r.n_runs})" for r in prim.itertuples()]
        return CliResult(status="OK", details={"g0_report": str(out / "g0_report.md"), "missing": res["missing"]}, summary=summary)
    if args.gate == "g1":
        deltas = _bootstraps(_paths(args.sar), _paths(args.optical), args.checkpoint, G1.splits, PRIMARY_METRICS, args.n_boot, args.seed)
        dec = decide_g1({s: d[G1.metric] for s, d in deltas.items()})
        dec.update(checkpoint=args.checkpoint, sar=args.sar.split(","), optical=args.optical.split(","), bootstrap=deltas)
        md = [f"# G1: optical+SAR − optical-only ({args.checkpoint}.pt)", "", f"**Decyzja: {dec['decision']}**", ""] + [f"- {r}" for r in dec["reasons"]]
        md += ["", "| split | metric | SAR | optical | Δ | 95% CI | P(Δ>0) | Δ per zdarzenie |", "|---|---|---|---|---|---|---|---|"]
        for s, per in deltas.items():
            for m, d in per.items():
                md.append(f"| {s} | {m} | {_fmt(d['x_mean'])} | {_fmt(d['y_mean'])} | {_fmt(d['diff'])} | [{_fmt(d['ci_low'])}; {_fmt(d['ci_high'])}] | "
                          f"{_fmt(d['frac_positive'], 2)} | " + ", ".join(f"{e}: {_fmt(v)}" for e, v in d["per_event_diff"].items()) + " |")
        _write_decision(out, dec, md)
        return CliResult(status=dec["decision"], details=dec, summary=[f"G1 decision: {dec['decision']}", *dec["reasons"]])
    if args.gate == "g2":
        metrics = research_metrics(load_tiles(args.run, args.checkpoint, G2.split))
        dec = decide_g2(metrics, args.round)
        dec.update(run=str(args.run), checkpoint=args.checkpoint, metrics=metrics)
        md = [f"# G2: oficjalne metryki BRIGHT ({args.checkpoint}.pt, {G2.split})", "", f"**Decyzja: {dec['decision']}**", ""] + [f"- {r}" for r in dec["reasons"]]
        md += ["", "| metric | value |", "|---|---|"] + [f"| {m} | {_fmt(metrics[m], 4)} |" for m in (*OFFICIAL_METRICS, "F1_loc")]
        _write_decision(out, dec, md)
        return CliResult(status=dec["decision"], details=dec, summary=[f"G2 decision: {dec['decision']}", *dec["reasons"]])
    if args.gate == "e1":
        ref = read_parquet(args.reference)
        if "split" in ref.columns:
            ref = ref[ref["split"] == E1.split].reset_index(drop=True)
        if ref.empty:
            raise DataIntegrityError(f"{args.reference}: no tiles of split {E1.split}", context={"path": str(args.reference)})
        ref_metrics = research_metrics(ref)
        delta = None
        if args.ours is not None:
            delta = pooled_paired_bootstrap(ref, load_tiles(args.ours, args.checkpoint, E1.split), E1.metric, n_boot=args.n_boot, seed=args.seed)
        dec = decide_e1(ref_metrics, delta)
        dec.update(reference=str(args.reference), ours=None if args.ours is None else str(args.ours), checkpoint=args.checkpoint,
                   metrics_reference=ref_metrics, bootstrap=delta)
        md = [f"# E1: opublikowany UNet BRIGHT na naszym teście ({E1.split})", "", f"**Decyzja: {dec['decision']}**", ""] + [f"- {r}" for r in dec["reasons"]]
        md += ["", "| metric | reference |", "|---|---|"] + [f"| {m} | {_fmt(ref_metrics[m], 4)} |" for m in (*OFFICIAL_METRICS, "F1_loc")]
        _write_decision(out, dec, md)
        return CliResult(status=dec["decision"], details=dec, summary=[f"E1 decision: {dec['decision']}", *dec["reasons"]])
    deltas = _bootstraps(_paths(args.candidate), _paths(args.baseline), args.checkpoint, (G3.split,), (G3.metric,), args.n_boot, args.seed)
    dec = decide_g3(deltas[G3.split][G3.metric])
    dec.update(checkpoint=args.checkpoint, candidate=args.candidate.split(","), baseline=args.baseline.split(","), bootstrap=deltas)
    md = [f"# G3: kandydat − A_r34 ({args.checkpoint}.pt, {G3.split})", "", f"**Decyzja: {dec['decision']}**", ""] + [f"- {r}" for r in dec["reasons"]]
    _write_decision(out, dec, md)
    return CliResult(status=dec["decision"], details=dec, summary=[f"G3 decision: {dec['decision']}", *dec["reasons"]])


if __name__ == "__main__":
    raise SystemExit(main())
