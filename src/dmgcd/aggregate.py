"""Stage 4 aggregation: mean ± SD over seeds, OOD gap, per-event OOD table, A vs B cluster bootstrap, decision.

``python -m dmgcd.aggregate --runs-root <dir> --out results [--model-a A_r34 --model-b B --ablation A_noshift]``

Input: every ``<runs-root>/<model>_s<seed>/`` with ``eval_summary.json`` (``best.pt``, the checkpoint chosen
on ``val_iid``) and optionally ``eval_summary_last.json`` (``last.pt``), plus ``per_tile_counts*.parquet``
for the bootstrap (written by :mod:`dmgcd.evaluate_run`).

Outputs in ``--out``:

* ``results_table.csv`` / ``results_table.md``: model x checkpoint x split x {score, F1_loc, F1_dmg,
  mIoU_dmg, F1_intact, F1_damaged, F1_destroyed}: n, mean, SD (ddof=1), min, max, q25, q75, IQR; with
  n < 2 the table says "n=1, bez SD" explicitly; plus the research-protocol metrics ``F1_any_damage``,
  ``F1_damaged_aux``, ``mIoU_official``, ``IoU_damaged`` (:mod:`dmgcd.research_metrics`, recomputed from the stored
  confusion, so older ``eval_summary*.json`` files get them too);
* ``ood_per_event.csv``: model x checkpoint x OOD event: mean ± SD of score / F1_loc / F1_dmg / F1_any_damage;

The research protocol's primary report (last.pt, macro over events, event-stratified cluster bootstrap with CIs,
protocol definition of F1_destroyed) is ``python -m dmgcd.gates g0``; this module keeps the Stage 4 tables.
* ``aggregate.json``: everything above plus the OOD gap (test_iid − ood_test per seed -> mean ± SD), the
  A vs B comparison (paired per-seed differences + cluster bootstrap of the ood_test score difference,
  1000 resamples of ``raw_id`` clusters, seed 0, the same resample for both models: median, 95% CI,
  share of positive differences, two-sided bootstrap p) and the A vs A_noshift ablation (n=1, indicative);
* ``decision.json``: B accepted iff mean(OOD score B − A) > max(SD_A, SD_B) AND mean test_iid score
  B ≥ mean test_iid A − 0.01 AND the bootstrap CI lower bound is > 0 for ≥ 2 of the 3 seed pairs (with
  fewer than 2 pairs it cannot hold; ``complete: false`` marks fewer than 3); otherwise A. The reasons
  carry the numbers.
* ``iid_vs_ood.png``: score bars ± SD per model and split.

Exit codes: 0 OK, 3 inconsistent per-tile data (A and B evaluated on different tiles), 6 no runs, 1 other.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmgcd.data.tables import atomic_write_csv, read_parquet
from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, cli_entry
from dmgcd.evaluate_run import COUNT_COLUMNS, per_tile_name, summary_name
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.logging_utils import setup_logging
from dmgcd.research_metrics import research_metrics

__all__ = [
    "METRICS",
    "SPLITS",
    "RUN_NAME",
    "describe",
    "fmt_mean_sd",
    "collect_runs",
    "scores_from_confusions",
    "cluster_bootstrap_diff",
    "decide",
    "aggregate",
    "main",
]

log = logging.getLogger(__name__)

METRICS = ("score", "F1_loc", "F1_dmg", "mIoU_dmg", "F1_intact", "F1_damaged", "F1_destroyed",
           "F1_any_damage", "F1_damaged_aux", "mIoU_official", "IoU_damaged")
RESEARCH_FROM_CONFUSION = ("F1_any_damage", "F1_damaged_aux", "mIoU_official", "IoU_damaged")
SPLITS = ("val_iid", "test_iid", "ood_test")
RUN_NAME = re.compile(r"^(?P<model>.+)_s(?P<seed>\d+)$")
IID_TOLERANCE = 0.01
_EPS = 1e-6


# ------------------------------------------------------------------------------------------ statistics
def describe(values: list[float]) -> dict[str, Any]:
    """n, mean, SD (ddof=1; None for n < 2), min, max, q25, q75, IQR of the finite ``values``."""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "q25": None, "q75": None, "iqr": None}
    q25, q75 = (float(x) for x in np.percentile(v, [25, 75]))
    return {"n": n, "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if n >= 2 else None, "min": float(v.min()),
            "max": float(v.max()), "q25": q25, "q75": q75, "iqr": q75 - q25}


def fmt_mean_sd(d: dict[str, Any], digits: int = 4) -> str:
    """``"0.6123 ± 0.0210"``; ``"0.6123 (n=1, bez SD)"`` for one value; ``"-"`` for none."""
    if not d or d.get("n", 0) == 0 or d.get("mean") is None:
        return "-"
    if d["sd"] is None:
        return f"{d['mean']:.{digits}f} (n=1, bez SD)"
    return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"


def scores_from_confusions(conf: np.ndarray) -> np.ndarray:
    """Vectorised ``metrics_from_confusion(c)["score"]`` for ``conf`` of shape ``(N, 4, 4)`` (or ``(N, 16)``).

    Same definitions as :mod:`dmgcd.metrics`: F1_loc on building vs background, F1_c on GT-building rows,
    F1_dmg = harmonic mean of the present classes (eps 1e-6), absent class (no GT, no prediction) skipped,
    NaN parts count as 0 in ``score = 0.3 F1_loc + 0.7 F1_dmg``.
    """
    c = np.asarray(conf, dtype=np.float64).reshape(-1, 4, 4)
    tp_loc = c[:, 1:, 1:].sum(axis=(1, 2))
    fp_loc = c[:, 0, 1:].sum(axis=1)
    fn_loc = c[:, 1:, 0].sum(axis=1)
    d_loc = 2 * tp_loc + fp_loc + fn_loc
    f1_loc = np.where(d_loc > 0, 2 * tp_loc / np.where(d_loc > 0, d_loc, 1.0), 0.0)
    inv_sum = np.zeros(c.shape[0])
    n_present = np.zeros(c.shape[0])
    for k in (1, 2, 3):
        tp = c[:, k, k]
        gt_k = c[:, k, :].sum(axis=1)
        pred_k = c[:, 1:, k].sum(axis=1)
        present = ~((gt_k == 0) & (pred_k == 0))
        d = 2 * tp + (pred_k - tp) + (gt_k - tp)
        f1 = np.where(d > 0, 2 * tp / np.where(d > 0, d, 1.0), np.nan)
        ok = present & ~np.isnan(f1)
        inv_sum += np.where(ok, 1.0 / (np.nan_to_num(f1) + _EPS), 0.0)
        n_present += ok
    f1_dmg = np.where(n_present > 0, n_present / np.where(inv_sum > 0, inv_sum, 1.0), 0.0)
    return 0.3 * f1_loc + 0.7 * f1_dmg


def _cluster_counts(df: pd.DataFrame, cluster: str) -> pd.DataFrame:
    return df.groupby(cluster, sort=True)[COUNT_COLUMNS].sum()


def cluster_bootstrap_diff(tiles_a: pd.DataFrame, tiles_b: pd.DataFrame, *, cluster: str = "raw_id", n_boot: int = 1000,
                           seed: int = 0) -> dict[str, Any]:
    """Paired cluster bootstrap of ``score(B) - score(A)`` on one split.

    Clusters (``raw_id`` by default) are resampled with replacement; both models get the same resample.

    Returns:
        ``{diff, median, ci_low, ci_high, frac_positive, p_boot, n_clusters, n_boot, seed, cluster}``.

    Raises:
        DataIntegrityError: the two models were evaluated on different clusters.
    """
    ca, cb = _cluster_counts(tiles_a, cluster), _cluster_counts(tiles_b, cluster)
    if list(ca.index) != list(cb.index):
        only_a = sorted(set(ca.index) - set(cb.index))[:5]
        only_b = sorted(set(cb.index) - set(ca.index))[:5]
        raise DataIntegrityError(f"bootstrap: models evaluated on different {cluster} sets (only A: {only_a}, only B: {only_b})",
                                 context={"only_a": only_a, "only_b": only_b})
    xa, xb = ca.to_numpy(dtype=np.float64), cb.to_numpy(dtype=np.float64)
    n = xa.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    w = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)  # (n_boot, n) resample weights
    diffs = scores_from_confusions(w @ xb) - scores_from_confusions(w @ xa)
    point = float(scores_from_confusions(xb.sum(axis=0)[None])[0] - scores_from_confusions(xa.sum(axis=0)[None])[0])
    lo, med, hi = (float(x) for x in np.percentile(diffs, [2.5, 50, 97.5]))
    frac_pos = float((diffs > 0).mean())
    p = float(min(1.0, 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"diff": point, "median": med, "ci_low": lo, "ci_high": hi, "frac_positive": frac_pos, "p_boot": p,
            "n_clusters": int(n), "n_boot": int(n_boot), "seed": int(seed), "cluster": cluster}


# ------------------------------------------------------------------------------------------ collection
def collect_runs(runs_root: Path) -> dict[str, dict[int, Path]]:
    """``{model: {seed: run_dir}}`` of the run directories that hold ``eval_summary.json``."""
    out: dict[str, dict[int, Path]] = {}
    for d in sorted(Path(runs_root).iterdir()) if Path(runs_root).is_dir() else []:
        m = RUN_NAME.match(d.name)
        if d.is_dir() and m and (d / summary_name("best")).is_file():
            out.setdefault(m.group("model"), {})[int(m.group("seed"))] = d
    return out


def _load_summary(run_dir: Path, tag: str) -> dict[str, Any] | None:
    path = run_dir / summary_name(tag)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _value(m: dict[str, Any], metric: str) -> float | None:
    """``m[metric]``; research-protocol metrics are recomputed from ``m["confusion"]`` (NaN = undefined -> None)."""
    if metric in RESEARCH_FROM_CONFUSION:
        if "confusion" not in m:
            return None
        v = research_metrics(m["confusion"])[metric]
        return None if math.isnan(v) else float(v)
    v = m.get(metric)
    return None if v is None else float(v)


def _metric(summary: dict[str, Any] | None, split: str, metric: str) -> float | None:
    if summary is None or split not in summary:
        return None
    return _value(summary[split]["global"], metric)


# ------------------------------------------------------------------------------------------ decision
def decide(a_ood: dict[int, float], b_ood: dict[int, float], a_iid: dict[int, float], b_iid: dict[int, float],
           boot: dict[int, dict[str, Any]], model_a: str = "A", model_b: str = "B") -> dict[str, Any]:
    """Decision rule of the plan (module docstring) on per-seed ood_test / test_iid scores (best.pt)."""
    seeds = sorted(set(a_ood) & set(b_ood))
    diffs = [b_ood[s] - a_ood[s] for s in seeds]
    sd_a = describe(list(a_ood.values()))["sd"]
    sd_b = describe(list(b_ood.values()))["sd"]
    mean_diff = float(np.mean(diffs)) if diffs else None
    threshold = max(x for x in (sd_a, sd_b) if x is not None) if (sd_a is not None or sd_b is not None) else None
    iid_a = describe(list(a_iid.values()))["mean"]
    iid_b = describe(list(b_iid.values()))["mean"]
    pairs = [s for s in seeds if s in boot]
    positive = [s for s in pairs if boot[s]["ci_low"] > 0]
    need = 2  # "for >= 2 of 3 seed pairs"; with fewer than 2 pairs the condition cannot hold
    c1 = mean_diff is not None and threshold is not None and mean_diff > threshold
    c2 = iid_a is not None and iid_b is not None and iid_b >= iid_a - IID_TOLERANCE
    c3 = len(positive) >= need
    reasons = [
        f"(1) mean OOD score diff {model_b}−{model_a} = {mean_diff:.4f} vs max(SD_A, SD_B) = {threshold:.4f} -> {'OK' if c1 else 'NO'}"
        if mean_diff is not None and threshold is not None else f"(1) needs >= 2 seeds per model for SD (seeds {seeds}) -> NO",
        f"(2) mean test_iid {model_b} {iid_b:.4f} >= {model_a} {iid_a:.4f} − {IID_TOLERANCE} -> {'OK' if c2 else 'NO'}"
        if iid_a is not None and iid_b is not None else "(2) test_iid missing -> NO",
        f"(3) bootstrap CI low > 0 for {len(positive)}/{len(pairs)} seed pairs (need {need}) "
        f"{ {s: round(boot[s]['ci_low'], 4) for s in pairs} } -> {'OK' if c3 else 'NO'}",
    ]
    accepted = bool(c1 and c2 and c3)
    return {
        "decision": model_b if accepted else model_a, "b_accepted": accepted, "complete": len(pairs) >= 3,
        "conditions": {"ood_gain_exceeds_sd": c1, "iid_not_worse": c2, "bootstrap_pairs": c3},
        "numbers": {"seeds": seeds, "ood_diff_per_seed": dict(zip(seeds, diffs)), "mean_ood_diff": mean_diff, "sd_ood_A": sd_a,
                    "sd_ood_B": sd_b, "threshold": threshold, "mean_test_iid_A": iid_a, "mean_test_iid_B": iid_b,
                    "bootstrap_ci_low": {s: boot[s]["ci_low"] for s in pairs}, "pairs_positive": positive},
        "reasons": reasons, "checkpoint": "best (selected on val_iid)",
    }


# ------------------------------------------------------------------------------------------ main work
def _table(runs: dict[str, dict[int, Path]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    for model, seeds in runs.items():
        for tag in ("best", "last"):
            sums = {s: _load_summary(d, tag) for s, d in seeds.items()}
            if all(v is None for v in sums.values()):
                continue
            for split in SPLITS:
                for metric in METRICS:
                    vals = {s: _metric(sm, split, metric) for s, sm in sums.items()}
                    d = describe([v for v in vals.values() if v is not None])
                    if d["n"] == 0:
                        continue
                    d["per_seed"] = {s: v for s, v in vals.items() if v is not None}
                    stats.setdefault(model, {}).setdefault(tag, {}).setdefault(split, {})[metric] = d
                    rows.append({"model": model, "checkpoint": tag, "split": split, "metric": metric, **{k: d[k] for k in
                                 ("n", "mean", "sd", "min", "max", "q25", "q75", "iqr")}, "mean_sd": fmt_mean_sd(d)})
    return rows, stats


def _ood_gap(stats: dict[str, Any]) -> dict[str, Any]:
    gap: dict[str, Any] = {}
    for model, tags in stats.items():
        for tag, splits in tags.items():
            t, o = splits.get("test_iid", {}).get("score"), splits.get("ood_test", {}).get("score")
            if not t or not o:
                continue
            per_seed = {s: t["per_seed"][s] - o["per_seed"][s] for s in t["per_seed"] if s in o["per_seed"]}
            d = describe(list(per_seed.values()))
            d["per_seed"] = per_seed
            gap.setdefault(model, {})[tag] = d
    return gap


def _ood_per_event(runs: dict[str, dict[int, Path]]) -> pd.DataFrame:
    rows = []
    for model, seeds in runs.items():
        for tag in ("best", "last"):
            per: dict[str, dict[str, list[float]]] = {}
            for d in seeds.values():
                sm = _load_summary(d, tag)
                if not sm or "ood_test" not in sm:
                    continue
                for event, m in sm["ood_test"]["per_event"].items():
                    for metric in ("score", "F1_loc", "F1_dmg", "F1_any_damage"):
                        v = _value(m, metric)
                        per.setdefault(event, {}).setdefault(metric, []).append(float("nan") if v is None else float(v))
            for event, mets in sorted(per.items()):
                row: dict[str, Any] = {"model": model, "checkpoint": tag, "event": event}
                for metric, vals in mets.items():
                    d = describe(vals)
                    row[f"{metric}_n"], row[f"{metric}_mean"], row[f"{metric}_sd"], row[metric] = d["n"], d["mean"], d["sd"], fmt_mean_sd(d)
                rows.append(row)
    return pd.DataFrame(rows)


def _tiles(run_dir: Path, tag: str, split: str) -> pd.DataFrame:
    df = read_parquet(run_dir / per_tile_name(tag))
    return df[df["split"] == split]


def _compare(runs: dict[str, dict[int, Path]], model_a: str, model_b: str, split: str, cluster: str, n_boot: int, seed: int) -> dict[str, Any]:
    a, b = runs.get(model_a, {}), runs.get(model_b, {})
    seeds = sorted(set(a) & set(b))
    out: dict[str, Any] = {"model_a": model_a, "model_b": model_b, "split": split, "seeds": seeds, "pairs": {}}
    for s in seeds:
        sa, sb = _load_summary(a[s], "best"), _load_summary(b[s], "best")
        va, vb = _metric(sa, split, "score"), _metric(sb, split, "score")
        entry: dict[str, Any] = {"score_A": va, "score_B": vb, "paired_diff": None if va is None or vb is None else vb - va}
        if (a[s] / per_tile_name("best")).is_file() and (b[s] / per_tile_name("best")).is_file():
            ta, tb = _tiles(a[s], "best", split), _tiles(b[s], "best", split)
            if len(ta) and len(tb):
                entry["bootstrap"] = cluster_bootstrap_diff(ta, tb, cluster=cluster, n_boot=n_boot, seed=seed)
        out["pairs"][s] = entry
    diffs = [e["paired_diff"] for e in out["pairs"].values() if e["paired_diff"] is not None]
    out["paired_diff"] = describe(diffs)
    return out


def _plot(stats: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(stats)
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(models), 4.0))
    width = 0.8 / len(SPLITS)
    for i, split in enumerate(SPLITS):
        means = [stats[m].get("best", {}).get(split, {}).get("score", {}).get("mean") or 0.0 for m in models]
        sds = [stats[m].get("best", {}).get(split, {}).get("score", {}).get("sd") or 0.0 for m in models]
        ax.bar(np.arange(len(models)) + (i - 1) * width, means, width, yerr=sds, capsize=3, label=split)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([f"{m}\n(n={stats[m].get('best', {}).get('test_iid', {}).get('score', {}).get('n', 0)})" for m in models])
    ax.set_ylabel("score (best.pt), mean ± SD")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("IID vs OOD")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)


def _markdown(rows: list[dict[str, Any]], gap: dict[str, Any], comp: dict[str, Any] | None, abl: dict[str, Any] | None,
              decision: dict[str, Any] | None, runs: dict[str, dict[int, Path]]) -> str:
    lines = ["# Stage 4 results", ""]
    for model, seeds in runs.items():
        lines.append(f"- **{model}**: n={len(seeds)} (seeds {sorted(seeds)})")
    for tag in ("best", "last"):
        sub = [r for r in rows if r["checkpoint"] == tag]
        if not sub:
            continue
        lines += ["", f"## {tag}.pt ({'checkpoint selected on val_iid' if tag == 'best' else 'end of training'}) — mean ± SD (ddof=1)", ""]
        lines += ["| model (n) | split | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        for model in runs:
            for split in SPLITS:
                cells = {r["metric"]: r for r in sub if r["model"] == model and r["split"] == split}
                if not cells:
                    continue
                n = max(r["n"] for r in cells.values())
                lines.append(f"| {model} (n={n}) | {split} | " + " | ".join(cells[m]["mean_sd"] if m in cells else "-" for m in METRICS) + " |")
    if gap:
        lines += ["", "## OOD gap (test_iid − ood_test score, per seed)", ""]
        for model, tags in gap.items():
            for tag, d in tags.items():
                lines.append(f"- {model} {tag}.pt: {fmt_mean_sd(d)}")
    if comp:
        lines += ["", f"## {comp['model_b']} vs {comp['model_a']} on {comp['split']} (best.pt)", "",
                  f"paired per-seed differences: {fmt_mean_sd(comp['paired_diff'])}", "",
                  "| seed | score A | score B | diff | bootstrap median | 95% CI | P(diff>0) | p |", "|---|---|---|---|---|---|---|---|"]
        for s, e in comp["pairs"].items():
            bt = e.get("bootstrap")
            ci = f"[{bt['ci_low']:.4f}, {bt['ci_high']:.4f}]" if bt else "-"
            lines.append(f"| {s} | {e['score_A']:.4f} | {e['score_B']:.4f} | {e['paired_diff']:.4f} | "
                         f"{bt['median']:.4f} | {ci} | {bt['frac_positive']:.3f} | {bt['p_boot']:.3f} |" if bt and e["paired_diff"] is not None
                         else f"| {s} | {e['score_A']} | {e['score_B']} | {e['paired_diff']} | - | - | - | - |")
    if abl:
        lines += ["", f"## Ablation {abl['model_b']} vs {abl['model_a']} (n=1, orientacyjnie)", ""]
        for s, e in abl["pairs"].items():
            bt = e.get("bootstrap")
            extra = f", bootstrap 95% CI [{bt['ci_low']:.4f}, {bt['ci_high']:.4f}]" if bt else ""
            lines.append(f"- seed {s}: {abl['model_b']} − {abl['model_a']} ood_test score {e['paired_diff']}{extra}")
    if decision:
        lines += ["", f"## Decision: **{decision['decision']}**" + ("" if decision["complete"] else " (incomplete: fewer than 3 seed pairs)"), ""]
        lines += [f"- {r}" for r in decision["reasons"]]
    return "\n".join(lines) + "\n"


def aggregate(runs_root: Path, out: Path, *, model_a: str = "A_r34", model_b: str = "B", ablation: str = "A_noshift",
              cluster: str = "raw_id", n_boot: int = 1000, seed: int = 0, plot: bool = True) -> dict[str, Any]:
    """Compute and write all outputs (module docstring); returns the ``aggregate.json`` payload.

    Raises:
        ConfigMismatchError: no evaluated runs under ``runs_root``.
    """
    runs = collect_runs(runs_root)
    if not runs:
        raise ConfigMismatchError(f"no evaluated runs (<model>_s<seed>/eval_summary.json) under {runs_root}", context={"runs_root": str(runs_root)})
    rows, stats = _table(runs)
    gap = _ood_gap(stats)
    per_event = _ood_per_event(runs)
    comp = _compare(runs, model_a, model_b, "ood_test", cluster, n_boot, seed) if model_a in runs and model_b in runs else None
    abl = _compare(runs, model_a, ablation, "ood_test", cluster, n_boot, seed) if model_a in runs and ablation in runs else None
    if abl is not None:
        abl["note"] = "n=1, orientacyjnie (ablation of the misregistration augmentation)"
    decision = None
    if comp is not None:
        def per_seed(model: str, split: str) -> dict[int, float]:
            return {int(s): float(v) for s, v in stats.get(model, {}).get("best", {}).get(split, {}).get("score", {}).get("per_seed", {}).items()}

        boot = {int(s): e["bootstrap"] for s, e in comp["pairs"].items() if "bootstrap" in e}
        decision = decide(per_seed(model_a, "ood_test"), per_seed(model_b, "ood_test"), per_seed(model_a, "test_iid"),
                          per_seed(model_b, "test_iid"), boot, model_a=model_a, model_b=model_b)
    out = Path(out)
    table = pd.DataFrame(rows)
    atomic_write_csv(table, out / "results_table.csv")
    atomic_write_csv(per_event, out / "ood_per_event.csv")
    atomic_write_text(out / "results_table.md", _markdown(rows, gap, comp, abl, decision, runs))
    if decision is not None:
        atomic_write_json(out / "decision.json", decision)
    else:
        log.warning("no decision: need evaluated runs of both %s and %s (found %s)", model_a, model_b, sorted(runs))
    if plot:
        _plot(stats, out / "iid_vs_ood.png")
    payload = {"runs": {m: {s: str(d) for s, d in seeds.items()} for m, seeds in runs.items()}, "stats": stats, "ood_gap": gap,
               "a_vs_b": comp, "ablation": abl, "decision": decision}
    atomic_write_json(out / "aggregate.json", payload)
    return payload


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.aggregate", description=__doc__.splitlines()[0])
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model-a", default="A_r34")
    p.add_argument("--model-b", default="B")
    p.add_argument("--ablation", default="A_noshift")
    p.add_argument("--cluster", default="raw_id", choices=["raw_id", "event"])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="aggregate")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    res = aggregate(args.runs_root, args.out, model_a=args.model_a, model_b=args.model_b, ablation=args.ablation,
                    cluster=args.cluster, n_boot=args.n_boot, seed=args.seed, plot=not args.no_plot)
    summary = [f"aggregate: {', '.join(f'{m} n={len(s)}' for m, s in res['runs'].items())} -> {args.out}"]
    if res["decision"] is not None:
        summary.append(f"  decision: {res['decision']['decision']}" + ("" if res["decision"]["complete"] else " (incomplete)"))
        summary += [f"    {r}" for r in res["decision"]["reasons"]]
    return CliResult(status="OK", details=res, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
