"""Stage 5 evaluation: strict, boundary-tolerant (3 px) and component metrics per event / event type / class,
with cluster-bootstrap confidence intervals.

``python -m dmgcd.eval --run-dir <dir> --splits test_iid,ood_test [--tta] [--temperature <json>] [--tau 0.5]
[--checkpoint best|last] [--allow-restricted-eval] [--all-seeds <runs-root> --model <name>] --out eval``

* Checkpoint: ``best.pt`` (default) must have ``best_split == "val_iid"`` (otherwise exit 6); ``--checkpoint last``
  evaluates ``last.pt`` (end of training) under the label ``<run>_last`` — Stage 4 showed that the val_iid
  selection is noisy, so both are reported. License track checked with ``purpose="eval"``; ``ood_ext`` only
  with ``--allow-restricted-eval`` (otherwise exit 4) and written to a SEPARATE section
  ``<out>/<run>/restricted/ood_ext/``.
* Inference: FP16 autocast on CUDA, FP32 probabilities; prediction 0 where ``σ(loc) < τ`` else
  ``argmax(dmg) + 1``; ``--tta`` = mean probabilities over identity / flip H / flip V / rot180;
  ``--temperature`` divides the logits by ``T_loc`` / ``T_dmg`` (confidence and entropy change; with
  ``τ = 0.5`` the class map does not).
* Streaming (no pixel predictions are stored): per tile the 4x4 confusion, relaxed counts (r = 3) for
  intact / damaged / destroyed / building, component counts (:mod:`dmgcd.components`), mean top-1 confidence
  and entropy on GT building pixels and the error counts the gallery ranks by -> ``per_tile.parquet``.
* Aggregates: global, per event, per event type and per class — strict + ``F1_r(3)`` + component metrics; 95 %
  CI by cluster bootstrap over ``raw_id`` (1000 resamples, seed 0) for ``score`` and ``F1_dmg`` (global and
  per event).
* Outputs per split: ``<out>/<label>/<split>/{metrics_global.json, metrics_per_event.csv,
  metrics_per_type.csv, component_confusion.csv, per_tile.parquet, confusion.png}``. A split whose
  ``metrics_global.json`` carries the same freshness key (checkpoint sha256, TTA, temperature, τ, schema) is
  not recomputed (``--force`` recomputes).
* ``--all-seeds <runs-root> --model <name>``: evaluates every ``<runs-root>/<name>_s<seed>`` (``--run-dir`` is
  then optional) and writes ``<out>/<name>/summary_seeds.csv`` (``summary_seeds_last.csv`` for last.pt):
  mean ± SD (ddof=1) over seeds per split and metric.

Exit codes: 0 OK, 2 environment, 3 data, 4 license, 6 checkpoint / selection / manifest, 1 unexpected.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dmgcd.aggregate import describe
from dmgcd.components import component_columns, component_metrics, counts_to_row, sum_component_columns, tile_components
from dmgcd.data.tables import atomic_write_csv, atomic_write_parquet, read_parquet
from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, LicenseTrackError, ResumeError, cli_entry
from dmgcd.evaluate_run import COUNT_COLUMNS, named_metrics, tile_confusions
from dmgcd.inference import RunModel, Temperature, load_temperature, parse_run_name, pixel_confidence, predict_from_probs, resolve_device
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.tolerant import RELAXED_TARGETS, relaxed_class_counts, relaxed_columns, scores_from_columns

__all__ = [
    "EVAL_SCHEMA",
    "SPLITS",
    "META_COLUMNS",
    "ERROR_COLUMNS",
    "BORDER_PX",
    "per_tile_stats",
    "score_f1dmg_from_confusions",
    "cluster_bootstrap_ci",
    "aggregate_group",
    "summarise_split",
    "evaluate_split",
    "load_per_tile",
    "summary_seeds",
    "main",
]

log = logging.getLogger(__name__)

EVAL_SCHEMA = 1
SPLITS = ("val_iid", "test_iid", "ood_test", "ood_ext")
META_COLUMNS = ["tile_id", "raw_id", "event", "event_type", "split"]
ERROR_COLUMNS = ["n_gt_bldg", "n_valid", "err_bldg", "err_total", "err_border", "dmg_fn", "dmg_fp", "loc_fn", "dd_conf",
                 "mean_conf", "mean_entropy"]
BORDER_PX = 16
N_BOOT = 1000
_EPS = 1e-6


# ------------------------------------------------------------------------------------------ per tile
def _border_mask(h: int, w: int, px: int, device: torch.device) -> torch.Tensor:
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    m[:px] = True
    m[-px:] = True
    m[:, :px] = True
    m[:, -px:] = True
    return m


def per_tile_stats(pred: torch.Tensor, gt: torch.Tensor, q: torch.Tensor, s: torch.Tensor, *, relaxed_r: int = 3,
                   border_px: int = BORDER_PX, ignore_index: int = 255) -> list[dict[str, Any]]:
    """Counts of one batch, one dict per tile (columns: confusion, relaxed, component, error statistics).

    Args:
        pred: int64 ``(B, H, W)`` class map; gt: int64 ``(B, H, W)`` with ``ignore_index``.
        q, s: FP32 probabilities ``(B, H, W)`` and ``(B, 3, H, W)`` (confidence / entropy).
    """
    b, h, w = gt.shape
    conf = tile_confusions(pred, gt, ignore_index).reshape(b, 16).cpu().numpy()
    rel = relaxed_class_counts(pred, gt, relaxed_r, ignore_index).reshape(b, -1).cpu().numpy()
    pconf, pent = pixel_confidence(q, s)
    valid = gt != ignore_index
    bld = valid & (gt >= 1) & (gt <= 3)
    wrong = valid & (pred != gt)
    border = _border_mask(h, w, border_px, gt.device).unsqueeze(0)
    dims = (1, 2)
    n_bld = bld.sum(dims)
    stats = {
        "n_gt_bldg": n_bld,
        "n_valid": valid.sum(dims),
        "err_bldg": (bld & wrong).sum(dims),
        "err_total": wrong.sum(dims),
        "err_border": (wrong & border).sum(dims),
        "dmg_fn": (valid & ((gt == 2) | (gt == 3)) & (pred <= 1)).sum(dims),
        "dmg_fp": (valid & (gt <= 1) & (pred >= 2)).sum(dims),
        "loc_fn": (bld & (pred == 0)).sum(dims),
        "dd_conf": (valid & (((gt == 2) & (pred == 3)) | ((gt == 3) & (pred == 2)))).sum(dims),
    }
    stats_np = {k: v.cpu().numpy().astype(np.int64) for k, v in stats.items()}
    bf = bld.to(torch.float32)
    denom = n_bld.to(torch.float32)
    mean_conf = ((pconf * bf).sum(dims) / denom.clamp_min(1)).cpu().numpy()
    mean_ent = ((pent * bf).sum(dims) / denom.clamp_min(1)).cpu().numpy()
    has_bld = n_bld.cpu().numpy() > 0
    gt_np, pred_np = gt.cpu().numpy(), pred.cpu().numpy()
    rcols = relaxed_columns()
    rows = []
    for i in range(b):
        row: dict[str, Any] = dict(zip(COUNT_COLUMNS, (int(v) for v in conf[i])))
        row.update(zip(rcols, (int(v) for v in rel[i])))
        row.update(counts_to_row(tile_components(gt_np[i], pred_np[i], ignore_index)))
        row.update({k: int(v[i]) for k, v in stats_np.items()})
        row["mean_conf"] = float(mean_conf[i]) if has_bld[i] else math.nan
        row["mean_entropy"] = float(mean_ent[i]) if has_bld[i] else math.nan
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------ statistics
def score_f1dmg_from_confusions(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``(score, F1_dmg)`` of :func:`dmgcd.metrics.metrics_from_confusion` for ``(N, 4, 4)`` / ``(N, 16)``.

    F1_dmg: harmonic mean (eps 1e-6) of the present classes; a class with neither GT nor prediction on building
    pixels is skipped; no class present -> NaN (score then uses 0, as the metric does).
    """
    c = np.asarray(conf, dtype=np.float64).reshape(-1, 4, 4)
    tp_loc = c[:, 1:, 1:].sum(axis=(1, 2))
    d_loc = 2 * tp_loc + c[:, 0, 1:].sum(axis=1) + c[:, 1:, 0].sum(axis=1)
    f1_loc = np.where(d_loc > 0, 2 * tp_loc / np.where(d_loc > 0, d_loc, 1.0), 0.0)
    inv = np.zeros(c.shape[0])
    npres = np.zeros(c.shape[0])
    for k in (1, 2, 3):
        tp = c[:, k, k]
        gt_k = c[:, k, :].sum(axis=1)
        pred_k = c[:, 1:, k].sum(axis=1)
        d = gt_k + pred_k
        present = d > 0
        f1 = np.where(present, 2 * tp / np.where(present, d, 1.0), 0.0)
        inv += np.where(present, 1.0 / (f1 + _EPS), 0.0)
        npres += present
    f1_dmg = np.where(npres > 0, npres / np.where(inv > 0, inv, 1.0), np.nan)
    return 0.3 * f1_loc + 0.7 * np.nan_to_num(f1_dmg), f1_dmg


def cluster_bootstrap_ci(df: pd.DataFrame, *, cluster: str = "raw_id", n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """95 % percentile CI of ``score`` and ``F1_dmg`` by resampling ``cluster`` groups with replacement.

    Returns:
        ``{score_ci_low, score_ci_high, F1_dmg_ci_low, F1_dmg_ci_high, n_clusters, n_boot, seed}`` (NaN bounds
        with fewer than 2 clusters).
    """
    sums = df.groupby(cluster, sort=True)[COUNT_COLUMNS].sum().to_numpy(dtype=np.float64)
    n = sums.shape[0]
    out: dict[str, Any] = {"n_clusters": int(n), "n_boot": int(n_boot), "seed": int(seed), "cluster": cluster}
    if n < 2:
        out.update(score_ci_low=math.nan, score_ci_high=math.nan, F1_dmg_ci_low=math.nan, F1_dmg_ci_high=math.nan)
        return out
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    w = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
    score, f1 = score_f1dmg_from_confusions(w @ sums)
    out["score_ci_low"], out["score_ci_high"] = (float(x) for x in np.percentile(score, [2.5, 97.5]))
    f1_ok = f1[~np.isnan(f1)]
    if f1_ok.size:
        out["F1_dmg_ci_low"], out["F1_dmg_ci_high"] = (float(x) for x in np.percentile(f1_ok, [2.5, 97.5]))
    else:
        out["F1_dmg_ci_low"] = out["F1_dmg_ci_high"] = math.nan
    return out


def aggregate_group(df: pd.DataFrame) -> dict[str, Any]:
    """Strict, relaxed (r = 3) and component metrics of a group of per-tile rows (no CI)."""
    strict = named_metrics(df[COUNT_COLUMNS].to_numpy(dtype=np.int64).sum(axis=0))
    rel = scores_from_columns(df[relaxed_columns()].sum())
    comp = {"all": component_metrics(*sum_component_columns(df)),
            "border": component_metrics(*sum_component_columns(df, "border")),
            "interior": component_metrics(*sum_component_columns(df, "interior"))}
    return {"strict": strict, "relaxed_r3": rel, "component": comp, "n_tiles": int(len(df)), "n_raw": int(df["raw_id"].nunique()),
            "mean_conf_bldg": _weighted(df, "mean_conf"), "mean_entropy_bldg": _weighted(df, "mean_entropy")}


def _weighted(df: pd.DataFrame, col: str) -> float:
    w = df["n_gt_bldg"].to_numpy(dtype=np.float64)
    v = df[col].to_numpy(dtype=np.float64)
    ok = (w > 0) & ~np.isnan(v)
    return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else math.nan


def _flat(group: dict[str, Any]) -> dict[str, Any]:
    s = group["strict"]
    row = {"n_tiles": group["n_tiles"], "n_raw": group["n_raw"], "score": s["score"], "F1_loc": s["F1_loc"], "F1_dmg": s["F1_dmg"],
           "F1_intact": s["F1_intact"], "F1_damaged": s["F1_damaged"], "F1_destroyed": s["F1_destroyed"], "mIoU_dmg": s["mIoU_dmg"],
           "absent_classes": ",".join(str(c) for c in s["absent_classes"])}
    r = s["research"]
    for k in ("F1_any_damage", "F1_damaged_aux", "FPR_any_damage", "mIoU_official", "IoU_damaged", "IoU_destroyed", "F1_clf_official",
              "px_gt_any_damage", "px_gt_damaged", "px_gt_destroyed"):
        row[k] = r[k]
    for t in RELAXED_TARGETS:
        row[f"F1_r3_{t}"] = group["relaxed_r3"][t]["F1_r"]
    c = group["component"]["all"]
    for k in ("building", "intact", "damaged", "destroyed"):
        row[f"component_F1_{k}"] = c[f"component_F1_{k}"]
    row["component_R_building"] = c["component_R_building"]
    row["component_n_gt"] = c["component_n_gt"]
    row["mean_conf_bldg"] = group["mean_conf_bldg"]
    return row


def summarise_split(df: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """``{global, per_event, per_type, per_class}`` with CIs for global and per event."""
    glob = aggregate_group(df)
    glob["ci"] = cluster_bootstrap_ci(df, n_boot=n_boot, seed=seed)
    per_event = {}
    for event, g in df.groupby("event", sort=True):
        e = aggregate_group(g)
        e["event_type"] = str(g["event_type"].iloc[0])
        e["ci"] = cluster_bootstrap_ci(g, n_boot=n_boot, seed=seed)
        per_event[str(event)] = e
    per_type = {str(t): aggregate_group(g) for t, g in df.groupby("event_type", sort=True)}
    per_class = {}
    for i, name in enumerate(("intact", "damaged", "destroyed")):
        per_class[name] = {"F1_strict": glob["strict"][f"F1_{name}"], "IoU_strict": glob["strict"]["IoU"][i + 1],
                           "F1_r3": glob["relaxed_r3"][name]["F1_r"], "P_r3": glob["relaxed_r3"][name]["P_r"],
                           "R_r3": glob["relaxed_r3"][name]["R_r"], "component_F1": glob["component"]["all"][f"component_F1_{name}"],
                           "gt_pixels": int(np.asarray(glob["strict"]["confusion"])[i + 1].sum())}
    return {"global": glob, "per_event": per_event, "per_type": per_type, "per_class": per_class}


def _component_confusion_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for loc in (None, "border", "interior"):
        conf, false = sum_component_columns(df, loc)
        for i, name in enumerate(("intact", "damaged", "destroyed")):
            rows.append({"location": loc or "all", "gt_class": name, **{f"pred_{p}": int(conf[i, p]) for p in range(4)},
                         "false_components_pred_as_this_class": int(false[i])})
    return pd.DataFrame(rows)


def _plot_confusion(conf: np.ndarray, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = np.asarray(conf, dtype=np.float64)
    norm = c / np.maximum(c.sum(axis=1, keepdims=True), 1.0)
    names = ["background", "intact", "damaged", "destroyed"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n{int(c[i, j]):,}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), names, rotation=30, ha="right")
    ax.set_yticks(range(4), names)
    ax.set_xlabel("prediction")
    ax.set_ylabel("ground truth")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row share")
    fig.tight_layout()
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)


# ------------------------------------------------------------------------------------------ evaluation
def evaluate_split(rm: RunModel, split: str, *, tta: bool, temperature: Temperature, tau: float,
                   manifest: Path | None = None) -> pd.DataFrame:
    """Per-tile statistics of one split (streaming over the loader)."""
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for raw in rm.loader(split, manifest=manifest):
            b = rm.to_unit(raw)
            pre_n, post_n = rm.normalize(b["pre"], b["post"])
            q, s = rm.probs(pre_n, post_n, tta=tta, temperature=temperature)
            pred = predict_from_probs(q, s, tau)
            stats = per_tile_stats(pred, b["mask"], q, s)
            meta = b["meta"]
            for i, st in enumerate(stats):
                rows.append({**{k: str(meta[k][i]) for k in META_COLUMNS}, **st})
    if not rows:
        raise DataIntegrityError(f"split {split}: the loader yielded no tiles", context={"split": split, "run": rm.name})
    df = pd.DataFrame(rows)
    df = df[[*META_COLUMNS, *COUNT_COLUMNS, *relaxed_columns(), *component_columns(), *ERROR_COLUMNS]]
    log.info("%s %s: %d tiles in %.1f s (tta=%s, T=%s)", rm.name, split, len(df), time.monotonic() - t0, tta, temperature)
    return df


def _freshness_key(rm: RunModel, tta: bool, temperature: Temperature, tau: float) -> dict[str, Any]:
    return {"checkpoint": rm.tag, "checkpoint_sha256": rm.checkpoint_sha256(), "step": rm.step, "tta": bool(tta),
            "T_dmg": temperature.T_dmg, "T_loc": temperature.T_loc, "tau": float(tau), "schema": EVAL_SCHEMA}


def _write_split(out_dir: Path, rm: RunModel, split: str, df: pd.DataFrame, key: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = summarise_split(df)
    atomic_write_parquet(df, out_dir / "per_tile.parquet")
    ev_rows = [{"event": e, "event_type": v["event_type"], **_flat(v), **{k: v["ci"][k] for k in
               ("score_ci_low", "score_ci_high", "F1_dmg_ci_low", "F1_dmg_ci_high", "n_clusters")}} for e, v in summ["per_event"].items()]
    atomic_write_csv(pd.DataFrame(ev_rows), out_dir / "metrics_per_event.csv")
    atomic_write_csv(pd.DataFrame([{"event_type": t, **_flat(v)} for t, v in summ["per_type"].items()]), out_dir / "metrics_per_type.csv")
    atomic_write_csv(_component_confusion_table(df), out_dir / "component_confusion.csv")
    _plot_confusion(np.asarray(summ["global"]["strict"]["confusion"]),
                    f"{rm.name} ({rm.tag}.pt, step {rm.step}) {split}: score {summ['global']['strict']['score']:.3f}",
                    out_dir / "confusion.png")
    payload = {"run": rm.name, "split": split, "key": key, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
               "naming": "component_* = connected components of the mask (adjacent buildings merge), not buildings", **summ}
    atomic_write_json(out_dir / "metrics_global.json", payload)
    return payload


def _is_fresh(path: Path, key: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("key") == key
    except json.JSONDecodeError:
        log.warning("%s unreadable: recomputing", path)
        return False


def _label(run_dir: Path, checkpoint: str) -> str:
    return run_dir.name if checkpoint == "best" else f"{run_dir.name}_last"


def _split_dir(out: Path, label: str, split: str) -> Path:
    return out / label / "restricted" / split if split == "ood_ext" else out / label / split


def evaluate_run_dir(run_dir: Path, args: argparse.Namespace, splits: list[str], device: torch.device, temperature: Temperature) -> dict[str, Any]:
    """Evaluate one run on ``splits`` (fresh results reused); returns ``{split: global strict + CI}``."""
    rm = RunModel(run_dir, args.checkpoint, device, tiles_root=args.tiles_root, num_workers=args.num_workers, batch_size=args.batch_size,
                  procs_per_node=args.procs_per_node, allow_restricted_eval=args.allow_restricted_eval)
    key = _freshness_key(rm, args.tta, temperature, args.tau)
    label = _label(run_dir, args.checkpoint)
    res: dict[str, Any] = {}
    for split in splits:
        d = _split_dir(Path(args.out), label, split)
        if not args.force and _is_fresh(d / "metrics_global.json", key):
            payload = json.loads((d / "metrics_global.json").read_text(encoding="utf-8"))
            log.info("%s %s: fresh results reused", label, split)
            reused = True
        else:
            man = Path(args.restricted_manifest) if split == "ood_ext" and args.restricted_manifest is not None else None
            df = evaluate_split(rm, split, tta=args.tta, temperature=temperature, tau=args.tau, manifest=man)
            payload = _write_split(d, rm, split, df, key)
            reused = False
        g = payload["global"]
        res[split] = {"score": g["strict"]["score"], "F1_loc": g["strict"]["F1_loc"], "F1_dmg": g["strict"]["F1_dmg"],
                      "F1_r3_building": g["relaxed_r3"]["building"]["F1_r"], "component_F1_building": g["component"]["all"]["component_F1_building"],
                      "score_ci": [g["ci"]["score_ci_low"], g["ci"]["score_ci_high"]], "n_tiles": g["n_tiles"], "reused": reused}
    return {"label": label, "step": rm.step, "results": res}


def load_per_tile(eval_dir: Path, split: str) -> pd.DataFrame:
    """``per_tile.parquet`` of ``<eval_dir>/<split>`` (or ``restricted/ood_ext``).

    Raises:
        ResumeError: missing — run ``dmgcd.eval`` first.
    """
    path = Path(eval_dir) / ("restricted/ood_ext" if split == "ood_ext" else split) / "per_tile.parquet"
    if not path.is_file():
        raise ResumeError(f"{path} not found: run python -m dmgcd.eval for this split first", context={"path": str(path)})
    return read_parquet(path)


SEED_METRICS = ("score", "F1_loc", "F1_dmg", "F1_r3_building", "component_F1_building")


def summary_seeds(per_run: dict[int, dict[str, Any]], model: str) -> pd.DataFrame:
    """Mean ± SD (ddof=1) over seeds per split and metric (``per_run`` = ``{seed: evaluate_run_dir result}``)."""
    rows = []
    splits = sorted({s for r in per_run.values() for s in r["results"]})
    for split in splits:
        for m in SEED_METRICS:
            vals = {seed: r["results"][split][m] for seed, r in per_run.items() if split in r["results"]}
            d = describe(list(vals.values()))
            rows.append({"model": model, "split": split, "metric": m, "n": d["n"], "mean": d["mean"], "sd": d["sd"],
                         "min": d["min"], "max": d["max"], "seeds": ",".join(str(s) for s in sorted(vals)),
                         "per_seed": ",".join(f"{vals[s]:.4f}" for s in sorted(vals))})
    return pd.DataFrame(rows)


def _finite(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))


def _fmt(x: Any, digits: int = 4) -> str:
    """Number with ``digits`` decimals; ``nan`` for None / NaN (JSON round trips turn NaN into null)."""
    return f"{float(x):.{digits}f}" if _finite(x) else "nan"

def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.eval", description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--splits", default="test_iid,ood_test")
    p.add_argument("--checkpoint", choices=("best", "last"), default="best")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--temperature", type=Path, default=None, help="temperature.json of dmgcd.calibration")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--allow-restricted-eval", action="store_true")
    p.add_argument("--restricted-manifest", type=Path, default=None)
    p.add_argument("--all-seeds", type=Path, default=None, help="runs root: evaluate every <model>_s<seed> in it")
    p.add_argument("--model", default=None, help="model name for --all-seeds (e.g. A_r34)")
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--procs-per-node", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", type=Path, default=Path("eval"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="eval")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    bad = [s for s in splits if s not in SPLITS]
    if not splits or bad:
        raise ValueError(f"--splits must be a non-empty subset of {SPLITS}, got {splits}")
    if "ood_ext" in splits and not args.allow_restricted_eval:
        raise LicenseTrackError("ood_ext (restricted sources) requires --allow-restricted-eval", context={"splits": splits})
    if not 0.0 < float(args.tau) < 1.0:
        raise ValueError(f"--tau must be in (0, 1), got {args.tau}")
    if (args.all_seeds is None) != (args.model is None):
        raise ConfigMismatchError("--all-seeds and --model go together", context={"all_seeds": str(args.all_seeds), "model": args.model})
    temperature = load_temperature(args.temperature)
    device = resolve_device(str(args.device))
    runs: list[Path] = []
    if args.all_seeds is not None:
        root = Path(args.all_seeds)
        runs = sorted(d for d in root.iterdir() if d.is_dir() and parse_run_name(d.name)[0] == args.model
                      and parse_run_name(d.name)[1] is not None) if root.is_dir() else []
        if not runs:
            raise ResumeError(f"no run directories {args.model}_s<seed> in {root}", context={"runs_root": str(root), "model": args.model})
    elif args.run_dir is not None:
        if not Path(args.run_dir).is_dir():
            raise ResumeError(f"run dir not found: {args.run_dir}", context={"run_dir": str(args.run_dir)})
        runs = [Path(args.run_dir)]
    else:
        raise ConfigMismatchError("give --run-dir or --all-seeds with --model", context={})
    results = {d.name: evaluate_run_dir(d, args, splits, device, temperature) for d in runs}
    details: dict[str, Any] = {"splits": splits, "checkpoint": args.checkpoint, "tta": bool(args.tta),
                               "temperature": {"T_dmg": temperature.T_dmg, "T_loc": temperature.T_loc}, "tau": args.tau, "runs": results}
    summary = [f"eval: {len(runs)} run(s), {args.checkpoint}.pt, tta={args.tta}, T=({temperature.T_dmg:.3f}, {temperature.T_loc:.3f})"]
    for name, r in results.items():
        for split, m in r["results"].items():
            summary.append(f"  {r['label']:<16} {split:<9} score {_fmt(m['score'])} [{_fmt(m['score_ci'][0])}, {_fmt(m['score_ci'][1])}] "
                           f"F1_dmg {_fmt(m['F1_dmg'])} F1_r3(bldg) {_fmt(m['F1_r3_building'])} comp_F1(bldg) {_fmt(m['component_F1_building'])}"
                           f"{' (reused)' if m['reused'] else ''}")
    if args.all_seeds is not None:
        per_seed = {parse_run_name(Path(d).name)[1]: results[Path(d).name] for d in runs}
        table = summary_seeds(per_seed, args.model)
        name = "summary_seeds.csv" if args.checkpoint == "best" else "summary_seeds_last.csv"
        (out / args.model).mkdir(parents=True, exist_ok=True)
        atomic_write_csv(table, out / args.model / name)
        details["summary_seeds"] = str(out / args.model / name)
        for r in table[table["metric"] == "score"].itertuples():
            sd = f" ± {_fmt(r.sd)}" if _finite(r.sd) else " (n=1, bez SD)"
            summary.append(f"  {args.model} {r.split:<9} score {_fmt(r.mean)}{sd} (n={r.n})")
    return CliResult(status="OK", details=details, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())

