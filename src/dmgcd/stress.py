"""Stage 5 robustness curves: test-time perturbations of the inputs (misregistration, speckle, haze, gamma).

``python -m dmgcd.stress --runs <dir1,...> --splits test_iid,ood_test --max-tiles 1500 [--checkpoint best]
--out stress``

* Tiles: deterministic subsample per split (seed 0, stratified by event: proportional allocation, largest
  remainder), the same for every run.
* Perturbations (applied to the [0, 1] images before normalisation; the mask is never changed):
  post shift ``dx = dy ∈ {0, 1, 2, 4, 6, 8}`` px (bilinear, zero fill — pre/post misregistration),
  speckle looks ``L ∈ {∞, 4, 2, 1}`` on the SAR amplitude, haze on pre ``α ∈ {0, 0.2, 0.4, 0.6}``, gamma on pre
  ``∈ {0.6, 1.0, 1.6}``. The clean input (shift 0 = L ∞ = α 0 = γ 1) is computed once. Random perturbations
  use a generator seeded per (split, batch, perturbation), so all runs see identical noise.
* ``--families`` selects perturbation families (default: the four above); ``post_ablation`` is the SAR input
  ablation (levels: 0 unchanged, 1 SAR replaced by its mean, 2 SAR of another tile, 3 SAR at 1/32 resolution) — if the
  damage classes survive levels 1–2, the model does not use the SAR image for them.
* Per run x split x perturbation: ``score``, ``F1_loc``, ``F1_dmg``, ``F1_r(3)`` of buildings -> ``stress.csv``;
  ``stress_<split>.png``: one panel per perturbation family, mean ± SD band over the seeds of each model.
* ``report.json`` (details): per model and split the score at 0 px and 4 px shift and the drop (mean over
  seeds), and the comparison A (with misregistration augmentation) vs A_noshift — stated as measured, also
  when the augmentation does not help.

Exit codes: 0 OK, 2 environment, 3 data, 4 license, 6 checkpoint / runs on different manifests, 1 other.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dmgcd.aggregate import describe
import torch.nn.functional as F

from dmgcd.data.augmentations import apply_gamma, apply_haze, apply_post_shift, apply_speckle
from dmgcd.data.tables import atomic_write_csv, read_parquet
from dmgcd.errors import CliResult, ConfigMismatchError, ResumeError, cli_entry
from dmgcd.evaluate_run import tile_confusions
from dmgcd.inference import RunModel, parse_run_name, predict_from_probs, resolve_device
from dmgcd.logging_utils import setup_logging
from dmgcd.metrics import metrics_from_confusion
from dmgcd.tolerant import relaxed_class_counts, relaxed_scores

__all__ = ["PERTURBATIONS", "CLEAN", "POST_ABLATION_NAMES", "DEFAULT_FAMILIES", "stratified_subsample", "perturb", "run_stress",
           "ablation_report", "shift_report", "main"]

log = logging.getLogger(__name__)

PERTURBATIONS: dict[str, list[float]] = {
    "shift_px": [0.0, 1.0, 2.0, 4.0, 6.0, 8.0],
    "speckle_looks": [math.inf, 4.0, 2.0, 1.0],
    "haze_alpha": [0.0, 0.2, 0.4, 0.6],
    "gamma": [0.6, 1.0, 1.6],
    "post_ablation": [0.0, 1.0, 2.0, 3.0],
}
CLEAN = {"shift_px": 0.0, "speckle_looks": math.inf, "haze_alpha": 0.0, "gamma": 1.0, "post_ablation": 0.0}
# post_ablation levels (SAR input ablation): 0 = unchanged, 1 = the SAR tile replaced by its own mean (no spatial
# information), 2 = the SAR tile of another tile of the batch (batch rolled by one; rot180 of itself for a batch of 1),
# 3 = SAR averaged to 1/32 of the resolution and upsampled back (only coarse SAR context left)
POST_ABLATION_NAMES = {0.0: "unchanged", 1.0: "constant_mean", 2.0: "other_tile", 3.0: "coarse_1_32"}
DEFAULT_FAMILIES = ("shift_px", "speckle_looks", "haze_alpha", "gamma")
SHIFT_REPORT_PX = 4.0


def stratified_subsample(frame: pd.DataFrame, max_tiles: int, seed: int = 0) -> list[str]:
    """Tile ids: all when ``len <= max_tiles``, else per event ``round(max_tiles · share)`` (largest remainder), seeded."""
    frame = frame.sort_values("tile_id")
    if len(frame) <= max_tiles:
        return frame["tile_id"].astype(str).tolist()
    counts = frame.groupby("event", sort=True).size()
    exact = counts / counts.sum() * max_tiles
    alloc = np.floor(exact).astype(int)
    rest = int(max_tiles - alloc.sum())
    order = (exact - alloc).sort_values(ascending=False, kind="mergesort").index[:rest]
    alloc[order] += 1
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for event, g in frame.groupby("event", sort=True):
        k = int(min(alloc[event], len(g)))
        pick = np.sort(rng.choice(len(g), size=k, replace=False))
        out += g["tile_id"].astype(str).iloc[pick].tolist()
    return sorted(out)


def _generator(device: torch.device, *parts: Any) -> torch.Generator:
    h = int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)
    g = torch.Generator(device=device)
    g.manual_seed(h)
    return g


def perturb(pre: torch.Tensor, post: torch.Tensor, family: str, level: float, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturbed copies of ``pre`` ``(B, 3, H, W)`` / ``post`` ``(B, 1, H, W)`` in [0, 1]."""
    if family == "shift_px":
        return pre, (apply_post_shift(post, level, level) if level else post)
    if family == "speckle_looks":
        return pre, (post if math.isinf(level) else apply_speckle(post, level, gen))
    if family == "haze_alpha":
        return (apply_haze(pre, level, gen) if level else pre), post
    if family == "gamma":
        return (pre if level == 1.0 else apply_gamma(pre, level)), post
    if family == "post_ablation":
        if level == 0.0:
            return pre, post
        if level == 1.0:
            return pre, post.mean(dim=(1, 2, 3), keepdim=True).expand_as(post).contiguous()
        if level == 2.0:
            return pre, (torch.roll(post, 1, dims=0) if post.shape[0] > 1 else torch.flip(post, (-2, -1)))
        if level == 3.0:
            h, w = post.shape[-2:]
            coarse = F.interpolate(post, size=(max(1, h // 32), max(1, w // 32)), mode="area")
            return pre, F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        raise ValueError(f"post_ablation level must be one of {sorted(POST_ABLATION_NAMES)}, got {level}")
    raise ValueError(f"unknown perturbation family {family!r}; known: {sorted(PERTURBATIONS)}")


def _conditions(families: tuple[str, ...] = DEFAULT_FAMILIES) -> list[tuple[str, float]]:
    """``("clean", 0)`` plus every non-clean (family, level) of ``families``."""
    conds = [("clean", 0.0)]
    for fam in families:
        levels = PERTURBATIONS[fam]
        conds += [(fam, lv) for lv in levels if lv != CLEAN[fam]]
    return conds


def run_stress(rm: RunModel, split: str, tile_ids: list[str], families: tuple[str, ...] = DEFAULT_FAMILIES) -> dict[tuple[str, float], dict[str, float]]:
    """Metrics of every condition of ``families`` on ``tile_ids`` of ``split``."""
    conds = _conditions(families)
    conf = {c: torch.zeros(4, 4, dtype=torch.int64) for c in conds}
    rel = {c: torch.zeros(4, dtype=torch.int64) for c in conds}
    with torch.inference_mode():
        for bi, raw in enumerate(rm.loader(split, tile_ids=tile_ids)):
            b = rm.to_unit(raw)
            for fam, lv in conds:
                if fam == "clean":
                    pre, post = b["pre"], b["post"]
                else:
                    pre, post = perturb(b["pre"], b["post"], fam, lv, _generator(rm.device, split, bi, fam, lv))
                pre_n, post_n = rm.normalize(pre, post)
                q, s = rm.probs(pre_n, post_n)
                pred = predict_from_probs(q, s)
                conf[(fam, lv)] += tile_confusions(pred, b["mask"]).sum(0).cpu()
                rel[(fam, lv)] += relaxed_class_counts(pred, b["mask"], 3)[:, 3].sum(0).cpu()
    out = {}
    for c in conds:
        m = metrics_from_confusion(conf[c])
        r = relaxed_scores(*(float(x) for x in rel[c]))
        out[c] = {"score": m["score"], "F1_loc": m["F1_loc"], "F1_dmg": m["F1_dmg"], "F1_r3_building": r["F1_r"]}
    return out


def _expand(res: dict[tuple[str, float], dict[str, float]], families: tuple[str, ...] = DEFAULT_FAMILIES) -> list[tuple[str, float, dict[str, float]]]:
    """Per family and level, the clean result standing in for the family's clean level."""
    rows = []
    for fam in families:
        levels = PERTURBATIONS[fam]
        for lv in levels:
            rows.append((fam, lv, res[("clean", 0.0)] if lv == CLEAN[fam] else res[(fam, lv)]))
    return rows


def _plot(df: pd.DataFrame, split: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f in PERTURBATIONS if f in set(df["family"])]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, fam in zip(axes, fams):
        levels = PERTURBATIONS[fam]
        xs = np.arange(len(levels))
        for model, g in df[(df["split"] == split) & (df["family"] == fam)].groupby("model", sort=True):
            stats = [describe(g[g["level"] == lv]["score"].tolist()) for lv in levels]
            mean = np.array([s["mean"] if s["mean"] is not None else np.nan for s in stats])
            sd = np.array([s["sd"] if s["sd"] is not None else 0.0 for s in stats])
            n = max(s["n"] for s in stats)
            ax.plot(xs, mean, "o-", ms=3, label=f"{model} (n={n})")
            ax.fill_between(xs, mean - sd, mean + sd, alpha=0.2)
        ax.set_xticks(xs, ["∞" if math.isinf(v) else f"{v:g}" for v in levels])
        ax.set_xlabel(fam)
        ax.set_title(f"{split}: {fam}", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("score (mean ± SD over seeds)")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)


def ablation_report(df: pd.DataFrame) -> dict[str, Any]:
    """Mean over seeds of score / F1_loc / F1_dmg per SAR ablation level, per model and split (empty without the family)."""
    out: dict[str, Any] = {}
    ab = df[df["family"] == "post_ablation"]
    for (model, split), g in ab.groupby(["model", "split"], sort=True):
        out.setdefault(model, {})[split] = {
            POST_ABLATION_NAMES[float(lv)]: {k: float(x[k].mean()) for k in ("score", "F1_loc", "F1_dmg")} | {"n_seeds": int(x["seed"].nunique())}
            for lv, x in g.groupby("level", sort=True)}
    return out


def shift_report(df: pd.DataFrame) -> dict[str, Any]:
    """Score at 0 px and 4 px post shift per model and split (mean over seeds), drop, and A vs A_noshift."""
    rep: dict[str, Any] = {"per_model": {}, "comparison": []}
    sh = df[df["family"] == "shift_px"]
    for (model, split), g in sh.groupby(["model", "split"], sort=True):
        s0 = describe(g[g["level"] == 0.0]["score"].tolist())
        s4 = describe(g[g["level"] == SHIFT_REPORT_PX]["score"].tolist())
        drops = [a - b for a, b in zip(g[g["level"] == 0.0].sort_values("seed")["score"], g[g["level"] == SHIFT_REPORT_PX].sort_values("seed")["score"])]
        d = describe(drops)
        rep["per_model"].setdefault(model, {})[split] = {"score_0px": s0["mean"], "score_4px": s4["mean"], "drop_mean": d["mean"],
                                                          "drop_sd": d["sd"], "n_seeds": d["n"]}
    models = set(rep["per_model"])
    aug = next((m for m in sorted(models) if m.startswith("A") and "noshift" not in m), None)
    noshift = next((m for m in sorted(models) if "noshift" in m), None)
    if aug and noshift:
        for split in sorted(set(rep["per_model"][aug]) & set(rep["per_model"][noshift])):
            pa, pn = rep["per_model"][aug][split], rep["per_model"][noshift][split]
            da, dn = pa["drop_mean"], pn["drop_mean"]
            sds = [x for x in (pa["drop_sd"], pn["drop_sd"]) if x is not None]
            noise = max(sds) if sds else None
            if min(pa["n_seeds"], pn["n_seeds"]) < 2 or noise is None:
                outcome, why = "nierozstrzygnięte", "n < 2 seedów w jednej z grup: brak oszacowania szumu"
            elif abs(da - dn) <= noise:
                outcome, why = "nierozstrzygnięte", f"|różnica| {abs(da - dn):.4f} <= max SD spadku {noise:.4f}"
            else:
                outcome = "augmentacja przesunięć zmniejsza spadek" if da < dn else "augmentacja przesunięć NIE zmniejsza spadku"
                why = f"|różnica| {abs(da - dn):.4f} > max SD spadku {noise:.4f}"
            rep["comparison"].append({
                "split": split, "with_aug": aug, "without_aug": noshift, "drop_with_aug": da, "drop_without_aug": dn,
                "noise_sd": noise, "outcome": outcome,
                "verdict": (f"{split}: spadek score przy 4 px: {aug} {da:.4f} vs {noshift} {dn:.4f} -> {outcome} ({why}; "
                            f"n seedów {pa['n_seeds']} vs {pn['n_seeds']})"),
            })
    return rep


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.stress", description=__doc__.splitlines()[0])
    p.add_argument("--runs", required=True, help="comma-separated run directories")
    p.add_argument("--splits", default="test_iid,ood_test")
    p.add_argument("--max-tiles", type=int, default=1500)
    p.add_argument("--families", default=",".join(DEFAULT_FAMILIES), help=f"comma subset of {list(PERTURBATIONS)}")
    p.add_argument("--checkpoint", choices=("best", "last"), default="best")
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--procs-per-node", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("stress"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="stress")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    runs = [Path(r.strip()) for r in str(args.runs).split(",") if r.strip()]
    missing = [str(r) for r in runs if not r.is_dir()]
    if not runs or missing:
        raise ResumeError(f"run directories not found: {missing or '(none given)'}", context={"missing": missing})
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    if any(s not in ("val_iid", "test_iid", "ood_test") for s in splits) or not splits:
        raise ValueError(f"--splits must be a subset of val_iid,test_iid,ood_test, got {splits}")
    if args.max_tiles < 1:
        raise ValueError(f"--max-tiles must be >= 1, got {args.max_tiles}")
    families = tuple(f.strip() for f in str(args.families).split(",") if f.strip())
    if not families or any(f not in PERTURBATIONS for f in families):
        raise ValueError(f"--families must be a non-empty subset of {list(PERTURBATIONS)}, got {families}")
    device = resolve_device(str(args.device))
    rows: list[dict[str, Any]] = []
    tiles: dict[str, list[str]] = {}
    manifest_path: Path | None = None
    for run in runs:
        rm = RunModel(run, args.checkpoint, device, tiles_root=args.tiles_root, num_workers=args.num_workers,
                      batch_size=args.batch_size, procs_per_node=args.procs_per_node)
        if manifest_path is None:
            manifest_path = rm.manifest
            man = read_parquet(manifest_path)
            tiles = {s: stratified_subsample(man[man["split"] == s], int(args.max_tiles)) for s in splits}
        elif rm.manifest.resolve() != manifest_path.resolve():
            raise ConfigMismatchError(f"{run} uses manifest {rm.manifest}, the first run {manifest_path}: curves would not be comparable",
                                      context={"run": str(run), "manifest": str(rm.manifest)})
        model, seed = parse_run_name(rm.name)
        for split in splits:
            res = run_stress(rm, split, tiles[split], families)
            for fam, lv, m in _expand(res, families):
                rows.append({"run": rm.name, "model": model, "seed": seed, "checkpoint": args.checkpoint, "split": split,
                             "family": fam, "level": lv, "n_tiles": len(tiles[split]), **m})
            log.info("%s %s: clean score %.4f (%s)", rm.name, split, res[("clean", 0.0)]["score"],
                     ", ".join(f"{f} {lv:g}: {m['score']:.4f}" for (f, lv), m in res.items() if f != "clean"))
        del rm
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(df, out / "stress.csv")
    for split in splits:
        _plot(df, split, out / f"stress_{split}.png")
    rep = shift_report(df)
    abl = ablation_report(df)
    summary = [f"stress: {len(runs)} run(s), splits {splits}, families {list(families)}, tiles {({s: len(t) for s, t in tiles.items()})}"]
    for model, per in rep["per_model"].items():
        for split, v in per.items():
            summary.append(f"  {model:<12} {split:<9} score 0 px {v['score_0px']:.4f} -> 4 px {v['score_4px']:.4f} (drop {v['drop_mean']:.4f}, n={v['n_seeds']})")
    summary += [f"  {c['verdict']}" for c in rep["comparison"]]
    for model, per in abl.items():
        for split, v in per.items():
            summary.append(f"  SAR ablation {model:<10} {split:<9} " + ", ".join(
                f"{k}: score {x['score']:.4f} F1_dmg {x['F1_dmg']:.4f}" for k, x in v.items()))
    return CliResult(status="OK", details={"tiles": {s: len(t) for s, t in tiles.items()}, "shift": rep, "sar_ablation": abl,
                                           "families": list(families),
                                           "perturbations": {k: [("inf" if math.isinf(v) else v) for v in vs] for k, vs in PERTURBATIONS.items()}},
                     summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
