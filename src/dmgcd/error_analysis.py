"""Stage 5 error gallery: the worst tiles of four error rankings, re-inferred and drawn with metadata and tags.

``python -m dmgcd.error_analysis --run-dir <dir> --split ood_test --eval-dir eval/<run> --top-k 30
[--temperature <json>] --out gallery``

* Rankings from ``<eval-dir>/<split>/per_tile.parquet`` (written by :mod:`dmgcd.eval`); tiles with fewer than
  200 GT building pixels are skipped, except in the false-positive ranking:

  1. ``dmg_fn``: damage missed (GT ∈ {2, 3} -> prediction ∈ {0, 1}), pixels;
  2. ``dmg_fp``: damage invented (prediction ∈ {2, 3} where GT ∈ {0, 1}), pixels;
  3. ``loc_fn``: buildings missed (GT ≥ 1 -> prediction 0), pixels;
  4. ``confident_wrong``: mean top-1 confidence on GT building pixels > 0.8 and > 50 % of them wrong.

* Each selected tile is inferred again (same TTA and τ as the evaluation, temperature from ``--temperature``)
  and drawn as a 2 x 3 figure: pre | post SAR | GT || prediction | damage errors (TP green, FP red, FN blue for
  classes {2, 3}) | entropy; the title gives event, type, tile id, split, bounds in the tile CRS (EPSG), damage
  TP / FP / FN pixels and the mean confidence. PNG 150 dpi.
* Tags: ``border_effect`` (> 50 % of the wrong pixels within 16 px of the tile edge), ``small_components``
  (median GT component area < 60 px), ``overconfident`` (mean confidence > 0.8 and > 50 % of building pixels
  wrong), ``damaged_destroyed_confusion`` (> 50 % of the damage-class errors are damaged <-> destroyed),
  ``low_contrast_pre`` (manifest flag).
* Outputs in ``--out``: ``index.html`` (static, no external resources), ``metadata.csv``, ``tag_summary.csv``
  (per event), the PNGs.

Exit codes: 0 OK, 2 environment, 3 data, 4 license, 6 checkpoint / missing evaluation, 1 other.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dmgcd.data.tables import atomic_write_csv, read_parquet
from dmgcd.errors import CliResult, ResumeError, cli_entry
from dmgcd.eval import BORDER_PX, load_per_tile
from dmgcd.inference import RunModel, load_temperature, pixel_confidence, predict_from_probs, resolve_device, tile_bounds_from_row
from dmgcd.io_utils import atomic_write_text
from dmgcd.logging_utils import setup_logging

__all__ = ["RANKINGS", "TAGS", "MIN_BLDG_PX", "rank_tiles", "tile_tags", "main"]

log = logging.getLogger(__name__)

RANKINGS = ("dmg_fn", "dmg_fp", "loc_fn", "confident_wrong")
TAGS = ("border_effect", "small_components", "overconfident", "damaged_destroyed_confusion", "low_contrast_pre")
MIN_BLDG_PX = 200
CONF_HIGH = 0.8
SMALL_AREA_PX = 60
CLASS_COLORS = np.array([[0, 0, 0], [60, 180, 75], [255, 200, 0], [230, 25, 75]], dtype=np.uint8)  # bg, intact, damaged, destroyed
IGNORE_COLOR = np.array([110, 110, 110], dtype=np.uint8)


def _err_frac(df: pd.DataFrame) -> pd.Series:
    return df["err_bldg"] / df["n_gt_bldg"].where(df["n_gt_bldg"] > 0)


def rank_tiles(df: pd.DataFrame, top_k: int, min_bldg_px: int = MIN_BLDG_PX) -> dict[str, pd.DataFrame]:
    """Top-``k`` rows of each ranking (ties broken by ``tile_id``; zero-error tiles never listed)."""
    big = df[df["n_gt_bldg"] >= min_bldg_px]
    out = {}
    for name, frame, key in (("dmg_fn", big, "dmg_fn"), ("dmg_fp", df, "dmg_fp"), ("loc_fn", big, "loc_fn")):
        sel = frame[frame[key] > 0].sort_values([key, "tile_id"], ascending=[False, True])
        out[name] = sel.head(top_k)
    cw = big[(big["mean_conf"] > CONF_HIGH) & (_err_frac(big) > 0.5)]
    out["confident_wrong"] = cw.assign(_ef=_err_frac(cw)).sort_values(["_ef", "tile_id"], ascending=[False, True]).drop(columns="_ef").head(top_k)
    return out


def tile_tags(row: Any, low_contrast: bool) -> list[str]:
    """Tags of one per-tile row (see the module docstring)."""
    tags = []
    if row["err_total"] > 0 and row["err_border"] / row["err_total"] > 0.5:
        tags.append("border_effect")
    area = row["comp_median_area"]
    if area is not None and not (isinstance(area, float) and math.isnan(area)) and area < SMALL_AREA_PX:
        tags.append("small_components")
    ef = row["err_bldg"] / row["n_gt_bldg"] if row["n_gt_bldg"] > 0 else 0.0
    mc = row["mean_conf"]
    if mc is not None and not (isinstance(mc, float) and math.isnan(mc)) and mc > CONF_HIGH and ef > 0.5:
        tags.append("overconfident")
    dmg_err = row["dmg_fn"] + row["dmg_fp"] + row["dd_conf"]
    if row["dd_conf"] > 0 and row["dd_conf"] / dmg_err > 0.5:
        tags.append("damaged_destroyed_confusion")
    if low_contrast:
        tags.append("low_contrast_pre")
    return tags


def _colorize(mask: np.ndarray) -> np.ndarray:
    img = CLASS_COLORS[np.clip(mask, 0, 3)]
    img[mask == 255] = IGNORE_COLOR
    return img


def _error_map(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    g = np.isin(gt, (2, 3))
    p = np.isin(pred, (2, 3))
    valid = gt != 255
    tp, fp, fn = g & p & valid, p & ~g & valid, g & ~p & valid
    img = np.full(gt.shape + (3,), 255, dtype=np.uint8)
    img[gt == 255] = IGNORE_COLOR
    img[tp] = (0, 170, 0)
    img[fp] = (220, 0, 0)
    img[fn] = (0, 80, 255)
    return img, int(tp.sum()), int(fp.sum()), int(fn.sum())


def _figure(path: Path, pre: np.ndarray, post: np.ndarray, gt: np.ndarray, pred: np.ndarray, ent: np.ndarray, title: str) -> tuple[int, int, int]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    err, tp, fp, fn = _error_map(gt, pred)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    panels = [(pre, "pre (optical)"), (post, "post (SAR)"), (_colorize(gt), "ground truth"),
              (_colorize(pred), "prediction"), (err, f"damage errors: TP {tp} / FP {fp} / FN {fn}"), (ent, "entropy (nats)")]
    for ax, (img, name) in zip(axes.ravel(), panels):
        if img.ndim == 2 and name.startswith("post"):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        elif img.ndim == 2:
            im = ax.imshow(img, cmap="magma", vmin=0.0, vmax=math.log(4.0))
            fig.colorbar(im, ax=ax, fraction=0.046)
        else:
            ax.imshow(img)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.text(0.01, 0.01, "classes: black background, green intact, yellow damaged, red destroyed, grey ignore", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    tmp.replace(path)
    return tp, fp, fn


def _eval_key(eval_dir: Path, split: str) -> dict[str, Any]:
    p = Path(eval_dir) / ("restricted/ood_ext" if split == "ood_ext" else split) / "metrics_global.json"
    if not p.is_file():
        raise ResumeError(f"{p} not found: run python -m dmgcd.eval for this split first", context={"path": str(p)})
    return json.loads(p.read_text(encoding="utf-8")).get("key", {})


def _index_html(rows: pd.DataFrame, run: str, split: str) -> str:
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>dmgcd error gallery</title>",
             "<style>body{font-family:sans-serif;margin:16px}figure{display:inline-block;margin:6px;width:420px;vertical-align:top}"
             "img{width:420px}figcaption{font-size:11px}table{border-collapse:collapse;font-size:11px}td,th{border:1px solid #ccc;padding:2px 4px}"
             "</style></head><body>",
             f"<h1>Error gallery: {html.escape(run)} — {html.escape(split)}</h1>",
             "<p>component = connected region of the mask (adjacent buildings merge). Damage errors: TP green, FP red, FN blue.</p>"]
    for name in RANKINGS:
        sel = rows[rows["ranking"] == name]
        parts.append(f"<h2>{html.escape(name)} ({len(sel)})</h2>")
        for r in sel.itertuples():
            cap = (f"#{r.rank} {html.escape(r.tile_id)} · {html.escape(r.event)} ({html.escape(r.event_type)}) · "
                   f"value {r.value} · tags: {html.escape(r.tags or '-')}")
            parts.append(f"<figure><a href='{html.escape(r.png)}'><img src='{html.escape(r.png)}' alt='{html.escape(r.tile_id)}'></a>"
                         f"<figcaption>{cap}</figcaption></figure>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.error_analysis", description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", default="ood_test")
    p.add_argument("--eval-dir", type=Path, required=True, help="<eval out>/<run> written by dmgcd.eval")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--min-bldg-px", type=int, default=MIN_BLDG_PX, help="tiles with fewer GT building pixels are not ranked (except FP)")
    p.add_argument("--temperature", type=Path, default=None)
    p.add_argument("--checkpoint", choices=("best", "last"), default="best")
    p.add_argument("--allow-restricted-eval", action="store_true")
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("gallery"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="error_analysis")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    if args.top_k < 1:
        raise ValueError(f"--top-k must be >= 1, got {args.top_k}")
    df = load_per_tile(Path(args.eval_dir), args.split)
    key = _eval_key(Path(args.eval_dir), args.split)
    tta, tau = bool(key.get("tta", False)), float(key.get("tau", 0.5))
    temperature = load_temperature(args.temperature)
    device = resolve_device(str(args.device))
    rm = RunModel(Path(args.run_dir), args.checkpoint, device, tiles_root=args.tiles_root, num_workers=args.num_workers,
                  batch_size=args.batch_size, allow_restricted_eval=args.allow_restricted_eval)
    if key.get("checkpoint_sha256") not in (None, rm.checkpoint_sha256()):
        raise ResumeError(f"{args.eval_dir} was evaluated with another {rm.tag}.pt than {rm.ckpt_path}",
                          context={"eval_dir": str(args.eval_dir), "checkpoint": str(rm.ckpt_path)})
    ranks = rank_tiles(df, int(args.top_k), int(args.min_bldg_px))
    wanted = sorted({t for r in ranks.values() for t in r["tile_id"]})
    man = read_parquet(rm.manifest)
    man = man[man["tile_id"].isin(wanted)].set_index("tile_id")
    by_tile = df.set_index("tile_id")
    out.mkdir(parents=True, exist_ok=True)
    pixels: dict[str, tuple[np.ndarray, ...]] = {}
    if wanted:
        with torch.inference_mode():
            for raw in rm.loader(args.split, tile_ids=wanted):
                b = rm.to_unit(raw)
                pre_n, post_n = rm.normalize(b["pre"], b["post"])
                q, s = rm.probs(pre_n, post_n, tta=tta, temperature=temperature)
                pred = predict_from_probs(q, s, tau)
                conf, ent = pixel_confidence(q, s)
                for i, tid in enumerate(raw["meta"]["tile_id"]):
                    pixels[str(tid)] = (raw["pre"][i].permute(1, 2, 0).numpy(), raw["post"][i, 0].numpy(), raw["mask"][i].numpy(),
                                        pred[i].cpu().numpy(), ent[i].cpu().numpy(), conf[i].cpu().numpy())
    rows = []
    size = int(rm.aug_cfg.loader.tile_size or 512)
    for name in RANKINGS:
        for rank, r in enumerate(ranks[name].itertuples(index=False), start=1):
            tid = r.tile_id
            mrow = man.loc[tid]
            low = bool(mrow.get("flag_low_contrast", False))
            prow = by_tile.loc[tid]
            tags = tile_tags(prow, low)
            pre, post, gt, pred, ent, conf = pixels[tid]
            bounds = tile_bounds_from_row(mrow, gt.shape[0] or size)
            epsg = int(mrow["crs_epsg"]) if "crs_epsg" in mrow and pd.notna(mrow["crs_epsg"]) else None
            png = f"{name}_{rank:02d}_{tid}.png"
            title = (f"{name} #{rank} | {prow['event']} ({prow['event_type']}) | {tid} | {args.split} | "
                     f"bounds EPSG:{epsg} [{bounds[0]:.1f}, {bounds[1]:.1f}, {bounds[2]:.1f}, {bounds[3]:.1f}] | "
                     f"mean_conf {prow['mean_conf']:.3f} | tags: {', '.join(tags) or '-'}")
            tp, fp, fn = _figure(out / png, pre, post, gt, pred, ent, title)
            value = int(getattr(r, name)) if name != "confident_wrong" else round(float(r.err_bldg) / max(1, int(r.n_gt_bldg)), 4)
            rows.append({"ranking": name, "rank": rank, "tile_id": tid, "raw_id": prow["raw_id"], "event": prow["event"],
                         "event_type": prow["event_type"], "split": args.split, "value": value, "n_gt_bldg": int(prow["n_gt_bldg"]),
                         "dmg_tp": tp, "dmg_fp_px": fp, "dmg_fn_px": fn, "mean_conf": float(prow["mean_conf"]),
                         "mean_conf_rerun": float(conf[gt >= 1].mean()) if (gt >= 1).any() else math.nan,
                         "crs_epsg": epsg, "minx": bounds[0], "miny": bounds[1], "maxx": bounds[2], "maxy": bounds[3],
                         "tags": ";".join(tags), "png": png})
    meta = pd.DataFrame(rows, columns=["ranking", "rank", "tile_id", "raw_id", "event", "event_type", "split", "value", "n_gt_bldg",
                                       "dmg_tp", "dmg_fp_px", "dmg_fn_px", "mean_conf", "mean_conf_rerun", "crs_epsg",
                                       "minx", "miny", "maxx", "maxy", "tags", "png"])
    atomic_write_csv(meta, out / "metadata.csv")
    uniq = meta.drop_duplicates("tile_id")
    summ = []
    for event, g in uniq.groupby("event", sort=True):
        row = {"event": event, "n_tiles": int(len(g))}
        for t in TAGS:
            row[t] = int(g["tags"].str.split(";").apply(lambda xs, t=t: t in xs).sum())
        summ.append(row)
    atomic_write_csv(pd.DataFrame(summ, columns=["event", "n_tiles", *TAGS]), out / "tag_summary.csv")
    atomic_write_text(out / "index.html", _index_html(meta, rm.name, args.split))
    summary = [f"error_analysis {rm.name} {args.split}: {len(uniq)} tile(s), {len(meta)} panel(s) -> {out / 'index.html'}"]
    summary += [f"  {n}: {len(ranks[n])}" for n in RANKINGS]
    return CliResult(status="OK", details={"rankings": {n: ranks[n]["tile_id"].tolist() for n in RANKINGS}, "n_tiles": int(len(uniq)),
                                           "tta": tta, "tau": tau, "border_px": BORDER_PX}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
