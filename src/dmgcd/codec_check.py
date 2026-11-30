"""Stage 5 codec check: with the JPEG fallback of tiling, the metric difference is measured, not assumed.

``python -m dmgcd.codec_check --run-dir <dir> --config configs/data_bright.yaml --n-pairs 200 [--meta-dir <dir>]
--out codec_check``

* ``codec`` column of ``manifest_tiles.parquet``: all ``png`` -> ``report.json`` status ``NOT_APPLICABLE``,
  exit 0; mixed codecs -> DataIntegrityError (3).
* ``jpeg95``: a deterministic sample of ``n_pairs`` raw images of ``val_iid`` (seed 0, stratified by event) is
  read again from the BRIGHT archives (:class:`BrightSource`, stream or local) and processed with **the
  functions of tiling** (``decode_geotiff``, ``normalize_optical`` / ``normalize_sar``, ``tile_pair`` padding
  and 512 grid); the optical tile is encoded losslessly (PNG) in memory only. The JPEG variant is the tile
  stored in the shards under the same ``tile_id``.
* ``best.pt`` (FP16 on CUDA, no TTA) on both variants with the same prediction rule; per tile confusion
  counts; the mean absolute difference of the probabilities ``|q_png − q_jpeg|`` (localisation) and of the
  damage softmax on GT building pixels.
* ``report.json``: score / F1_loc / F1_dmg of both, Δ = JPEG − PNG, 95 % CI of Δscore (paired cluster bootstrap
  over ``raw_id``, 1000 resamples). ``|Δscore| <= 0.005`` -> PASS; otherwise QualityGateError (8) with the
  advice "przetnij kafelki ponownie w PNG z mniejszym zestawem zdarzeń albo w trybie source_mode=local".

Exit codes: 0 PASS / NOT_APPLICABLE, 3 data, 4 license, 6 checkpoint, 8 codec gate failed, 9 remote I/O, 1 other.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
import torch

from dmgcd.aggregate import cluster_bootstrap_diff
from dmgcd.data.bright_source import BrightDataConfig, BrightSource, decode_geotiff, load_bright_config
from dmgcd.data.codecs import decode_optical, encode_optical
from dmgcd.data.preprocess import normalize_optical, normalize_sar
from dmgcd.data.tables import read_parquet
from dmgcd.data.tiling import select_jobs, tile_pair
from dmgcd.errors import CliResult, DataIntegrityError, QualityGateError, ResumeError, cli_entry
from dmgcd.evaluate_run import COUNT_COLUMNS, named_metrics, tile_confusions
from dmgcd.inference import RunModel, predict_from_probs, resolve_device
from dmgcd.logging_utils import setup_logging
from dmgcd.stress import stratified_subsample

__all__ = ["DELTA_MAX", "manifest_codec", "sample_raw_ids", "reference_tiles", "compare_codecs", "main"]

log = logging.getLogger(__name__)

DELTA_MAX = 0.005
ADVICE = "przetnij kafelki ponownie w PNG z mniejszym zestawem zdarzeń albo w trybie source_mode=local"

TileArrays = tuple[np.ndarray, np.ndarray, np.ndarray]  # pre uint8 (3,H,W), post uint8 (1,H,W), mask uint8/int (H,W)
PredictFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def manifest_codec(manifest: pd.DataFrame) -> str:
    """The single optical codec of the tiles.

    Raises:
        DataIntegrityError: no ``codec`` column or more than one codec.
    """
    if "codec" not in manifest.columns:
        raise DataIntegrityError("manifest_tiles.parquet has no 'codec' column", context={"columns": list(manifest.columns)[:20]})
    codecs = sorted(manifest["codec"].astype(str).unique())
    if len(codecs) != 1:
        raise DataIntegrityError(f"mixed optical codecs in the tile manifest: {codecs}", context={"codecs": codecs})
    return codecs[0]


def sample_raw_ids(manifest: pd.DataFrame, n_pairs: int, split: str = "val_iid", seed: int = 0) -> list[str]:
    """Deterministic, event-stratified sample of raw image ids of ``split``."""
    raws = manifest[manifest["split"] == split][["raw_id", "event"]].drop_duplicates("raw_id")
    return stratified_subsample(raws.rename(columns={"raw_id": "tile_id"}), n_pairs, seed)


def reference_tiles(cfg: BrightDataConfig, src: BrightSource, job: Any) -> dict[str, TileArrays]:
    """Tiles of one raw triplet rebuilt with the tiling functions; optics round-trip through lossless PNG in memory.

    Returns:
        ``{tile_id: (pre, post, mask)}`` with tile ids as written by tiling (``<raw_id>_r<row>_c<col>``).
    """
    pre = decode_geotiff(src.read_member("pre", job.member_pre), job.member_pre)
    post = decode_geotiff(src.read_member("post", job.member_post), job.member_post)
    tgt = decode_geotiff(src.read_member("target", job.member_target), job.member_target)
    pre_u8, _ = normalize_optical(pre.array, pre.nodata)
    post_u8, _ = normalize_sar(post.array, post.nodata)
    mask = tgt.array[0].astype(np.uint8)
    out: dict[str, TileArrays] = {}
    for t in tile_pair(pre_u8, post_u8, mask, cfg):
        lossless = decode_optical(encode_optical(t.pre, "png", cfg.png_compression), f"{job.raw_id} r{t.row} c{t.col}")
        out[f"{job.raw_id}_r{t.row}_c{t.col}"] = (lossless, t.post, t.mask)
    return out


def _batch(items: list[TileArrays]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.from_numpy(np.stack([i[0] for i in items]))
    post = torch.from_numpy(np.stack([i[1] for i in items]))
    mask = torch.from_numpy(np.stack([i[2] for i in items]).astype(np.int64))
    return pre, post, mask


def compare_codecs(predict: PredictFn, pairs: Iterator[tuple[str, str, str, TileArrays, TileArrays]], *, n_boot: int = 1000,
                   seed: int = 0, batch_size: int = 8) -> dict[str, Any]:
    """Metrics of the PNG and the JPEG variant of the same tiles and their difference.

    Args:
        predict: ``(pre uint8 (B,3,H,W), post uint8 (B,1,H,W)) -> (q (B,H,W), s (B,3,H,W))`` FP32 probabilities.
        pairs: ``(raw_id, event, tile_id, png_arrays, jpeg_arrays)``; the masks of both variants must match.

    Raises:
        DataIntegrityError: masks or post images differ between the variants (they are lossless in both).
    """
    rows = {"png": [], "jpeg": []}
    diff_q, diff_s, n_q, n_s = 0.0, 0.0, 0, 0
    buf: list[tuple[str, str, str, TileArrays, TileArrays]] = []

    def flush() -> None:
        nonlocal diff_q, diff_s, n_q, n_s
        if not buf:
            return
        probs = {}
        for name, k in (("png", 3), ("jpeg", 4)):
            pre, post, mask = _batch([b[k] for b in buf])
            q, s = predict(pre, post)
            q, s = q.float().cpu(), s.float().cpu()
            conf = tile_confusions(predict_from_probs(q, s), mask).reshape(len(buf), 16).numpy()
            for (raw_id, event, tid, _, _), c in zip(buf, conf):
                rows[name].append({"raw_id": raw_id, "event": event, "tile_id": tid, **dict(zip(COUNT_COLUMNS, (int(x) for x in c)))})
            probs[name] = (q, s, mask)
        qp, sp, mask = probs["png"]
        qj, sj, _ = probs["jpeg"]
        valid = mask != 255
        bld = valid & (mask >= 1) & (mask <= 3)
        diff_q += float((qp - qj).abs()[bld].sum())
        n_q += int(bld.sum())
        diff_s += float((sp - sj).abs().sum(dim=1)[bld].sum() / 2.0)  # total variation distance per pixel
        n_s += int(bld.sum())
        buf.clear()

    for item in pairs:
        _, _, tid, png, jpg = item
        if not np.array_equal(np.asarray(png[2]), np.asarray(jpg[2])) or not np.array_equal(np.asarray(png[1]), np.asarray(jpg[1])):
            raise DataIntegrityError(f"tile {tid}: mask or SAR differ between the rebuilt tile and the shard (both should be lossless)",
                                     context={"tile_id": tid})
        buf.append(item)
        if len(buf) >= batch_size:
            flush()
    flush()
    if not rows["png"]:
        raise DataIntegrityError("codec check: no tiles compared", context={})
    dfs = {k: pd.DataFrame(v) for k, v in rows.items()}
    met = {k: named_metrics(d[COUNT_COLUMNS].to_numpy(dtype=np.int64).sum(axis=0)) for k, d in dfs.items()}
    boot = cluster_bootstrap_diff(dfs["png"], dfs["jpeg"], cluster="raw_id", n_boot=n_boot, seed=seed)
    res = {k: {m: met[k][m] for m in ("score", "F1_loc", "F1_dmg")} for k in met}
    delta = {m: res["jpeg"][m] - res["png"][m] for m in ("score", "F1_loc", "F1_dmg")}
    return {"png": res["png"], "jpeg": res["jpeg"], "delta": delta,
            "delta_score_ci": [boot["ci_low"], boot["ci_high"]], "bootstrap": boot,
            "mean_abs_diff_q_bldg": diff_q / n_q if n_q else math.nan, "mean_tv_dmg_bldg": diff_s / n_s if n_s else math.nan,
            "n_tiles": int(len(dfs["png"])), "n_raw": int(dfs["png"]["raw_id"].nunique()),
            "status": "PASS" if abs(delta["score"]) <= DELTA_MAX else "FAIL"}


def _pairs(rm: RunModel, cfg: BrightDataConfig, src: BrightSource, jobs: list[Any], manifest: pd.DataFrame) -> Iterator[tuple[str, str, str, TileArrays, TileArrays]]:
    ds = rm.dataset("val_iid")
    index = {t: i for i, t in enumerate(ds.frame["tile_id"].astype(str))}
    for job in jobs:
        ref = reference_tiles(cfg, src, job)
        stored = set(manifest.loc[manifest["raw_id"] == job.raw_id, "tile_id"].astype(str))
        if set(ref) != stored:
            raise DataIntegrityError(f"{job.raw_id}: rebuilt tiles {sorted(set(ref) ^ stored)[:5]} differ from the manifest",
                                     context={"raw_id": job.raw_id, "rebuilt": len(ref), "stored": len(stored)})
        for tid in sorted(ref):
            item = ds[index[tid]]
            jpg = (item["pre"].numpy(), item["post"].numpy(), item["mask"].numpy())
            yield job.raw_id, job.event, tid, ref[tid], jpg


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.codec_check", description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/data_bright.yaml"))
    p.add_argument("--n-pairs", type=int, default=200)
    p.add_argument("--meta-dir", type=Path, default=None, help="manifest_raw.parquet + splits.parquet (default <tiles>/meta)")
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("codec_check"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="codec_check")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    if not Path(args.run_dir).is_dir():
        raise ResumeError(f"run dir not found: {args.run_dir}", context={"run_dir": str(args.run_dir)})
    if args.n_pairs < 1:
        raise ValueError(f"--n-pairs must be >= 1, got {args.n_pairs}")
    device = resolve_device(str(args.device))
    rm = RunModel(Path(args.run_dir), "best", device, tiles_root=args.tiles_root, num_workers=0, batch_size=args.batch_size)
    manifest = read_parquet(rm.manifest)
    codec = manifest_codec(manifest)
    if codec == "png":
        return CliResult(status="NOT_APPLICABLE", details={"codec": codec, "reason": "all optical tiles are PNG (lossless): nothing to compare"},
                         summary=["codec_check: NOT_APPLICABLE (all tiles PNG)"])
    cfg = load_bright_config(Path(args.config))
    meta = Path(args.meta_dir) if args.meta_dir is not None else rm.cfg.tiles_dir() / "meta"
    raw_ids = set(sample_raw_ids(manifest, int(args.n_pairs)))
    jobs = [j for j in select_jobs(read_parquet(meta / "manifest_raw.parquet"), read_parquet(meta / "splits.parquet"), cfg) if j.raw_id in raw_ids]
    if len(jobs) != len(raw_ids):
        raise DataIntegrityError(f"{len(raw_ids) - len(jobs)} sampled raw image(s) not found in {meta}", context={"meta": str(meta)})

    def predict(pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            pre_n, post_n = rm.normalize(pre.to(device, torch.float32) / 255.0, post.to(device, torch.float32) / 255.0)
            return rm.probs(pre_n, post_n)

    with BrightSource(cfg) as src:
        res = compare_codecs(predict, _pairs(rm, cfg, src, jobs, manifest), batch_size=int(args.batch_size))
    details = {"codec": codec, "n_pairs": len(jobs), **res, "threshold": DELTA_MAX}
    summary = [f"codec_check {rm.name}: {res['n_tiles']} tiles / {res['n_raw']} raw, score PNG {res['png']['score']:.4f} "
               f"JPEG {res['jpeg']['score']:.4f}, Δ {res['delta']['score']:+.4f} CI [{res['delta_score_ci'][0]:+.4f}, {res['delta_score_ci'][1]:+.4f}] "
               f"-> {res['status']}"]
    if res["status"] != "PASS":
        raise QualityGateError(f"codec check FAIL: |Δscore| = {abs(res['delta']['score']):.4f} > {DELTA_MAX}: {ADVICE}", context=details)
    return CliResult(status="PASS", details=details, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
