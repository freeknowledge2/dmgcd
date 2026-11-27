"""Verify a finished tiles directory (local output or the mounted Kaggle dataset) before training uses it.

``python -m dmgcd.data.verify_tiles --tiles <tiles_dir> --out <report_dir> [--decode-sample N] [--max-excluded K]``

Read-only on ``--tiles`` (works on ``/kaggle/input``). Checks:

1. required files: ``manifest_tiles.parquet``, ``stats.json``, ``tiling_report.json``, ``tiling_state.json``,
   ``meta/{manifest_raw.parquet, splits.parquet, splits_bright.yaml}``;
2. ``tiling_report.json``: status ``COMPLETED``, ``pairs_excluded <= --max-excluded``, size within the budget;
3. manifest: columns needed by Stage 2, unique ``tile_id``, per-split counts equal to the report, one codec
   equal to the report's codec;
4. every referenced shard resolves (``zip`` or Kaggle-extracted ``dir`` layout) and every member exists;
5. a seeded sample of tiles (``--decode-sample``, 0 = all) decodes to the tensor contract shapes, mask values
   lie in {class values, 255}, and the decoded pre/post arrays hash to ``md5_pre_array`` / ``md5_post_array``;
6. ``stats.json`` schema (3 optical + 1 SAR channel, finite, std > 0, n_tiles > 0);
7. the nine leak assertions (:func:`dmgcd.data.check_splits.run_all_checks`);
8. reference sha256 of the metadata files, written to ``<out>/verify_tiles.json``.

Any failure -> DataIntegrityError (exit 3) listing all problems; the report is written in both cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmgcd.data.check_splits import load_inputs, run_all_checks
from dmgcd.data.codecs import decode_gray, decode_optical
from dmgcd.data.shards import ShardReader
from dmgcd.errors import CliResult, DataIntegrityError, DataLeakError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.logging_utils import setup_logging

__all__ = [
    "REQUIRED_FILES",
    "REQUIRED_COLUMNS",
    "REFERENCE_FILES",
    "check_report",
    "check_manifest",
    "check_members",
    "check_decoded_sample",
    "check_stats",
    "verify_tiles",
    "main",
]

log = logging.getLogger(__name__)

REQUIRED_FILES = (
    "manifest_tiles.parquet",
    "stats.json",
    "tiling_report.json",
    "tiling_state.json",
    "meta/manifest_raw.parquet",
    "meta/splits.parquet",
    "meta/splits_bright.yaml",
)
REQUIRED_COLUMNS = (
    "tile_id", "raw_id", "event", "event_type", "split",
    "shard_pre", "member_pre", "shard_post", "member_post", "shard_mask", "member_mask",
    "px_0", "px_1", "px_2", "px_3", "px_255", "codec", "md5_pre_array", "md5_post_array",
)
REFERENCE_FILES = (
    "manifest_tiles.parquet",
    "stats.json",
    "tiling_report.json",
    "meta/manifest_raw.parquet",
    "meta/splits.parquet",
    "meta/splits_bright.yaml",
)
MAX_EXAMPLES = 20


def check_report(report: dict[str, Any], *, max_excluded: int, budget_gb: float) -> list[str]:
    """Problems with ``tiling_report.json`` (status, exclusions, size)."""
    problems = []
    if report.get("status") != "COMPLETED":
        problems.append(f"tiling status {report.get('status')!r} != 'COMPLETED' (stop_reason {report.get('stop_reason')})")
    if int(report.get("pairs_excluded", 0)) > max_excluded:
        problems.append(f"{report.get('pairs_excluded')} excluded pair(s) > allowed {max_excluded}: {report.get('excluded_reasons')}")
    size = float(report.get("size_gb", math.inf))
    if not size <= budget_gb:
        problems.append(f"tiles size {size:.2f} GB exceeds the {budget_gb} GB budget")
    return problems


def check_manifest(tiles: pd.DataFrame, report: dict[str, Any]) -> list[str]:
    """Problems with ``manifest_tiles.parquet`` (columns, uniqueness, counts and codec vs the report)."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in tiles.columns]
    if missing:
        return [f"manifest lacks columns {missing}"]
    dup = tiles["tile_id"][tiles["tile_id"].duplicated()].tolist()
    if dup:
        problems.append(f"{len(dup)} duplicated tile_id(s), e.g. {dup[:MAX_EXAMPLES]}")
    counts = {str(k): int(v) for k, v in tiles["split"].value_counts().items()}
    expected = {str(k): int(v) for k, v in report.get("tiles_per_split", {}).items() if int(v) > 0}
    if counts != expected:
        problems.append(f"tiles per split {counts} != tiling_report {expected}")
    codecs = sorted(tiles["codec"].unique().tolist())
    if codecs != [report.get("codec")]:
        problems.append(f"manifest codecs {codecs} != report codec {report.get('codec')!r}")
    return problems


def check_members(tiles: pd.DataFrame, reader: ShardReader) -> tuple[list[str], dict[str, Any]]:
    """Every shard resolves and every member exists; returns ``(problems, layout_info)``."""
    problems: list[str] = []
    members: dict[str, set[str]] = {}
    shards = sorted(set(tiles["shard_pre"]) | set(tiles["shard_post"]) | set(tiles["shard_mask"]))
    layouts: Counter[str] = Counter()
    for shard in shards:
        try:
            members[shard] = set(reader.members(shard))
            layouts[reader.layout(shard)] += 1
        except DataIntegrityError as exc:
            problems.append(exc.message)
    missing: list[str] = []
    for col_s, col_m in (("shard_pre", "member_pre"), ("shard_post", "member_post"), ("shard_mask", "member_mask")):
        for shard, member in zip(tiles[col_s], tiles[col_m]):
            if shard in members and member not in members[shard]:
                missing.append(f"{shard}: {member}")
    if missing:
        problems.append(f"{len(missing)} member(s) missing from their shard, e.g. {missing[:MAX_EXAMPLES]}")
    return problems, {"n_shards": len(shards), "layouts": dict(layouts)}


def _md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def check_decoded_sample(
    tiles: pd.DataFrame, reader: ShardReader, *, n: int, seed: int, allowed_mask_values: set[int], tile_size: int | None
) -> tuple[list[str], int]:
    """Decode ``n`` seeded tiles (0 = all) and compare shapes, mask values and array hashes."""
    problems: list[str] = []
    idx = np.arange(len(tiles))
    if 0 < n < len(tiles):
        idx = np.sort(np.random.default_rng(seed).choice(len(tiles), size=n, replace=False))
    sample = tiles.iloc[idx]
    for r in sample.itertuples(index=False):
        try:
            pre = decode_optical(reader.read(r.shard_pre, r.member_pre), r.member_pre)
            post = decode_gray(reader.read(r.shard_post, r.member_post), r.member_post)
            mask = decode_gray(reader.read(r.shard_mask, r.member_mask), r.member_mask)
        except DataIntegrityError as exc:
            problems.append(f"{r.tile_id}: {exc.message}")
            continue
        size = tile_size or pre.shape[1]
        if pre.shape != (3, size, size) or post.shape != (size, size) or mask.shape != (size, size):
            problems.append(f"{r.tile_id}: shapes pre {pre.shape} post {post.shape} mask {mask.shape}, expected {size}px")
        bad_vals = sorted(set(np.unique(mask).tolist()) - allowed_mask_values)
        if bad_vals:
            problems.append(f"{r.tile_id}: mask values {bad_vals}")
        if r.codec == "png" and _md5(pre) != r.md5_pre_array:
            problems.append(f"{r.tile_id}: decoded pre array md5 differs from the manifest")
        if _md5(post[None]) != r.md5_post_array:
            problems.append(f"{r.tile_id}: decoded post array md5 differs from the manifest")
    return problems, int(len(sample))


def check_stats(stats: dict[str, Any]) -> list[str]:
    """Problems with ``stats.json`` (schema, finiteness, positive std, non-empty sample)."""
    problems = []
    for key, ch in (("optical", 3), ("sar", 1)):
        block = stats.get(key)
        if not isinstance(block, dict):
            problems.append(f"stats.json lacks '{key}'")
            continue
        mean, std = block.get("mean", []), block.get("std", [])
        if len(mean) != ch or len(std) != ch:
            problems.append(f"stats.json {key}: expected {ch} channel(s), got mean {len(mean)} std {len(std)}")
            continue
        if not all(math.isfinite(v) for v in [*mean, *std]) or not all(v > 0 for v in std):
            problems.append(f"stats.json {key}: non-finite values or std <= 0 ({mean}, {std})")
    if not int(stats.get("n_tiles", 0)) > 0:
        problems.append("stats.json was computed from 0 tiles")
    return problems


def verify_tiles(
    tiles_dir: Path, *, decode_sample: int = 200, max_excluded: int = 0, seed: int = 0, budget_gb: float = 15.0
) -> dict[str, Any]:
    """Run all checks; returns the report (``status`` PASS/FAIL, ``problems``, reference hashes)."""
    tiles_dir = Path(tiles_dir)
    missing = [f for f in REQUIRED_FILES if not (tiles_dir / f).is_file()]
    if missing:
        return {"status": "FAIL", "tiles_dir": str(tiles_dir), "problems": [f"missing files: {missing}"]}
    report = json.loads((tiles_dir / "tiling_report.json").read_text(encoding="utf-8"))
    state = json.loads((tiles_dir / "tiling_state.json").read_text(encoding="utf-8"))
    stats = json.loads((tiles_dir / "stats.json").read_text(encoding="utf-8"))
    inputs = load_inputs(tiles_dir / "meta", tiles_dir)
    tiles = inputs.tiles
    split_cfg = inputs.splits_doc.get("split_config", {})
    allowed = set(split_cfg.get("class_values", [0, 1, 2, 3])) | {255}
    problems: list[str] = []
    problems += check_report(report, max_excluded=max_excluded, budget_gb=budget_gb)
    problems += check_manifest(tiles, report)
    reader = ShardReader(tiles_dir)
    try:
        member_problems, layout_info = check_members(tiles, reader)
        problems += member_problems
        decode_problems, n_decoded = check_decoded_sample(
            tiles, reader, n=decode_sample, seed=seed, allowed_mask_values=allowed, tile_size=None
        )
        problems += decode_problems[:MAX_EXAMPLES]
        if len(decode_problems) > MAX_EXAMPLES:
            problems.append(f"... {len(decode_problems) - MAX_EXAMPLES} more decode problem(s)")
    finally:
        reader.close_all()
    problems += check_stats(stats)
    try:
        leak_results = run_all_checks(inputs)
    except DataLeakError as exc:
        leak_results = exc.context.get("results", [])
        problems.append(exc.message)
    return {
        "status": "FAIL" if problems else "PASS",
        "tiles_dir": str(tiles_dir),
        "problems": problems,
        "tiling": {
            k: report.get(k)
            for k in ("status", "codec", "codec_fallback", "pairs_total", "pairs_done", "pairs_excluded", "size_gb", "tiles_per_split")
        },
        "tiling_state": {"codec": state.get("codec"), "config_hash": state.get("config_hash"), "splits_sha256": state.get("splits_sha256")},
        "max_corner_shift_px": report.get("max_corner_shift_px"),
        "n_tiles": int(len(tiles)),
        "shards": layout_info,
        "decoded_tiles": n_decoded,
        "leak_checks": leak_results,
        "stats": {"n_tiles": stats.get("n_tiles"), "optical": stats.get("optical"), "sar": stats.get("sar"), "scale": stats.get("scale")},
        "splits_manifest_raw_sha256": inputs.splits_doc.get("manifest_raw_sha256"),
        "sha256": {f: sha256_file(tiles_dir / f) for f in REFERENCE_FILES},
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.verify_tiles", description=__doc__.splitlines()[0])
    p.add_argument("--tiles", type=Path, required=True, help="tiles directory (manifest_tiles.parquet, meta/, shards)")
    p.add_argument("--out", type=Path, required=True, help="report directory (must be writable)")
    p.add_argument("--decode-sample", type=int, default=200, help="tiles to decode and hash-check (0 = all)")
    p.add_argument("--max-excluded", type=int, default=0, help="allowed excluded pairs in tiling_report.json")
    p.add_argument("--budget-gb", type=float, default=15.0, help="maximum tiles size (plan: 15 GB)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="verify_tiles")
def main(argv: list[str]) -> CliResult:
    """CLI entry point: writes ``<out>/verify_tiles.json``; FAIL -> DataIntegrityError (exit 3)."""
    args = _parse_args(argv)
    setup_logging(None, args.log_level)
    result = verify_tiles(
        args.tiles, decode_sample=args.decode_sample, max_excluded=args.max_excluded, seed=args.seed, budget_gb=args.budget_gb
    )
    atomic_write_json(Path(args.out) / "verify_tiles.json", result)
    summary = [
        f"verify_tiles: {result['status']} | tiles {result.get('n_tiles')} | shards {result.get('shards')} | "
        f"decoded {result.get('decoded_tiles')}",
        *[f"  PROBLEM {p}" for p in result["problems"]],
        *[f"  sha256 {k} {v}" for k, v in result.get("sha256", {}).items()],
    ]
    if result["status"] != "PASS":
        for line in summary:
            print(line)  # final CLI summary (allowed by the contract)
        raise DataIntegrityError(
            f"tiles verification failed with {len(result['problems'])} problem(s): {result['problems'][:MAX_EXAMPLES]}",
            context={"problems": result["problems"]},
        )
    return CliResult(status="PASS", details={k: result[k] for k in ("n_tiles", "shards", "decoded_tiles", "sha256")}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
