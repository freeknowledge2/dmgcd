"""Merge a main tiles root with supplementary tile sets into one root of symlinks plus a merged manifest.

``python -m dmgcd.data.merge_tiles --main <tiles_dir> --extra <tiles_dir> [--extra ...] --out <merged_dir>``

Used by research gate G2: ``bright-tiles-512-v1`` (main, frozen manifest) + ``bright-tiles-512-v1-buffer418`` (the
images of the dmgcd buffer zone, tiled with ``dmgcd.data.tiling --raw-ids``). Neither input is modified.

1. From the main root the shard directories its manifest references, ``stats.json`` and ``meta/`` are linked into
   ``<out>``, so normalisation statistics and split metadata stay those of the main set (its reports and logs are
   not linked: ``<out>`` gets its own).
2. From each extra root only the top-level shard directories its manifest references are linked; a name that
   already exists in ``<out>`` is a shard-id collision (DataIntegrityError).
3. Manifests must have the same columns; ``tile_id`` and ``raw_id`` must not repeat across sources.
4. Every shard id of the merged manifest must resolve under ``<out>`` (zip or Kaggle-extracted dir layout).
5. ``<out>/manifest_tiles.parquet`` (main rows first) and ``<out>/merge_report.json`` (sources, manifest sha256,
   tiles per source and split).

Exit codes: 0 OK, 3 data (columns, duplicates, collisions, unresolvable shards), 1 other.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from dmgcd.data.shards import ShardReader
from dmgcd.data.tables import atomic_write_parquet, read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.logging_utils import setup_logging

__all__ = ["MANIFEST", "SHARD_COLUMNS", "MAIN_SHARED", "shard_dirs", "merge_tile_roots", "main"]

log = logging.getLogger(__name__)

MANIFEST = "manifest_tiles.parquet"
SHARD_COLUMNS = ("shard_pre", "shard_post", "shard_mask")
MAIN_SHARED = ("stats.json", "meta")


def shard_dirs(manifest: pd.DataFrame) -> set[str]:
    """Top-level directories (e.g. ``train``, ``discard``) of the shard ids referenced by ``manifest``."""
    out: set[str] = set()
    for col in SHARD_COLUMNS:
        out |= {Path(str(s)).parts[0] for s in manifest[col].unique()}
    return out


def _link(src: Path, dst: Path) -> None:
    os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())


def merge_tile_roots(main_root: Path, extra_roots: list[Path], out: Path) -> dict[str, Any]:
    """Build the merged root ``out`` (see the module docstring); returns the merge report.

    Raises:
        DataIntegrityError: ``out`` not empty, manifest columns differ, duplicate tile/raw ids, shard-id collision,
            or a shard that does not resolve under ``out``.
    """
    main_root, out = Path(main_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise DataIntegrityError(f"{out} is not empty; merge into a fresh directory", context={"out": str(out)})
    out.mkdir(parents=True, exist_ok=True)
    sources = [main_root, *(Path(e) for e in extra_roots)]
    frames = [read_parquet(r / MANIFEST) for r in sources]
    cols = list(frames[0].columns)
    for r, df in zip(sources[1:], frames[1:]):
        if set(df.columns) != set(cols):
            raise DataIntegrityError(
                f"{r / MANIFEST}: columns differ from the main manifest: {sorted(set(df.columns) ^ set(cols))}",
                context={"extra": str(r), "diff": sorted(set(df.columns) ^ set(cols))},
            )
    for key in ("tile_id", "raw_id"):
        seen: dict[str, str] = {}
        dup: list[str] = []
        for r, df in zip(sources, frames):
            for v in df[key].astype(str).unique():
                if v in seen:
                    dup.append(v)
                seen[v] = str(r)
        if dup:
            raise DataIntegrityError(f"{len(dup)} {key}(s) in more than one source, e.g. {sorted(dup)[:10]}", context={key: sorted(dup)[:20]})
    for name in sorted(shard_dirs(frames[0])) + [n for n in MAIN_SHARED if (main_root / n).exists()]:
        _link(main_root / name, out / name)
    for r, df in zip(sources[1:], frames[1:]):
        for d in sorted(shard_dirs(df)):
            if (out / d).exists() or (out / d).is_symlink():
                raise DataIntegrityError(
                    f"shard directory {d!r} of {r} collides with an entry of the main root {main_root}",
                    context={"extra": str(r), "dir": d},
                )
            if not (r / d).is_dir():
                raise DataIntegrityError(f"{r}: shard directory {d!r} referenced by its manifest is missing", context={"extra": str(r), "dir": d})
            _link(r / d, out / d)
    merged = pd.concat([frames[0], *(df[cols] for df in frames[1:])], ignore_index=True)
    reader = ShardReader(out)
    unresolved = []
    for sid in sorted(set().union(*(set(merged[c].astype(str)) for c in SHARD_COLUMNS))):
        try:
            reader.layout(sid)
        except DataIntegrityError:
            unresolved.append(sid)
    if unresolved:
        raise DataIntegrityError(f"{len(unresolved)} shard(s) do not resolve under {out}, e.g. {unresolved[:10]}", context={"shards": unresolved[:20]})
    atomic_write_parquet(merged, out / MANIFEST)
    report: dict[str, Any] = {
        "out": str(out),
        "n_tiles": int(len(merged)),
        "sources": [
            {"root": str(r), "manifest_sha256": sha256_file(r / MANIFEST), "n_tiles": int(len(df)), "n_raw": int(df["raw_id"].nunique()),
             "tiles_per_split": {str(k): int(v) for k, v in df["split"].value_counts().sort_index().items()}}
            for r, df in zip(sources, frames)
        ],
        "manifest_sha256": sha256_file(out / MANIFEST),
    }
    atomic_write_json(out / "merge_report.json", report)
    return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.merge_tiles", description=__doc__.splitlines()[0])
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--extra", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="merge_tiles")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    report = merge_tile_roots(args.main, args.extra, args.out)
    setup_logging(args.out, args.log_level)
    summary = [f"merged tiles: {report['n_tiles']} tiles -> {args.out}"] + [
        f"  {s['root']}: {s['n_tiles']} tiles, {s['n_raw']} raw, {s['tiles_per_split']}" for s in report["sources"]
    ]
    return CliResult(status="OK", exit_code=0, details={"n_tiles": report["n_tiles"]}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
