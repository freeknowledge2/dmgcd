"""Pre-read tile files once at the start of a Kaggle session (read-only).

``python -m dmgcd.data.prewarm --tiles <dir> --out <dir> [--splits train,val_iid] [--threads 64]``

Kaggle fetches the files of a mounted dataset lazily: the first read of ``bright-tiles-512-v1``
(35.7k small PNG files) is slow, later reads come from the local cache. Measured on 2×T4 in a batch
run (2026-11-28): 16 tiles/s cold with 16 threads, 59 tiles/s with 64 threads, 1172 tiles/s warm.
Reading every member of the selected splits in parallel once (~3–4 min for the whole dataset) moves
that cost out of the training loop. Nothing is written except the report; the data are not decoded.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from dmgcd.data.shards import ShardReader
from dmgcd.data.tables import read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.logging_utils import setup_logging

__all__ = ["PARTS", "prewarm_tiles", "main"]

log = logging.getLogger(__name__)

PARTS = ("pre", "post", "mask")
_LOG_EVERY_S = 20.0


def _members(manifest: Path, splits: Sequence[str]) -> list[tuple[str, str]]:
    df = read_parquet(manifest)
    if "split" not in df.columns:
        raise DataIntegrityError(f"{manifest}: no 'split' column", context={"manifest": str(manifest)})
    unknown = sorted(set(splits) - set(df["split"].astype(str).unique()))
    if unknown:
        raise DataIntegrityError(
            f"{manifest}: splits {unknown} not present (have {sorted(df['split'].astype(str).unique())})",
            context={"manifest": str(manifest), "splits": list(splits)},
        )
    sel = df[df["split"].isin(list(splits))]
    out: list[tuple[str, str]] = []
    for part in PARTS:
        out += list(zip(sel[f"shard_{part}"].astype(str), sel[f"member_{part}"].astype(str)))
    return out


def prewarm_tiles(tiles_root: Path, splits: Sequence[str], *, threads: int = 64, manifest: Path | None = None) -> dict[str, Any]:
    """Read (and discard) every pre/post/mask member of ``splits``; returns counts and rates.

    Raises:
        DataIntegrityError: unknown split, missing shard or member (first failure, with its path).
        ValueError: ``threads < 1``.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    tiles_root = Path(tiles_root)
    manifest = Path(manifest) if manifest is not None else tiles_root / "manifest_tiles.parquet"
    members = _members(manifest, splits)
    local = threading.local()

    def read_one(item: tuple[str, str]) -> int:
        reader = getattr(local, "reader", None)
        if reader is None:
            reader = local.reader = ShardReader(tiles_root)
        return len(reader.read(*item))

    t0 = time.perf_counter()
    n, nbytes, last = 0, 0, t0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = [ex.submit(read_one, m) for m in members]
        try:
            for fut in as_completed(futures):
                nbytes += fut.result()
                n += 1
                now = time.perf_counter()
                if now - last >= _LOG_EVERY_S:
                    log.info("prewarm: %d/%d files, %.0f files/s, %.1f MB/s", n, len(members), n / (now - t0), nbytes / (now - t0) / 1e6)
                    last = now
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise
    dt = max(time.perf_counter() - t0, 1e-9)
    n_tiles = len(members) // len(PARTS)
    res = {
        "splits": list(splits),
        "threads": threads,
        "tiles": n_tiles,
        "files": n,
        "bytes": nbytes,
        "seconds": dt,
        "tiles_per_s": n_tiles / dt,
        "MB_per_s": nbytes / dt / 1e6,
    }
    log.info("prewarm done: %d tiles (%d files, %.2f GB) in %.1f s = %.1f tiles/s", n_tiles, n, nbytes / 1e9, dt, n_tiles / dt)
    return res


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.prewarm", description=__doc__.splitlines()[0])
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/prewarm"))
    p.add_argument("--splits", default="train,val_iid", help="comma separated splits to read")
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="prewarm")
def main(argv: list[str]) -> CliResult:
    """CLI entry point (read-only; exit 3 on a missing shard/member or unknown split)."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    res = prewarm_tiles(args.tiles, splits, threads=args.threads, manifest=args.manifest)
    summary = [f"prewarm: {res['tiles']} tiles of {','.join(splits)} in {res['seconds']:.1f} s ({res['tiles_per_s']:.1f} tiles/s, {res['MB_per_s']:.1f} MB/s)"]
    return CliResult(status="OK", details=res, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
