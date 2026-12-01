"""Extract one raw BRIGHT triplet (pre / post / target GeoTIFF) for an inference demo.

``python -m dmgcd.data.extract_raw_pair --config configs/data_bright.yaml --raw-id noto-earthquake_00000010
[--meta-dir <dir>] --out <dir>``

The members are copied byte for byte from the archives (``BrightSource``: stream or local) to ``pre.tif``,
``post.tif`` and ``target.tif``. The raw id must belong to ``ood_test`` or ``test_iid`` (an image seen in training
or used for checkpoint selection would make the demo look better than it is) — otherwise ValueError.

Exit codes: 0 OK, 1 bad raw id / split, 3 data, 9 remote I/O.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dmgcd.data.bright_source import BrightSource, load_bright_config
from dmgcd.data.tables import read_parquet
from dmgcd.data.tiling import select_jobs
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_bytes, sha256_file
from dmgcd.logging_utils import setup_logging

__all__ = ["ALLOWED_SPLITS", "main"]

log = logging.getLogger(__name__)

ALLOWED_SPLITS = ("ood_test", "test_iid")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.extract_raw_pair", description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/data_bright.yaml"))
    p.add_argument("--raw-id", required=True)
    p.add_argument("--meta-dir", type=Path, default=None, help="manifest_raw.parquet + splits.parquet (default <tiles_dir>/meta)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="extract_raw_pair")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    cfg = load_bright_config(Path(args.config))
    meta = Path(args.meta_dir) if args.meta_dir is not None else Path(cfg.tiles_dir) / "meta"
    raw = read_parquet(meta / "manifest_raw.parquet")
    splits = read_parquet(meta / "splits.parquet")
    row = splits[splits["raw_id"] == args.raw_id]
    if row.empty:
        raise ValueError(f"raw id {args.raw_id!r} not in {meta / 'splits.parquet'}")
    split = str(row["split"].iloc[0])
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"raw id {args.raw_id} is in split {split!r}; a demo pair must come from {ALLOWED_SPLITS}")
    jobs = [j for j in select_jobs(raw, splits, cfg) if j.raw_id == args.raw_id]
    if not jobs:
        raise DataIntegrityError(f"{args.raw_id}: no tiling job (event limited or excluded?)", context={"raw_id": args.raw_id})
    job = jobs[0]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    with BrightSource(cfg) as src:
        for kind, member, name in (("pre", job.member_pre, "pre.tif"), ("post", job.member_post, "post.tif"), ("target", job.member_target, "target.tif")):
            atomic_write_bytes(out / name, src.read_member(kind, member))
            files[name] = {"member": member, "sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size}
    return CliResult(status="OK", details={"raw_id": args.raw_id, "event": job.event, "split": split, "files": files},
                     summary=[f"extract_raw_pair {args.raw_id} ({job.event}, {split}) -> {out}: " + ", ".join(files)])


if __name__ == "__main__":
    raise SystemExit(main())
