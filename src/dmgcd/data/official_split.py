"""Official BRIGHT standard split for gate G2 (calibration against the published benchmark), without new tiling.

``python -m dmgcd.data.official_split --manifest <tiles_root>/manifest_tiles.parquet
[--lists configs/splits/bright_official_standard_ML] [--min-coverage 0.9] --out <dir>``

The lists (``train_set.txt``, ``val_set.txt``, ``test_set.txt`` of ChenHongruixuan/BRIGHT, pinned by sha256 in
``source.json``) name raw 1024 px images. Every tile of ``bright-tiles-512-v1`` carries its ``raw_id``, so the official
split is a relabelling of the existing manifest: ``train_set -> train``, ``val_set -> val_iid``,
``test_set -> test_iid``; tiles of images that are in no list become ``discard`` (never loaded). The dataset itself is
not touched; ``<out>/manifest_tiles_official.parquet`` is referenced by ``configs/train_A_bright_official.yaml``.

Known, reported differences to the paper's evaluation: the restricted events (ukraine-conflict, mexico-hurricane,
myanmar-hurricane — licence of their optical pre images) were never tiled, and images dropped by the Stage 1 quality
filter are missing; ``coverage.json`` lists both per split. The run aborts (exit 3) when fewer than
``--min-coverage`` of the listed images of the tiled events are present in any split, or when a raw id is in two lists.

Exit codes: 0 OK, 3 data (checksum, overlap, coverage), 1 other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from dmgcd.data.tables import atomic_write_parquet, read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, DataLeakError, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import project_root

__all__ = ["LIST_TO_SPLIT", "DEFAULT_LISTS", "load_official_lists", "official_manifest", "main"]

log = logging.getLogger(__name__)

LIST_TO_SPLIT = {"train_set.txt": "train", "val_set.txt": "val_iid", "test_set.txt": "test_iid"}
DEFAULT_LISTS = Path("configs/splits/bright_official_standard_ML")
RESTRICTED_EVENTS = ("ukraine-conflict", "mexico-hurricane", "myanmar-hurricane")


def _event_of(raw_id: str) -> str:
    return raw_id.rsplit("_", 1)[0]


def load_official_lists(directory: Path, *, verify: bool = True) -> dict[str, list[str]]:
    """``{dmgcd split: [raw_id, ...]}`` from the three list files; sha256 checked against ``source.json``.

    Raises:
        DataIntegrityError: file missing or checksum mismatch.
        DataLeakError: a raw id in two lists.
    """
    d = Path(directory)
    src = json.loads((d / "source.json").read_text(encoding="utf-8")) if verify else {"files": {}}
    out: dict[str, list[str]] = {}
    for fname, split in LIST_TO_SPLIT.items():
        path = d / fname
        if not path.is_file():
            raise DataIntegrityError(f"official split list missing: {path}", context={"path": str(path)})
        data = path.read_bytes()
        if verify:
            want = src["files"][fname]["sha256"]
            got = hashlib.sha256(data).hexdigest()
            if got != want:
                hint = ""
                if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == want:
                    hint = ". CRLF checkout detected. Use a fresh checkout with LF line endings."
                raise DataIntegrityError(f"{path}: sha256 {got} != pinned {want}{hint}",
                                         context={"path": str(path), "sha256": got, "pinned": want})
        ids = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
        if len(set(ids)) != len(ids):
            raise DataLeakError(f"duplicate raw ID within {fname}", context={"path": str(path)})
        out[split] = ids
    seen: dict[str, str] = {}
    dup = []
    for split, ids in out.items():
        for r in ids:
            if r in seen and seen[r] != split:
                dup.append((r, seen[r], split))
            seen[r] = split
    if dup:
        raise DataLeakError(f"official lists overlap: {dup[:5]}", context={"overlap": [list(x) for x in dup[:20]]})
    return out


def official_manifest(manifest: pd.DataFrame, lists: dict[str, list[str]], *, min_coverage: float = 0.9) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Relabel the tile manifest with the official split and report coverage.

    Args:
        manifest: tile manifest (columns ``raw_id``, ``event``, ``split``, ...).
        lists: output of :func:`load_official_lists`.
        min_coverage: minimum share of listed images of the TILED events present among the tiles, per split.

    Returns:
        ``(relabelled manifest, coverage report)``; the original split is kept in ``split_dmgcd``.

    Raises:
        DataIntegrityError: missing columns or coverage below ``min_coverage``.
    """
    for col in ("raw_id", "event", "split"):
        if col not in manifest.columns:
            raise DataIntegrityError(f"manifest lacks column {col!r}", context={"columns": list(manifest.columns)[:20]})
    official = {r: s for s, ids in lists.items() for r in ids}
    df = manifest.copy()
    df["split_dmgcd"] = df["split"]
    df["split"] = df["raw_id"].astype(str).map(official).fillna("discard")
    tiled_events = set(df["event"].astype(str))
    tiled_raw = set(df["raw_id"].astype(str))
    report: dict[str, Any] = {"per_split": {}, "min_coverage": float(min_coverage), "restricted_events_not_tiled": [], "low_coverage": []}
    for split, ids in lists.items():
        listed_tiled = [r for r in ids if _event_of(r) in tiled_events]
        not_tiled_events = sorted({_event_of(r) for r in ids if _event_of(r) not in tiled_events})
        present = [r for r in listed_tiled if r in tiled_raw]
        cov = len(present) / len(listed_tiled) if listed_tiled else 0.0
        per_event = {}
        for ev in sorted({_event_of(r) for r in listed_tiled}):
            ev_ids = [r for r in listed_tiled if _event_of(r) == ev]
            per_event[ev] = {"listed": len(ev_ids), "present": sum(r in tiled_raw for r in ev_ids)}
        report["per_split"][split] = {"listed": len(ids), "listed_in_tiled_events": len(listed_tiled), "present": len(present),
                                      "coverage": cov, "events_not_tiled": not_tiled_events,
                                      "listed_in_events_not_tiled": len(ids) - len(listed_tiled),
                                      "n_tiles": int((df["split"] == split).sum()), "per_event": per_event}
        report["restricted_events_not_tiled"] = sorted(set(report["restricted_events_not_tiled"]) | set(not_tiled_events))
        if cov < min_coverage:
            report["low_coverage"].append(split)
    report["n_tiles_discard"] = int((df["split"] == "discard").sum())
    report["moved_from_ood_test_to_official"] = int(((df["split_dmgcd"] == "ood_test") & (df["split"] != "discard")).sum())
    if report["low_coverage"]:
        raise DataIntegrityError(
            f"official split coverage below {min_coverage:.0%} in {report['low_coverage']}: "
            + ", ".join(f"{s} {report['per_split'][s]['coverage']:.1%}" for s in report["low_coverage"]),
            context={"coverage": {s: v["coverage"] for s, v in report["per_split"].items()}})
    return df, report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.official_split", description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--lists", type=Path, default=None, help=f"default: <repo>/{DEFAULT_LISTS}")
    p.add_argument("--min-coverage", type=float, default=0.9)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="official_split")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out, args.log_level)
    lists = load_official_lists(args.lists or project_root() / DEFAULT_LISTS)
    df, report = official_manifest(read_parquet(args.manifest), lists, min_coverage=args.min_coverage)
    path = atomic_write_parquet(df.reset_index(drop=True), out / "manifest_tiles_official.parquet")
    report.update(source_manifest=str(args.manifest), manifest=str(path))
    atomic_write_json(out / "coverage.json", report)
    summary = ["official split: " + ", ".join(f"{s} {v['n_tiles']} tiles (coverage {v['coverage']:.1%})" for s, v in report["per_split"].items())
               + f"; discard {report['n_tiles_discard']}; events not tiled: {report['restricted_events_not_tiled']}"]
    return CliResult(status="OK", details=report, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
