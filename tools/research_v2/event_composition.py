"""Per-event GT composition of BRIGHT targets for the fold rule of protocol 2.0 (Phase 01, P01-2). CPU only.

``python tools/research_v2/event_composition.py --targets <dir with *_building_damage.tif> --out <dir>``

Reads only the label rasters (``target/<event>_<id>_building_damage.tif``), never images. For every tile it counts
4-connected GT components of classes 1, 2, 3 (:func:`dmgcd.metrics_v2.component_counts`) and the pixels of every
class; writes ``composition_per_tile.csv`` and ``composition.csv`` (one row per R-core event, the input of
``make_folds_v2.py``) plus their sha256. Masks with values outside {0,1,2,3,255} stop the run with exit code 3.
Intended to run on a Kaggle CPU session or locally; it needs no GPU and no network.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dmgcd.access_lock import file_sha256
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.folds_v2 import R_CORE
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.metrics_v2 import component_counts, validate_mask

HAZARD = {"bata-explosion": "explosion", "beirut-explosion": "explosion", "congo-volcano": "volcano",
          "haiti-earthquake": "earthquake", "hawaii-wildfire": "wildfire", "la_palma-volcano": "volcano",
          "libya-flood": "flood", "marshall-wildfire": "wildfire", "morocco-earthquake": "earthquake",
          "noto-earthquake": "earthquake", "turkey-earthquake": "earthquake"}
SUFFIX = "_building_damage.tif"


def _read_mask(path: Path) -> np.ndarray:
    import tifffile

    arr = np.asarray(tifffile.imread(str(path)))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return validate_mask(arr, name=str(path))


def _event_of(name: str) -> str:
    for ev in sorted(HAZARD, key=len, reverse=True):
        if name.startswith(ev + "_"):
            return ev
    return name.rsplit("_", 2)[0]


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="event_composition_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Count components and pixels per tile and per event."""
    args = _parse(list(sys.argv[1:] if argv is None else argv))
    files = sorted(args.targets.glob(f"*{SUFFIX}"))
    if not files:
        raise DataIntegrityError(f"no *{SUFFIX} files in {args.targets}", context={"path": str(args.targets)})
    per_tile: list[dict[str, Any]] = []
    for f in files:
        name = f.name[: -len(SUFFIX)]
        ev = _event_of(name)
        g = _read_mask(f)
        cc = component_counts(g)
        px = np.bincount(np.where(g == 255, 4, g).ravel().astype(np.int64), minlength=5)
        per_tile.append({"tile": name, "event": ev, "n_comp_intact": cc[1], "n_comp_damaged": cc[2], "n_comp_destroyed": cc[3],
                         "px_bg": int(px[0]), "px_intact": int(px[1]), "px_damaged": int(px[2]), "px_destroyed": int(px[3]),
                         "px_ignore": int(px[4])})
    args.out.mkdir(parents=True, exist_ok=True)
    cols = list(per_tile[0].keys())
    lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in per_tile]
    atomic_write_text(args.out / "composition_per_tile.csv", "\n".join(lines) + "\n")
    agg: dict[str, dict[str, int]] = {}
    for r in per_tile:
        a = agg.setdefault(r["event"], {"n_tiles": 0, "n_comp_damaged": 0, "n_comp_destroyed": 0, "n_comp_intact": 0})
        a["n_tiles"] += 1
        for k in ("n_comp_damaged", "n_comp_destroyed", "n_comp_intact"):
            a[k] += int(r[k])
    rows = [f"{ev},{HAZARD[ev]},{agg[ev]['n_tiles']},{agg[ev]['n_comp_damaged']},{agg[ev]['n_comp_destroyed']},components_1024"
            for ev in R_CORE if ev in agg]
    atomic_write_text(args.out / "composition.csv", "event,hazard,n_tiles,n_comp_damaged,n_comp_destroyed,source\n" + "\n".join(rows) + "\n")
    missing = [ev for ev in R_CORE if ev not in agg]
    meta = {"n_files": len(files), "events": sorted(agg), "missing_r_core": missing,
            "sha256_composition": file_sha256(args.out / "composition.csv"),
            "sha256_per_tile": file_sha256(args.out / "composition_per_tile.csv"),
            "note": "components counted per 1024 tile: buildings cut by tile edges count once per tile"}
    atomic_write_json(args.out / "composition_meta.json", meta)
    status = "OK" if not missing else "INCOMPLETE"
    return CliResult(status=status, details=meta, summary=[f"{len(files)} masks, {len(agg)} events, missing {missing}"])


if __name__ == "__main__":
    raise SystemExit(main())
