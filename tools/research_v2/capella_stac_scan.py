"""List Capella Open Data "disaster response" GEO items in date windows, with bbox and centre (metadata only).

``python tools/research_v2/capella_stac_scan.py --out <dir> [--window 2025-01-07:2025-01-19 ...]``

Reads the public STAC collection JSON and the item JSONs (a few KB each); never downloads imagery. Writes
``capella_geo_items.json``. Network access to capella-open-data.s3.us-west-2.amazonaws.com is required (test marker
``network``). Licence of the data: CC BY 4.0 (Capella Open Data).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from dmgcd.errors import CliResult, RemoteIOError, cli_entry
from dmgcd.io_utils import atomic_write_json

COLLECTION = ("https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-use-case/"
              "capella-open-data-disaster-response/collection.json")
DEFAULT_WINDOWS = ("2025-01-07:2025-01-19", "2025-03-28:2025-04-15", "2025-07-04:2025-07-16",
                   "2025-10-28:2025-11-05", "2026-06-24:2026-07-05")


def _get(url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r)
    except OSError as exc:
        raise RemoteIOError(f"cannot read {url}: {exc}", context={"url": url}) from exc


def _in_windows(stamp: str, windows: list[tuple[str, str]]) -> bool:
    d = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    return any(a <= d <= b for a, b in windows)


@cli_entry("out", command="capella_stac_scan")
def main(argv: list[str] | None = None) -> CliResult:
    """Scan the collection and write the GEO items found in the windows."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", action="append", default=None, help="YYYY-MM-DD:YYYY-MM-DD, repeatable")
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    windows = [tuple(w.split(":")) for w in (a.window or DEFAULT_WINDOWS)]
    coll = _get(COLLECTION)
    items = [l["href"] for l in coll.get("links", []) if l.get("rel") == "item" and "_GEO_" in l["href"]]
    out = []
    for href in items:
        m = re.search(r"_(\d{14})_", href)
        if not m or not _in_windows(m.group(1), windows):
            continue
        d = _get(urllib.parse.urljoin(COLLECTION, href))
        b = d.get("bbox")
        p = d.get("properties", {})
        out.append({"id": d.get("id"), "datetime": p.get("datetime"), "bbox": b, "gsd": p.get("gsd") or p.get("sar:resolution_range"),
                    "instrument_mode": p.get("sar:instrument_mode"),
                    "center_lon_lat": [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] if b else None})
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(a.out / "capella_geo_items.json", {"collection": COLLECTION, "windows": windows, "items": out})
    return CliResult(status="OK", details={"n_items": len(out)}, summary=[f"{len(out)} GEO items in {len(windows)} windows"])


if __name__ == "__main__":
    raise SystemExit(main())
