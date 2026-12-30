"""Deterministic dataset manifest and dataset lock of DMGCD 2.0 (P02-2, P02-3).

``DATASET_MANIFEST.json`` lists every file of a prepared dataset root (official BRIGHT layout, original GeoTIFF bytes)
with its sha256 and size, plus the source (repository, revision, archive members), per-event licences, per-tile
metadata (CRS, pixel size, bounds, class pixel counts, GT components) and validation results. Ordering is canonical
(sorted paths, sorted keys) so the same data always produces the same manifest bytes and sha256; volatile facts
(times, host) are kept out of the manifest and go to the preparation report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from dmgcd.io_utils import atomic_write_text, sha256_file

__all__ = ["MANIFEST_SCHEMA", "LOCK_SCHEMA", "canonical_json", "file_entries", "write_manifest", "build_lock", "write_lock"]

MANIFEST_SCHEMA = "dmgcd.dataset_manifest_v2/1"
LOCK_SCHEMA = "dmgcd.dataset_lock_v2/1"
_KIND_DIRS = {"pre-event": "pre", "post-event": "post", "target": "mask"}


def canonical_json(obj: Any) -> str:
    """JSON with sorted keys, fixed separators and a trailing newline (byte-stable)."""
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def file_entries(root: Path) -> list[dict[str, Any]]:
    """``[{path, kind, tile_id, event, bytes, sha256}]`` for every ``*.tif`` under the three layout folders, sorted by path."""
    from dmgcd.v2.data import event_of

    from dmgcd.v2.packed import list_files, sha256 as packed_sha256

    out: list[dict[str, Any]] = []
    for sub, kind in sorted(_KIND_DIRS.items()):
        suffix = {"pre": "_pre_disaster.tif", "post": "_post_disaster.tif", "mask": "_building_damage.tif"}[kind]
        for name, size in list_files(Path(root), sub):  # loose files or ZIP pack members: same entries either way
            tid = name[: -len(suffix)] if name.endswith(suffix) else Path(name).stem
            out.append({"path": f"{sub}/{name}", "kind": kind, "tile_id": tid, "event": event_of(tid),
                        "bytes": size, "sha256": packed_sha256(Path(root), f"{sub}/{name}")})
    return sorted(out, key=lambda e: e["path"])


def write_manifest(root: Path, *, source: Mapping[str, Any], events: Mapping[str, Any], tiles: Sequence[Mapping[str, Any]],
                   validation: Mapping[str, Any]) -> tuple[Path, str]:
    """Write ``root/DATASET_MANIFEST.json``; returns ``(path, sha256)``."""
    files = file_entries(root)
    doc = {"schema": MANIFEST_SCHEMA, "source": dict(source), "events": dict(events),
           "tiles": sorted((dict(t) for t in tiles), key=lambda t: t["tile_id"]), "files": files,
           "totals": {"n_files": len(files), "bytes": sum(f["bytes"] for f in files), "n_tiles": len(tiles),
                      "n_events": len(events)},
           "validation": dict(validation)}
    path = Path(root) / "DATASET_MANIFEST.json"
    atomic_write_text(path, canonical_json(doc))
    return path, sha256_file(path)


def build_lock(*, manifest_sha256: str, lists: Mapping[str, tuple[Path, str]], folds_doc_sha256: str | None,
               prereg_sha256: str | None, note: str = "") -> dict[str, Any]:
    """Lock document: ``lists`` maps a name (``fold_T``) to ``(path, role)`` with role in train | selection | decision."""
    entries: dict[str, Any] = {}
    for name, (path, role) in sorted(lists.items()):
        if role not in ("train", "selection", "decision"):
            raise ValueError(f"role must be train, selection or decision, got {role!r}")
        entries[sha256_file(Path(path))] = {"name": name, "role": role, "file": Path(path).name}
    return {"schema": LOCK_SCHEMA, "status": "FROZEN", "dataset_manifest_sha256": manifest_sha256, "lists": entries,
            "folds_sha256": folds_doc_sha256, "fold_prereg_sha256": prereg_sha256, "note": note}


def write_lock(path: Path, lock: Mapping[str, Any]) -> str:
    """Write the lock canonically; returns its sha256."""
    atomic_write_text(Path(path), canonical_json(dict(lock)))
    return sha256_file(Path(path))
