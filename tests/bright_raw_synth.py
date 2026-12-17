"""Synthetic tiles in the official BRIGHT layout (pre-event / post-event / target GeoTIFF-less TIFFs) for CPU tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile


def make_bright_raw(root: Path, events: dict[str, int], *, size: int = 96, seed: int = 0) -> list[str]:
    """Write ``events[name]`` tiles per event with random buildings of classes 1..3; returns all tile ids."""
    rng = np.random.default_rng(seed)
    for sub in ("pre-event", "post-event", "target"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    for ev, n in events.items():
        for k in range(n):
            tid = f"{ev}_{k:08d}"
            mask = np.zeros((size, size), np.uint8)
            for _ in range(int(rng.integers(3, 9))):
                y, x = rng.integers(0, size - 12, 2)
                h, w = rng.integers(4, 12, 2)
                mask[y:y + h, x:x + w] = int(rng.integers(1, 4))
            pre = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            pre[mask > 0] = (pre[mask > 0] // 2 + 100).astype(np.uint8)
            post = rng.integers(0, 256, (size, size), dtype=np.uint8)
            post[mask >= 2] = 255
            tifffile.imwrite(root / "pre-event" / f"{tid}_pre_disaster.tif", pre)
            tifffile.imwrite(root / "post-event" / f"{tid}_post_disaster.tif", post)
            tifffile.imwrite(root / "target" / f"{tid}_building_damage.tif", mask)
            ids.append(tid)
    return ids


def lock_dataset(root: Path, lists: dict[str, tuple[Path, str]], lock_path: Path) -> Path:
    """Write a ``DATASET_MANIFEST.json`` for ``root`` and a FROZEN dataset lock covering ``lists`` (name -> (path, role))."""
    from dmgcd.v2.manifest import build_lock, write_lock, write_manifest

    from dmgcd.v2.data import event_of

    tiles = sorted({p.name[: -len("_building_damage.tif")] for p in (root / "target").glob("*_building_damage.tif")})
    _, msha = write_manifest(root, source={"repo": "synthetic", "revision": "test"},
                             events={e: {"license": "synthetic"} for e in sorted({event_of(t) for t in tiles})},
                             tiles=[{"tile_id": t, "event": event_of(t)} for t in tiles], validation={"ok": True})
    write_lock(lock_path, build_lock(manifest_sha256=msha, lists=lists, folds_doc_sha256=None, prereg_sha256=None,
                                     note="synthetic test lock"))
    return lock_path
