"""Synthetic BRIGHT-like archives for offline tests (small GeoTIFFs in pre/post/target ZIPs)."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

SIZE = 64


@dataclass
class EventSpec:
    """Grid of ``ny x nx`` images of ``SIZE`` px with ``gap`` (in CRS units) between neighbours."""

    etype: str
    nx: int
    ny: int
    epsg: int = 32633
    origin: tuple[float, float] = (500000.0, 5000000.0)
    gsd: float = 1.0
    gap: float = 10.0


DEFAULT_EVENTS: dict[str, EventSpec] = {
    "alpha-quake": EventSpec("earthquake", 4, 4, origin=(500000.0, 5000000.0)),
    "beta-quake": EventSpec("earthquake", 3, 3, epsg=4326, origin=(10.0, 45.0), gsd=1e-5, gap=2e-4),
    "gamma-fire": EventSpec("wildfire", 3, 3, origin=(600000.0, 5100000.0)),
    "delta-quake": EventSpec("earthquake", 2, 2, origin=(700000.0, 5200000.0)),
    "eps-fire": EventSpec("wildfire", 2, 2, origin=(710000.0, 5200000.0)),
    "zeta-war": EventSpec("conflict", 2, 2, origin=(720000.0, 5200000.0)),
}


def geotiff_bytes(arr: np.ndarray, transform: tuple[float, ...], epsg: int, nodata: float | None = None) -> bytes:
    """Encode ``(C,H,W)`` as an in-memory GeoTIFF."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    c, h, w = arr.shape
    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff", height=h, width=w, count=c, dtype=arr.dtype, crs=rasterio.crs.CRS.from_epsg(epsg),
            transform=Affine(*transform[:6]), nodata=nodata,
        ) as ds:
            ds.write(arr)
        return mf.read()


def _mask(rng: np.random.Generator) -> np.ndarray:
    m = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for _ in range(int(rng.integers(1, 5))):
        y, x = rng.integers(0, SIZE - 8, size=2)
        h, w = rng.integers(3, 8, size=2)
        m[y : y + h, x : x + w] = rng.integers(1, 4)
    return m


def _pre(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    base = np.stack([xx * 3 + rng.integers(0, 60), yy * 3 + rng.integers(0, 60), (xx + yy) * 2 + rng.integers(0, 60)])
    return np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)


@dataclass
class SynthBright:
    """Paths and metadata of a generated dataset."""

    root: Path
    zip_dir: Path
    work_dir: Path
    tiles_dir: Path
    meta_dir: Path
    config_path: Path
    raw_ids: list[str] = field(default_factory=list)


def make_synth_bright(
    root: Path,
    events: dict[str, EventSpec] | None = None,
    *,
    seed: int = 0,
    config_overrides: dict[str, Any] | None = None,
    mutate: Callable[[str, str, dict[str, Any]], None] | None = None,
    extra_members: dict[str, list[tuple[str, bytes]]] | None = None,
) -> SynthBright:
    """Write ``pre-event.zip``/``post-event.zip`` (zip_dir) and ``target.zip`` (work_dir) plus a config.

    Args:
        mutate: hook ``(kind, raw_id, item)`` that may change ``item["arr"]``, ``item["transform"]``,
            ``item["epsg"]`` or set ``item["skip"] = True`` before encoding.
        extra_members: additional ``(name, bytes)`` per archive kind.
    """
    events = events or DEFAULT_EVENTS
    rng = np.random.default_rng(seed)
    zip_dir, work_dir = root / "zips", root / "work"
    zip_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    members: dict[str, list[tuple[str, bytes]]] = {"pre": [], "post": [], "target": []}
    dirs = {"pre": "pre-event", "post": "post-event", "target": "target"}
    suffix = {"pre": "pre_disaster", "post": "post_disaster", "target": "building_damage"}
    raw_ids: list[str] = []
    for ev, spec in events.items():
        k = 0
        for iy in range(spec.ny):
            for ix in range(spec.nx):
                k += 1
                idx = f"{k:08d}"
                raw_id = f"{ev}_{idx}"
                raw_ids.append(raw_id)
                step = SIZE * spec.gsd + spec.gap
                x0 = spec.origin[0] + ix * step
                y0 = spec.origin[1] - iy * step
                transform = (spec.gsd, 0.0, x0, 0.0, -spec.gsd, y0)
                arrays = {"pre": _pre(rng), "post": rng.integers(0, 256, (1, SIZE, SIZE), dtype=np.uint8), "target": _mask(rng)[None]}
                for kind in ("pre", "post", "target"):
                    item: dict[str, Any] = {"arr": arrays[kind], "transform": transform, "epsg": spec.epsg, "skip": False}
                    if mutate is not None:
                        mutate(kind, raw_id, item)
                    if item["skip"]:
                        continue
                    name = f"{dirs[kind]}/{ev}_{idx}_{suffix[kind]}.tif"
                    members[kind].append((name, geotiff_bytes(item["arr"], item["transform"], item["epsg"])))
    for kind, extra in (extra_members or {}).items():
        members[kind] += extra
    archive_paths = {"pre": zip_dir / "pre-event.zip", "post": zip_dir / "post-event.zip", "target": work_dir / "target.zip"}
    for kind, path in archive_paths.items():
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{dirs[kind]}/", b"")
            for name, data in members[kind]:
                zf.writestr(name, data)
    cfg: dict[str, Any] = {
        "hf_repo": "synthetic/BRIGHT",
        "hf_revision": "test",
        "work_dir": work_dir.as_posix(),
        "tiles_dir": (root / "tiles").as_posix(),
        "source_mode": "local",
        "local_zip_dir": zip_dir.as_posix(),
        "event_types": {ev: s.etype for ev, s in events.items()},
        "ood_test_events": [e for e in ("delta-quake", "eps-fire") if e in events],
        "restricted_events": [e for e in ("zeta-war",) if e in events],
        "ood_building_share": [0.0, 1.0],
        "spatial_block_m": 150.0,
        "buffer_m": 5.0,
        "tile_size": 32,
        "tile_stride": 32,
        "shard_target_gb": 0.0002,
        "disk_budget_gb": 15.0,
    }
    cfg.update(config_overrides or {})
    config_path = root / "data_bright_test.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return SynthBright(root, zip_dir, work_dir, root / "tiles", root / "meta", config_path, raw_ids)


def run_pipeline(sb: SynthBright, *, tiling: bool = True, workers: int = 1) -> None:
    """Inventory + splits (+ tiling) on a synthetic dataset, in-process."""
    from dmgcd.data.bright_source import load_bright_config
    from dmgcd.data.inventory import run_inventory
    from dmgcd.data.splits import run_splits
    from dmgcd.data.tiling import TilingRun

    cfg = load_bright_config(sb.config_path)
    run_inventory(cfg, sb.meta_dir, workers=workers)
    run_splits(cfg, sb.meta_dir / "manifest_raw.parquet", sb.meta_dir)
    if tiling:
        TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()


def kaggle_extract(tiles_dir: Path) -> int:
    """Mimic Kaggle dataset creation: every ``*.zip`` under ``tiles_dir`` becomes a same-stem directory.

    Returns:
        Number of archives extracted (and deleted).
    """
    n = 0
    for zpath in sorted(Path(tiles_dir).rglob("*.zip")):
        target = zpath.with_suffix("")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(target)
        zpath.unlink()
        n += 1
    return n


def gtiff_member_bytes(arr: np.ndarray) -> bytes:
    """Convenience: GeoTIFF bytes of ``arr`` with a dummy UTM grid (for extra/bad members)."""
    return geotiff_bytes(arr, (1.0, 0.0, 500000.0, 0.0, -1.0, 5000000.0), 32633)


def zip_bytes(entries: dict[str, bytes]) -> bytes:
    """In-memory ZIP with the given entries."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, d in entries.items():
            zf.writestr(n, d)
    return buf.getvalue()
