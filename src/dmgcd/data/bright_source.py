"""BRIGHT data configuration and access to archive members (remote stream or local ZIPs).

* :class:`BrightDataConfig` — schema of ``configs/data_bright.yaml`` (strict validation).
* :class:`BrightSource` — lists and reads members of ``pre``/``post``/``target`` archives:
  ``stream`` mode reads pre/post over HTTP Range (:func:`dmgcd.remote_zip.open_remote_zip`, nothing is
  unpacked to disk), ``local`` mode downloads the ZIPs to ``local_zip_dir`` first. ``target.zip``
  (48 MB) is ALWAYS downloaded to ``work_dir``.
* :func:`decode_geotiff` — GeoTIFF bytes -> :class:`Raster` (array + georeferencing) via
  ``rasterio.io.MemoryFile``; rasterio failures become :class:`DataIntegrityError` naming the member.
"""

from __future__ import annotations

import logging
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np

from dmgcd.config import load_yaml_config
from dmgcd.errors import ConfigMismatchError, DataIntegrityError, RemoteIOError

__all__ = [
    "KINDS",
    "DEFAULT_FILENAME_REGEX",
    "ZipNames",
    "QualityFlags",
    "IidRatios",
    "BrightDataConfig",
    "load_bright_config",
    "Raster",
    "decode_geotiff",
    "BrightSource",
]

log = logging.getLogger(__name__)

KINDS: dict[str, str] = {"pre": "pre_disaster", "post": "post_disaster", "target": "building_damage"}
DEFAULT_FILENAME_REGEX = (
    r"^(?:[^/]+/)?(?P<event>[a-z0-9_\-]+?)_(?P<idx>\d+)_(?P<kind>pre_disaster|post_disaster|building_damage)\.tif$"
)


@dataclass
class ZipNames:
    """Archive file names inside the HF dataset repo."""

    pre: str = "pre-event.zip"
    post: str = "post-event.zip"
    target: str = "target.zip"

    def get(self, kind: str) -> str:
        """Archive name for ``kind`` (``pre``/``post``/``target``)."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
        return str(getattr(self, kind))


@dataclass
class QualityFlags:
    """Thresholds of optical quality flags (flags only, nothing is excluded)."""

    low_contrast_std: float = 12.0
    max_zero_fraction: float = 0.5


@dataclass
class IidRatios:
    """Target proportions of the IID pool (by building components)."""

    train: float = 0.70
    val_iid: float = 0.15
    test_iid: float = 0.15

    def as_dict(self) -> dict[str, float]:
        """``{split: ratio}`` in the canonical order train, val_iid, test_iid."""
        return {"train": self.train, "val_iid": self.val_iid, "test_iid": self.test_iid}


@dataclass
class BrightDataConfig:
    """Schema of ``configs/data_bright.yaml``. Validation happens in ``__post_init__``.

    ``limit_events`` / ``max_pairs_per_event`` restrict TILING only; inventory and splits always cover
    the whole dataset (split validation needs the complete R-core).
    """

    hf_repo: str
    event_types: dict[str, str]
    ood_test_events: list[str]
    hf_revision: str = "main"
    zips: ZipNames = field(default_factory=ZipNames)
    work_dir: Path = Path("work/bright")
    tiles_dir: Path = Path("work/tiles")
    source_mode: Literal["stream", "local"] = "stream"
    local_zip_dir: Path | None = None
    filename_regex: str = DEFAULT_FILENAME_REGEX
    class_values: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    ignore_index: int = 255
    restricted_events: list[str] = field(default_factory=list)
    include_restricted: bool = False
    ood_building_share: tuple[float, float] = (0.10, 0.25)
    iid_ratios: IidRatios = field(default_factory=IidRatios)
    spatial_block_m: float = 2000.0
    overlap_merge_min_frac: float = 0.01
    buffer_m: float = 60.0
    split_seed: int = 0
    tile_size: int = 512
    tile_stride: int = 512
    min_valid_fraction: float = 0.5
    optical_codec: Literal["png", "jpeg95"] = "png"
    auto_codec_fallback: bool = True
    png_compression: int = 3
    shard_target_gb: float = 1.0
    disk_budget_gb: float = 15.0
    quality_flags: QualityFlags = field(default_factory=QualityFlags)
    limit_events: list[str] | None = None
    max_pairs_per_event: int | None = None
    stream_block_mb: int = 8
    stream_cache_mb: int = 512

    def __post_init__(self) -> None:
        problems: list[str] = []
        try:
            rx = re.compile(self.filename_regex)
            missing = {"event", "idx", "kind"} - set(rx.groupindex)
            if missing:
                problems.append(f"filename_regex lacks named groups {sorted(missing)}")
        except re.error as exc:
            problems.append(f"filename_regex does not compile: {exc}")
        ratios = self.iid_ratios.as_dict()
        if any(v <= 0 for v in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-6:
            problems.append(f"iid_ratios must be > 0 and sum to 1, got {ratios}")
        lo, hi = self.ood_building_share
        if not (0.0 <= lo <= hi <= 1.0):
            problems.append(f"ood_building_share must satisfy 0 <= lo <= hi <= 1, got {self.ood_building_share}")
        if self.ignore_index in self.class_values:
            problems.append(f"ignore_index {self.ignore_index} must not be a class value {self.class_values}")
        if any(not 0 <= v <= 254 for v in self.class_values) or not 0 <= self.ignore_index <= 255:
            problems.append("class_values must be in [0, 254] and ignore_index in [0, 255] (uint8 masks)")
        for name in ("tile_size", "tile_stride", "stream_block_mb", "stream_cache_mb"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} must be > 0, got {getattr(self, name)}")
        for name in ("spatial_block_m", "shard_target_gb", "disk_budget_gb"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} must be > 0, got {getattr(self, name)}")
        if self.buffer_m < 0:
            problems.append(f"buffer_m must be >= 0, got {self.buffer_m}")
        if not 0.0 <= self.overlap_merge_min_frac <= 1.0:
            problems.append(f"overlap_merge_min_frac must be in [0, 1], got {self.overlap_merge_min_frac}")
        if not 0.0 <= self.min_valid_fraction <= 1.0:
            problems.append(f"min_valid_fraction must be in [0, 1], got {self.min_valid_fraction}")
        if not 0 <= self.png_compression <= 9:
            problems.append(f"png_compression must be in [0, 9], got {self.png_compression}")
        if self.source_mode == "local" and self.local_zip_dir is None:
            problems.append("source_mode=local requires local_zip_dir")
        if self.max_pairs_per_event is not None and self.max_pairs_per_event <= 0:
            problems.append(f"max_pairs_per_event must be > 0 or null, got {self.max_pairs_per_event}")
        unknown = [e for e in (*self.ood_test_events, *self.restricted_events) if e not in self.event_types]
        if unknown:
            problems.append(f"events not in event_types: {unknown}")
        if self.limit_events is not None:
            bad = [e for e in self.limit_events if e not in self.event_types]
            if bad:
                problems.append(f"limit_events not in event_types: {bad}")
        if problems:
            raise ConfigMismatchError(
                "invalid BRIGHT data config: " + "; ".join(problems), context={"problems": problems}
            )

    @property
    def name_re(self) -> re.Pattern[str]:
        """Compiled ``filename_regex``."""
        return re.compile(self.filename_regex)

    def split_config_dict(self) -> dict[str, Any]:
        """The fields that determine the split (hashed into ``splits_bright.yaml``)."""
        return {
            "event_types": dict(sorted(self.event_types.items())),
            "ood_test_events": sorted(self.ood_test_events),
            "restricted_events": sorted(self.restricted_events),
            "ood_building_share": list(self.ood_building_share),
            "iid_ratios": self.iid_ratios.as_dict(),
            "spatial_block_m": self.spatial_block_m,
            "overlap_merge_min_frac": self.overlap_merge_min_frac,
            "buffer_m": self.buffer_m,
            "split_seed": self.split_seed,
            "class_values": list(self.class_values),
        }


def load_bright_config(path: Path) -> BrightDataConfig:
    """Load and validate a BRIGHT data config (supports ``base:`` inheritance).

    Raises:
        ConfigMismatchError: unknown key, wrong type or failed validation.
    """
    return load_yaml_config(Path(path), BrightDataConfig)


@dataclass
class Raster:
    """Decoded GeoTIFF: ``array`` is ``(count, H, W)``; ``transform`` is the affine ``(a, b, c, d, e, f)``."""

    array: np.ndarray
    transform: tuple[float, float, float, float, float, float]
    crs_epsg: int
    nodata: float | None
    count: int
    dtype: str
    height: int
    width: int
    bounds: tuple[float, float, float, float]


def decode_geotiff(data: bytes, name: str) -> Raster:
    """Decode GeoTIFF bytes (all bands) with ``rasterio.io.MemoryFile``.

    Raises:
        DataIntegrityError: rasterio cannot read it, the CRS is missing or has no EPSG code.
    """
    import rasterio
    from rasterio.io import MemoryFile

    try:
        with MemoryFile(data) as mf, mf.open() as ds:
            arr = ds.read()
            crs = ds.crs
            if crs is None:
                raise DataIntegrityError(f"{name}: GeoTIFF has no CRS", context={"member": name})
            epsg = crs.to_epsg()
            if epsg is None:
                raise DataIntegrityError(
                    f"{name}: CRS without EPSG code ({crs.to_wkt()[:120]}...)", context={"member": name}
                )
            t = ds.transform
            b = ds.bounds
            return Raster(
                array=arr,
                transform=(float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f)),
                crs_epsg=int(epsg),
                nodata=None if ds.nodata is None else float(ds.nodata),
                count=int(ds.count),
                dtype=str(ds.dtypes[0]),
                height=int(ds.height),
                width=int(ds.width),
                bounds=(float(b.left), float(b.bottom), float(b.right), float(b.top)),
            )
    except rasterio.errors.RasterioError as exc:
        raise DataIntegrityError(f"{name}: cannot decode GeoTIFF: {exc}", context={"member": name}) from exc


def _ensure_hf_file(cfg: BrightDataConfig, filename: str, directory: Path) -> Path:
    """Return ``directory/filename``, downloading it from the Hub when absent (free space checked)."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    from dmgcd.disk import require_free_gb

    target = Path(directory) / filename
    if target.is_file():
        log.info("using existing %s (%.3f GB)", target, target.stat().st_size / 1024**3)
        return target
    directory.mkdir(parents=True, exist_ok=True)
    try:
        info = HfApi().get_paths_info(cfg.hf_repo, [filename], repo_type="dataset", revision=cfg.hf_revision)
        size = int(getattr(info[0], "size", 0) or 0) if info else 0
    except (HfHubHTTPError, OSError) as exc:
        raise RemoteIOError(
            f"cannot query size of {cfg.hf_repo}/{filename}@{cfg.hf_revision}: {exc}",
            context={"repo": cfg.hf_repo, "file": filename},
        ) from exc
    require_free_gb(directory, size * 1.05 / 1024**3)
    log.info("downloading %s/%s@%s (%.3f GB) -> %s", cfg.hf_repo, filename, cfg.hf_revision, size / 1024**3, directory)
    try:
        path = hf_hub_download(
            cfg.hf_repo, filename, repo_type="dataset", revision=cfg.hf_revision, local_dir=str(directory)
        )
    except (HfHubHTTPError, OSError) as exc:
        raise RemoteIOError(
            f"download of {cfg.hf_repo}/{filename} failed: {exc}", context={"repo": cfg.hf_repo, "file": filename}
        ) from exc
    return Path(path)


class BrightSource:
    """Access to members of the three BRIGHT archives.

    Archives are opened lazily (``target`` from ``work_dir``, ``pre``/``post`` remotely or from
    ``local_zip_dir``). Not thread-safe; one instance per process.

    Args:
        cfg: data configuration.
        session: optional ``requests.Session`` for HTTP Range access.
    """

    def __init__(self, cfg: BrightDataConfig, *, session: Any = None) -> None:
        self.cfg = cfg
        self._session = session
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._infos: dict[str, dict[str, zipfile.ZipInfo]] = {}

    # ------------------------------------------------------------ archives
    def target_path(self) -> Path:
        """Local path of ``target.zip`` (downloaded to ``work_dir`` on first use)."""
        return _ensure_hf_file(self.cfg, self.cfg.zips.target, Path(self.cfg.work_dir))

    def _open(self, kind: str) -> zipfile.ZipFile:
        if kind in self._zips:
            return self._zips[kind]
        name = self.cfg.zips.get(kind)
        if kind == "target":
            path = self.target_path()
            zf = self._open_local(path)
        elif self.cfg.source_mode == "local":
            assert self.cfg.local_zip_dir is not None
            zf = self._open_local(_ensure_hf_file(self.cfg, name, Path(self.cfg.local_zip_dir)))
        else:
            from huggingface_hub import hf_hub_url

            from dmgcd.remote_zip import open_remote_zip

            url = hf_hub_url(self.cfg.hf_repo, name, repo_type="dataset", revision=self.cfg.hf_revision)
            kwargs: dict[str, Any] = {
                "block_size": self.cfg.stream_block_mb * 1024 * 1024,
                "cache_mb": self.cfg.stream_cache_mb,
            }
            if self._session is not None:
                kwargs["session"] = self._session
            zf = open_remote_zip(url, **kwargs)
        self._zips[kind] = zf
        self._infos[kind] = {zi.filename: zi for zi in zf.infolist() if not zi.is_dir()}
        return zf

    @staticmethod
    def _open_local(path: Path) -> zipfile.ZipFile:
        try:
            return zipfile.ZipFile(path, "r")
        except zipfile.BadZipFile as exc:
            raise DataIntegrityError(f"not a valid ZIP archive: {path}: {exc}", context={"path": str(path)}) from exc

    # --------------------------------------------------------------- API
    def member_names(self, kind: str) -> list[str]:
        """Names of all file members (directories skipped) of archive ``kind``, in central-directory order."""
        self._open(kind)
        return list(self._infos[kind])

    def member_info(self, kind: str, name: str) -> zipfile.ZipInfo:
        """``ZipInfo`` of ``name`` in archive ``kind``.

        Raises:
            DataIntegrityError: no such member.
        """
        self._open(kind)
        info = self._infos[kind].get(name)
        if info is None:
            raise DataIntegrityError(
                f"member {name!r} not found in {self.cfg.zips.get(kind)}", context={"kind": kind, "member": name}
            )
        return info

    def read_member(self, kind: str, name: str) -> bytes:
        """Read and decompress one member (CRC verified by ``zipfile``).

        Raises:
            DataIntegrityError: missing member, bad CRC or corrupt compressed data.
            RemoteIOError: HTTP failure after retries (stream mode).
        """
        zf = self._open(kind)
        info = self.member_info(kind, name)
        try:
            return zf.read(info)
        except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
            raise DataIntegrityError(
                f"corrupt member {name!r} in {self.cfg.zips.get(kind)}: {exc}", context={"kind": kind, "member": name}
            ) from exc

    def offset_order(self, kind: str, names: list[str]) -> list[str]:
        """Return ``names`` sorted by their local-header offset in archive ``kind`` (sequential reads)."""
        return sorted(names, key=lambda n: self.member_info(kind, n).header_offset)

    def iter_members_offset_order(self, kind: str, names: list[str]) -> Iterator[tuple[str, bytes]]:
        """Yield ``(name, bytes)`` for ``names`` in archive-offset order."""
        for name in self.offset_order(kind, names):
            yield name, self.read_member(kind, name)

    def traffic(self) -> dict[str, dict[str, int]]:
        """HTTP transfer statistics of remotely opened archives (empty for local ones)."""
        out: dict[str, dict[str, int]] = {}
        for kind, zf in self._zips.items():
            http = getattr(zf, "http", None)
            if http is not None:
                out[kind] = {"bytes": int(http.bytes_downloaded), "requests": int(http.requests_made)}
        return out

    def close(self) -> None:
        """Close all opened archives (idempotent)."""
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()
        self._infos.clear()

    def __enter__(self) -> "BrightSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
