"""Streaming tiling of BRIGHT pre/post/target into uncompressed ZIP shards per split.

``python -m dmgcd.data.tiling --config ... --meta <meta> --out <tiles_dir> [--resume] [--time-budget-h H] [--raw-ids <file>]``

1. Tiles splits train, val_iid, test_iid, ood_test (+ ood_ext into ``<out>/restricted/`` with its own
   manifest when ``include_restricted``); ``discard`` is skipped. ``limit_events`` / ``max_pairs_per_event``
   restrict the work (mini-runs). ``--raw-ids <file>`` (one raw id per line) tiles exactly those images whatever
   their split, ``discard`` included (they keep their split label, shards under ``<out>/discard/``); used to add
   the images of the dmgcd buffer zone as a supplementary tile set without touching the main one.
2. Pre members are read in archive-offset order (sequential HTTP ranges, prefetched by one background
   thread); posts come from a bounded buffer (256) filled in post-offset order, misses are read directly.
3. Per pair: decode; shapes and CRS of pre/post/target must be equal and the image corners of pre/post
   must lie within ``MAX_CORNER_SHIFT_PX`` (0.1 px) of the target's (see :func:`grids_match` for why this
   replaces the plan's relative 1e-6 tolerance), otherwise the pair is excluded with reason
   ``grid_mismatch`` (``excluded.csv``); > 1 % excluded -> DataIntegrityError. The measured shifts are
   stored per tile (``grid_shift_pre_px``, ``grid_shift_post_px``) and their maxima per event in the report.
4. :func:`normalize_optical` / :func:`normalize_sar`; :func:`optical_quality` flags in the manifest.
5. Padding to a multiple of ``tile_size`` (images reflect, mask ``ignore_index``); tiles with
   ``valid_fraction < min_valid_fraction`` are skipped.
6. Pre PNG (or JPEG q95 4:4:4), post PNG, mask PNG -> shards ``<split>/tiles_<k>.zip``.
7. Disk guard: after 100 pairs the total size is estimated; above ``disk_budget_gb`` the run restarts
   once with ``jpeg95`` (if ``auto_codec_fallback`` and codec png), otherwise DiskBudgetError (exit 5).
8. Resume: ``tiling_progress.jsonl`` gets one record per raw image when its shard is finalised (shards
   rotate at ``shard_target_gb`` or after ``SHARD_MAX_OPEN_S`` seconds, whichever comes first);
   ``--resume`` skips those, deletes unfinished ``.tmp`` shards and unreferenced shards.
9. Normalisation statistics from TRAIN tiles only (Welford, <= 2000 tiles sampled with ``split_seed``).
10. ``manifest_tiles.parquet``, ``stats.json``, ``tiling_report.json`` (status COMPLETED | PARTIAL).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from dmgcd.config import config_hash
from dmgcd.data.bright_source import BrightDataConfig, BrightSource, Raster, decode_geotiff, load_bright_config
from dmgcd.data.codecs import OPTICAL_EXT, decode_gray, decode_optical, encode_optical, encode_png_gray
from dmgcd.data.geo import bounds_to_metric, tile_bounds
from dmgcd.data.preprocess import normalize_optical, normalize_sar, optical_quality
from dmgcd.data.shards import ShardReader, ShardRecord, ShardWriter
from dmgcd.data.tables import atomic_write_csv, atomic_write_parquet, read_parquet
from dmgcd.disk import dir_size_gb, require_free_gb
from dmgcd.errors import CliResult, DataIntegrityError, DiskBudgetError, ResumeError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.logging_utils import JsonlWriter, read_jsonl, setup_logging
from dmgcd.platform_utils import register_shutdown_handlers, shutdown_requested

__all__ = [
    "TILED_SPLITS",
    "DISCARD_DIR",
    "RESTRICTED_DIR",
    "POST_BUFFER_PAIRS",
    "ESTIMATE_AFTER_PAIRS",
    "MAX_GRID_MISMATCH_FRAC",
    "MAX_CORNER_SHIFT_PX",
    "STATS_MAX_TILES",
    "PairJob",
    "select_jobs",
    "read_raw_ids",
    "corner_shift_px",
    "grids_match",
    "pad_to_multiple",
    "tile_pair",
    "PostMatcher",
    "WelfordStats",
    "compute_stats",
    "TilingRun",
    "main",
]

log = logging.getLogger(__name__)

TILED_SPLITS = ("train", "val_iid", "test_iid", "ood_test")
DISCARD_DIR = "discard"
RESTRICTED_DIR = "restricted"
POST_BUFFER_PAIRS = 256
ESTIMATE_AFTER_PAIRS = 100
MAX_GRID_MISMATCH_FRAC = 0.01
MAX_CORNER_SHIFT_PX = 0.1
STATS_MAX_TILES = 2000
PREFETCH = 4
PROGRESS_EVERY = 200
SHARD_MAX_OPEN_S = 600.0  # resume points at most 10 min apart (AGENTS.md: checkpoint every <= 15 min)
_ARTIFACTS = ("tiling_progress.jsonl", "tiling_state.json", "manifest_tiles.parquet", "stats.json", "tiling_report.json", "excluded.csv")


@dataclass
class PairJob:
    """One raw image triplet to tile."""

    raw_id: str
    event: str
    event_type: str
    split: str
    member_pre: str
    member_post: str
    member_target: str
    metric_epsg: int


def read_raw_ids(path: Path) -> list[str]:
    """Raw ids of a ``--raw-ids`` file: one per line, blank lines ignored, duplicates rejected.

    Raises:
        DataIntegrityError: the file is empty or lists an id twice.
    """
    ids = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise DataIntegrityError(f"{path}: no raw ids", context={"path": str(path)})
    dup = sorted({r for r in ids if ids.count(r) > 1})
    if dup:
        raise DataIntegrityError(f"{path}: duplicate raw ids {dup[:20]}", context={"path": str(path), "duplicates": dup[:20]})
    return ids


def select_jobs(manifest: pd.DataFrame, splits: pd.DataFrame, cfg: BrightDataConfig, raw_ids: list[str] | None = None) -> list[PairJob]:
    """Pairs to tile (sorted by event, raw_id), honouring split selection, ``limit_events`` and ``max_pairs_per_event``.

    Args:
        raw_ids: tile exactly these raw ids, whatever their split (``discard`` and restricted included);
            the split selection, ``limit_events`` and ``max_pairs_per_event`` are then not applied.

    Raises:
        DataIntegrityError: raw ids of the manifest and the split table differ, or ``raw_ids`` names unknown ids.
    """
    a, b = set(manifest["raw_id"]), set(splits["raw_id"])
    if a != b:
        diff = sorted(a ^ b)
        raise DataIntegrityError(
            f"manifest_raw and splits.parquet disagree on {len(diff)} raw_id(s), e.g. {diff[:20]}",
            context={"examples": diff[:20]},
        )
    df = manifest.merge(splits[["raw_id", "split"]], on="raw_id", how="inner")
    if raw_ids is not None:
        unknown = sorted(set(raw_ids) - a)
        if unknown:
            raise DataIntegrityError(
                f"{len(unknown)} requested raw_id(s) not in manifest_raw, e.g. {unknown[:20]}", context={"examples": unknown[:20]}
            )
        df = df[df["raw_id"].isin(set(raw_ids))].sort_values(["event", "raw_id"])
    else:
        wanted = set(TILED_SPLITS) | ({"ood_ext"} if cfg.include_restricted else set())
        df = df[df["split"].isin(wanted)]
        if cfg.limit_events is not None:
            df = df[df["event"].isin(cfg.limit_events)]
        df = df.sort_values(["event", "raw_id"])
        if cfg.max_pairs_per_event is not None:
            df = df.groupby("event", sort=True).head(cfg.max_pairs_per_event)
    return [
        PairJob(
            raw_id=r.raw_id,
            event=r.event,
            event_type=r.event_type,
            split=r.split,
            member_pre=r.member_pre,
            member_post=r.member_post,
            member_target=r.member_target,
            metric_epsg=int(r.metric_epsg),
        )
        for r in df.itertuples(index=False)
    ]


def _corners(transform: tuple[float, ...], height: int, width: int) -> np.ndarray:
    a, b, c, d, e, f = (float(v) for v in transform[:6])
    cols = np.array([0.0, width, 0.0, width])
    rows = np.array([0.0, 0.0, height, height])
    return np.stack([c + cols * a + rows * b, f + cols * d + rows * e], axis=1)


def corner_shift_px(raster: Raster, ref: Raster) -> float:
    """Largest distance between the four image corners of ``raster`` and ``ref``, in pixels of ``ref``.

    Corners are taken at the same pixel indices (0/W, 0/H) of both grids, so the value captures origin
    offsets AND pixel-size differences accumulated over the whole image (rotation terms included).

    Returns:
        Shift in ``ref`` pixels (``inf`` for a degenerate ``ref`` transform).
    """
    a, b, _, d, e, _ = (float(v) for v in ref.transform[:6])
    px = min(float(np.hypot(a, d)), float(np.hypot(b, e)))
    if not np.isfinite(px) or px <= 0.0:
        return float("inf")
    disp = _corners(raster.transform, ref.height, ref.width) - _corners(ref.transform, ref.height, ref.width)
    return float(np.hypot(disp[:, 0], disp[:, 1]).max() / px)


def grids_match(pre: Raster, post: Raster, target: Raster, max_shift_px: float = MAX_CORNER_SHIFT_PX) -> str | None:
    """Return ``None`` when pre/post/target share shape and CRS and their corners agree within ``max_shift_px``.

    Deliberate deviation from the plan's "relative tolerance 1e-6" (decided 2026-11-27): BRIGHT's
    hawaii-wildfire post rasters (EPSG:3857) store a pixel size of 0.3768683 m vs 0.3768600 m in pre/target
    with an identical origin, i.e. a relative difference of 2.2e-5 but only 0.02 px (8.5 mm) at the far
    corner of a 1024 px image. A relative test rejected all 65 hawaii pairs (the only training wildfire
    event); the corner test accepts sub-pixel metadata rounding and still rejects real misregistration.
    """
    if not (pre.height == post.height == target.height and pre.width == post.width == target.width):
        return f"shape pre {pre.height}x{pre.width} post {post.height}x{post.width} target {target.height}x{target.width}"
    if not (pre.crs_epsg == post.crs_epsg == target.crs_epsg):
        return f"crs pre {pre.crs_epsg} post {post.crs_epsg} target {target.crs_epsg}"
    for label, r in (("pre", pre), ("post", post)):
        shift = corner_shift_px(r, target)
        if not shift < max_shift_px:
            return (
                f"corner shift {label} vs target {shift:.4f} px >= {max_shift_px} px "
                f"({label} transform {tuple(round(v, 9) for v in r.transform)}, target {tuple(round(v, 9) for v in target.transform)})"
            )
    return None


def pad_to_multiple(arr: np.ndarray, multiple: int, *, mode: str, value: int = 0) -> np.ndarray:
    """Pad the last two axes of ``arr`` (bottom/right) to a multiple of ``multiple``.

    Args:
        mode: ``"reflect"`` (images) or ``"constant"`` (masks, filled with ``value``).
    """
    h, w = arr.shape[-2:]
    ph = (-h) % multiple
    pw = (-w) % multiple
    if ph == 0 and pw == 0:
        return arr
    pad = [(0, 0)] * (arr.ndim - 2) + [(0, ph), (0, pw)]
    if mode == "reflect":
        if ph >= h or pw >= w:
            return np.pad(arr, pad, mode="symmetric")
        return np.pad(arr, pad, mode="reflect")
    return np.pad(arr, pad, mode="constant", constant_values=value)


@dataclass
class TileArrays:
    """One tile before encoding."""

    row: int
    col: int
    pre: np.ndarray
    post: np.ndarray
    mask: np.ndarray
    valid_fraction: float


def tile_pair(pre: np.ndarray, post: np.ndarray, mask: np.ndarray, cfg: BrightDataConfig) -> list[TileArrays]:
    """Cut padded ``pre (3,H,W)``, ``post (1,H,W)``, ``mask (H,W)`` into tiles; drop low-valid tiles.

    Tile row/col indices are tile-grid indices (``r = y0 // stride``).
    """
    ts, st = cfg.tile_size, cfg.tile_stride
    pre_p = pad_to_multiple(pre, ts, mode="reflect")
    post_p = pad_to_multiple(post, ts, mode="reflect")
    mask_p = pad_to_multiple(mask, ts, mode="constant", value=cfg.ignore_index)
    hp, wp = mask_p.shape
    out: list[TileArrays] = []
    for y0 in range(0, hp - ts + 1, st):
        for x0 in range(0, wp - ts + 1, st):
            m = mask_p[y0 : y0 + ts, x0 : x0 + ts]
            vf = float((m != cfg.ignore_index).mean())
            if vf < cfg.min_valid_fraction:
                continue
            out.append(
                TileArrays(
                    row=y0 // st,
                    col=x0 // st,
                    pre=np.ascontiguousarray(pre_p[:, y0 : y0 + ts, x0 : x0 + ts]),
                    post=np.ascontiguousarray(post_p[:, y0 : y0 + ts, x0 : x0 + ts]),
                    mask=np.ascontiguousarray(m),
                    valid_fraction=vf,
                )
            )
    return out


class PostMatcher:
    """Bounded look-ahead buffer that serves post members in the order pre members are processed.

    Posts are read sequentially in post-archive offset order into a buffer of at most ``capacity``
    members; a request not found within the buffer is read directly (counted in ``direct_reads``).
    """

    def __init__(self, read: Callable[[str], bytes], order: list[str], capacity: int = POST_BUFFER_PAIRS) -> None:
        self._read = read
        self._order = order
        self._next = 0
        self._buf: dict[str, bytes] = {}
        self._consumed: set[str] = set()
        self.capacity = capacity
        self.direct_reads = 0
        self.buffered_hits = 0

    def get(self, name: str) -> bytes:
        """Return the bytes of post member ``name`` (each name may be requested once)."""
        if name in self._buf:
            self.buffered_hits += 1
            self._consumed.add(name)
            return self._buf.pop(name)
        while len(self._buf) < self.capacity and self._next < len(self._order):
            n = self._order[self._next]
            self._next += 1
            if n in self._consumed:
                continue
            data = self._read(n)
            if n == name:
                self.buffered_hits += 1
                self._consumed.add(n)
                return data
            self._buf[n] = data
        self.direct_reads += 1
        self._consumed.add(name)
        return self._read(name)


class WelfordStats:
    """Per-channel running mean/variance (Chan et al. parallel merge of batch statistics)."""

    def __init__(self, channels: int) -> None:
        self.n = 0
        self.mean = np.zeros(channels, dtype=np.float64)
        self.m2 = np.zeros(channels, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        """Merge ``values`` of shape ``(C, N)``."""
        nb = values.shape[1]
        if nb == 0:
            return
        v = values.astype(np.float64)
        mb = v.mean(axis=1)
        m2b = ((v - mb[:, None]) ** 2).sum(axis=1)
        n = self.n + nb
        delta = mb - self.mean
        self.mean = self.mean + delta * nb / n
        self.m2 = self.m2 + m2b + delta**2 * self.n * nb / n
        self.n = n

    def result(self) -> dict[str, Any]:
        """``{"mean": [...], "std": [...], "n_pixels": n}`` (population std)."""
        std = np.sqrt(self.m2 / self.n) if self.n else np.zeros_like(self.m2)
        return {"mean": self.mean.tolist(), "std": std.tolist(), "n_pixels": int(self.n)}


def compute_stats(tiles: pd.DataFrame, root: Path, seed: int, ignore_index: int, max_tiles: int = STATS_MAX_TILES) -> dict[str, Any]:
    """Optical (3) and SAR (1) mean/std over valid pixels of <= ``max_tiles`` TRAIN tiles (uint8 scale)."""
    train = tiles[tiles["split"] == "train"].sort_values("tile_id").reset_index(drop=True)
    if len(train) > max_tiles:
        pick = np.sort(np.random.default_rng(seed).choice(len(train), size=max_tiles, replace=False))
        train = train.iloc[pick]
    opt, sar = WelfordStats(3), WelfordStats(1)
    reader = ShardReader(root)
    try:
        for r in train.itertuples(index=False):
            pre = decode_optical(reader.read(r.shard_pre, r.member_pre), r.member_pre)
            post = decode_gray(reader.read(r.shard_post, r.member_post), r.member_post)
            mask = decode_gray(reader.read(r.shard_mask, r.member_mask), r.member_mask)
            valid = mask != ignore_index
            opt.update(pre[:, valid])
            sar.update(post[None][:, valid])
    finally:
        reader.close_all()
    return {
        "scale": "uint8 [0, 255]",
        "source_split": "train",
        "seed": seed,
        "n_tiles": int(len(train)),
        "optical": opt.result(),
        "sar": sar.result(),
    }


class _CodecFallback(Exception):
    """Internal signal: restart the run with jpeg95."""

    def __init__(self, estimate_gb: float) -> None:
        super().__init__(f"estimated {estimate_gb:.2f} GB")
        self.estimate_gb = estimate_gb


class _Stop(Exception):
    """Internal signal: stop early (shutdown request or time budget)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class _State:
    codec: str
    config_hash: str
    splits_sha256: str
    fallback: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


def _md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


class TilingRun:
    """One tiling invocation (see the module docstring).

    Args:
        cfg: data configuration.
        meta_dir: directory with ``manifest_raw.parquet`` and ``splits.parquet``.
        out_dir: tiles directory.
        resume: continue from ``tiling_progress.jsonl``.
        time_budget_h: stop cleanly (status PARTIAL) after this many hours; ``None`` = unlimited.
        raw_ids: tile exactly these raw ids (see :func:`select_jobs`); ``None`` = the configured selection.
        source_factory: builds the :class:`BrightSource` (tests inject sessions here).
    """

    def __init__(
        self,
        cfg: BrightDataConfig,
        meta_dir: Path,
        out_dir: Path,
        *,
        resume: bool = False,
        time_budget_h: float | None = None,
        raw_ids: list[str] | None = None,
        source_factory: Callable[[BrightDataConfig], BrightSource] = BrightSource,
    ) -> None:
        self.cfg = cfg
        self.meta_dir = Path(meta_dir)
        self.out = Path(out_dir)
        self.resume = resume
        self.deadline = None if time_budget_h is None else time.monotonic() + time_budget_h * 3600.0
        self.source_factory = source_factory
        self.manifest = read_parquet(self.meta_dir / "manifest_raw.parquet")
        self.splits_path = self.meta_dir / "splits.parquet"
        self.splits = read_parquet(self.splits_path)
        self.raw_ids = None if raw_ids is None else sorted(raw_ids)
        self.jobs = select_jobs(self.manifest, self.splits, cfg, self.raw_ids)
        self.t0 = time.monotonic()

    # ------------------------------------------------------------------ config/state
    def _tiling_hash(self) -> str:
        c = self.cfg
        selection: dict[str, Any] = {} if self.raw_ids is None else {"raw_ids": self.raw_ids}
        return config_hash(
            {
                **selection,
                "hf_repo": c.hf_repo,
                "hf_revision": c.hf_revision,
                "tile_size": c.tile_size,
                "tile_stride": c.tile_stride,
                "min_valid_fraction": c.min_valid_fraction,
                "png_compression": c.png_compression,
                "class_values": c.class_values,
                "ignore_index": c.ignore_index,
                "include_restricted": c.include_restricted,
                "limit_events": c.limit_events,
                "max_pairs_per_event": c.max_pairs_per_event,
                "quality_flags": [c.quality_flags.low_contrast_std, c.quality_flags.max_zero_fraction],
            }
        )

    def _split_dir(self, split: str) -> Path:
        return self.out / RESTRICTED_DIR / split if split == "ood_ext" else self.out / split

    def _all_split_dirs(self) -> list[Path]:
        return [self.out / s for s in TILED_SPLITS] + [self.out / DISCARD_DIR, self.out / RESTRICTED_DIR]

    def _clean_outputs(self) -> None:
        for d in self._all_split_dirs():
            if d.exists():
                shutil.rmtree(d)
        for name in _ARTIFACTS:
            p = self.out / name
            if p.exists():
                p.unlink()

    def _load_state(self) -> tuple[_State, dict[str, dict[str, Any]]]:
        """Return the state and the progress records keyed by raw_id (fresh state when not resuming)."""
        state_path = self.out / "tiling_state.json"
        progress_path = self.out / "tiling_progress.jsonl"
        fresh = _State(codec=self.cfg.optical_codec, config_hash=self._tiling_hash(), splits_sha256=sha256_file(self.splits_path))
        if not self.resume:
            if progress_path.exists() or state_path.exists():
                raise ResumeError(
                    f"{self.out} already contains tiling outputs; pass --resume to continue or delete them",
                    context={"out": str(self.out)},
                )
            return fresh, {}
        if not state_path.exists():
            log.info("--resume: no previous state in %s, starting fresh", self.out)
            self._clean_outputs()
            return fresh, {}
        import json

        raw = json.loads(state_path.read_text(encoding="utf-8"))
        state = _State(**raw)
        if state.config_hash != fresh.config_hash or state.splits_sha256 != fresh.splits_sha256:
            raise ResumeError(
                "tiling config or splits changed since the interrupted run; delete the outputs to start over",
                context={"old": [state.config_hash, state.splits_sha256], "new": [fresh.config_hash, fresh.splits_sha256]},
            )
        progress: dict[str, dict[str, Any]] = {}
        if progress_path.exists():
            for rec in read_jsonl(progress_path):
                progress[rec["raw_id"]] = rec
        referenced = {t["shard_pre"] for rec in progress.values() for t in rec.get("tiles", [])}
        for d in self._all_split_dirs():
            if not d.exists():
                continue
            for p in d.rglob("*.zip.tmp"):
                p.unlink()
                log.warning("--resume: removed unfinished shard %s", p)
            for p in d.rglob("*.zip"):
                sid = p.relative_to(self.out).as_posix()
                if sid not in referenced:
                    p.unlink()
                    log.warning("--resume: removed shard %s not referenced by tiling_progress.jsonl", p)
        log.info("--resume: %d raw image(s) already done, codec %s", len(progress), state.codec)
        return state, progress

    def _save_state(self, state: _State) -> None:
        atomic_write_json(self.out / "tiling_state.json", state.__dict__)

    # ------------------------------------------------------------------ per pair
    def _process(self, job: PairJob, pre_b: bytes, post_b: bytes, tgt_b: bytes, codec: str) -> tuple[list[tuple[str, bytes]], list[dict[str, Any]], dict[str, Any] | None]:
        """Decode, check, normalise, tile and encode one pair.

        Returns:
            ``(members, tile_rows, excluded_row_or_None)``.
        """
        from scipy import ndimage

        pre = decode_geotiff(pre_b, job.member_pre)
        post = decode_geotiff(post_b, job.member_post)
        tgt = decode_geotiff(tgt_b, job.member_target)
        problem = grids_match(pre, post, tgt)
        if problem is not None:
            return [], [], {"raw_id": job.raw_id, "event": job.event, "split": job.split, "reason": "grid_mismatch", "detail": problem}
        shift_pre, shift_post = corner_shift_px(pre, tgt), corner_shift_px(post, tgt)
        pre_u8, opt_params = normalize_optical(pre.array, pre.nodata)
        if post.count != 1:
            raise DataIntegrityError(
                f"{job.member_post}: post image must have 1 band, has {post.count}", context={"member": job.member_post}
            )
        post_u8, sar_params = normalize_sar(post.array, post.nodata)
        mask = tgt.array[0]
        values = set(np.unique(mask).tolist())
        if not values <= set(self.cfg.class_values):
            raise DataIntegrityError(
                f"{job.member_target}: mask values {sorted(values)} outside {self.cfg.class_values}",
                context={"member": job.member_target},
            )
        mask_u8 = mask.astype(np.uint8)
        ext = OPTICAL_EXT[codec]
        members: list[tuple[str, bytes]] = []
        rows: list[dict[str, Any]] = []
        qf = self.cfg.quality_flags
        a, b, c, d, e, f = tgt.transform
        for t in tile_pair(pre_u8, post_u8, mask_u8, self.cfg):
            tile_id = f"{job.raw_id}_r{t.row}_c{t.col}"
            y0, x0 = t.row * self.cfg.tile_stride, t.col * self.cfg.tile_stride
            ttrans = (a, b, c + x0 * a + y0 * b, d, e, f + x0 * d + y0 * e)
            nb = tile_bounds(ttrans, 0, 0, self.cfg.tile_size, self.cfg.tile_size)
            mb = bounds_to_metric(nb, tgt.crs_epsg, job.metric_epsg)
            q = optical_quality(t.pre, qf.low_contrast_std, qf.max_zero_fraction)
            counts = np.bincount(t.mask.ravel(), minlength=256)
            _, ncomp = ndimage.label((t.mask > 0) & (t.mask != self.cfg.ignore_index), structure=np.ones((3, 3), np.int32))
            m_pre, m_post, m_mask = f"pre/{tile_id}.{ext}", f"post/{tile_id}.png", f"mask/{tile_id}.png"
            members += [
                (m_pre, encode_optical(t.pre, codec, self.cfg.png_compression)),  # type: ignore[arg-type]
                (m_post, encode_png_gray(t.post, self.cfg.png_compression)),
                (m_mask, encode_png_gray(t.mask, self.cfg.png_compression)),
            ]
            row: dict[str, Any] = {
                "tile_id": tile_id,
                "raw_id": job.raw_id,
                "event": job.event,
                "event_type": job.event_type,
                "split": job.split,
                "member_pre": m_pre,
                "member_post": m_post,
                "member_mask": m_mask,
                "row": t.row,
                "col": t.col,
                "transform_a": ttrans[0], "transform_b": ttrans[1], "transform_c": ttrans[2],
                "transform_d": ttrans[3], "transform_e": ttrans[4], "transform_f": ttrans[5],
                "crs_epsg": tgt.crs_epsg,
                "metric_epsg": job.metric_epsg,
                "tb_minx": mb[0], "tb_miny": mb[1], "tb_maxx": mb[2], "tb_maxy": mb[3],
                **{f"px_{v}": int(counts[v]) for v in self.cfg.class_values},
                "px_255": int(counts[255]),
                "mask_values": ",".join(str(v) for v in np.flatnonzero(counts)),
                "n_components": int(ncomp),
                "valid_fraction": t.valid_fraction,
                "opt_std": q["std"],
                "opt_zero_fraction": q["zero_fraction"],
                "flag_low_contrast": q["flag_low_contrast"],
                "flag_zero_frac": q["flag_zero_frac"],
                "md5_pre_array": _md5(t.pre),
                "md5_post_array": _md5(t.post),
                "pre_is_constant": bool(t.pre.min() == t.pre.max()),
                "post_is_constant": bool(t.post.min() == t.post.max()),
                "grid_shift_pre_px": shift_pre,
                "grid_shift_post_px": shift_post,
                "codec": codec,
                "opt_mode": opt_params["mode"],
                "sar_mode": sar_params["mode"],
            }
            rows.append(row)
        return members, rows, None

    # ------------------------------------------------------------------ main loop
    def _iter_pairs(self, src: BrightSource, jobs: list[PairJob]) -> Iterator[tuple[PairJob, bytes, bytes, bytes]]:
        """Yield ``(job, pre, post, target)`` bytes in pre-offset order (pre prefetched by a thread)."""
        by_pre = {j.member_pre: j for j in jobs}
        pre_order = src.offset_order("pre", list(by_pre))
        post_order = src.offset_order("post", [j.member_post for j in jobs])
        matcher = PostMatcher(lambda n: src.read_member("post", n), post_order)
        self._matcher = matcher
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pre-prefetch") as pool:
            futures: list[tuple[str, Future[bytes]]] = []
            it = iter(pre_order)
            for name in it:
                futures.append((name, pool.submit(src.read_member, "pre", name)))
                if len(futures) >= PREFETCH:
                    break
            while futures:
                name, fut = futures.pop(0)
                nxt = next(it, None)
                if nxt is not None:
                    futures.append((nxt, pool.submit(src.read_member, "pre", nxt)))
                pre_b = fut.result()
                job = by_pre[name]
                post_b = matcher.get(job.member_post)
                tgt_b = src.read_member("target", job.member_target)
                yield job, pre_b, post_b, tgt_b

    def _attempt(self, state: _State, progress: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Tile all pending jobs with ``state.codec``; returns attempt statistics."""
        codec = state.codec
        pending = [j for j in self.jobs if j.raw_id not in progress]
        total_pairs = len(self.jobs)
        done_pairs = len(self.jobs) - len(pending)
        bytes_done = sum(int(t.get("bytes", 0)) for rec in progress.values() for t in rec.get("tiles", []))
        target_bytes = int(self.cfg.shard_target_gb * 1024**3)
        log.info("tiling %d pending of %d pair(s), codec %s", len(pending), total_pairs, codec)
        prog_writer = JsonlWriter(self.out / "tiling_progress.jsonl")
        waiting: dict[str, list[tuple[str, str, list[dict[str, Any]]]]] = defaultdict(list)

        def on_close(sid: str, _records: list[ShardRecord]) -> None:
            for raw_id, split, rows in waiting.pop(sid, []):
                rec = {"raw_id": raw_id, "split": split, "status": "done", "shard": sid, "tiles": rows}
                prog_writer.write(rec)
                progress[raw_id] = rec

        def before_open_for(d: Path) -> Callable[[], None]:
            return lambda: require_free_gb(d, self.cfg.shard_target_gb * 1.1)

        writers: dict[str, ShardWriter] = {}

        def writer(split: str) -> ShardWriter:
            if split not in writers:
                d = self._split_dir(split)
                writers[split] = ShardWriter(
                    d, "tiles", target_bytes, root=self.out, on_close=on_close, before_open=before_open_for(d),
                    max_open_seconds=SHARD_MAX_OPEN_S,
                )
            return writers[split]

        checked = done_pairs >= ESTIMATE_AFTER_PAIRS
        stop_reason: str | None = None
        n_new = 0
        try:
            with self.source_factory(self.cfg) as src:
                if pending:
                    for job, pre_b, post_b, tgt_b in self._iter_pairs(src, pending):
                        members, rows, excluded = self._process(job, pre_b, post_b, tgt_b, codec)
                        n_new += 1
                        done_pairs += 1
                        if excluded is not None:
                            rec = {"raw_id": job.raw_id, "split": job.split, "status": "excluded", **excluded}
                            prog_writer.write(rec)
                            progress[job.raw_id] = rec
                        elif not rows:
                            rec = {"raw_id": job.raw_id, "split": job.split, "status": "no_tiles"}
                            prog_writer.write(rec)
                            progress[job.raw_id] = rec
                        else:
                            recs = writer(job.split).add_many(members)
                            sizes = {m: s for _, m, s in recs}
                            sid = recs[0][0]
                            for r in rows:
                                r.update(shard_pre=sid, shard_post=sid, shard_mask=sid)
                                r["bytes"] = sizes[r["member_pre"]] + sizes[r["member_post"]] + sizes[r["member_mask"]]
                                bytes_done += r["bytes"]
                            waiting[sid].append((job.raw_id, job.split, rows))
                        if not checked and done_pairs >= ESTIMATE_AFTER_PAIRS:
                            checked = True
                            est = bytes_done / done_pairs * total_pairs / 1024**3
                            log.info("disk estimate after %d pairs: %.2f GB (budget %.2f GB, codec %s)", done_pairs, est, self.cfg.disk_budget_gb, codec)
                            state.attempts.append({"codec": codec, "estimate_gb": est, "after_pairs": done_pairs})
                            if est > self.cfg.disk_budget_gb:
                                if self.cfg.auto_codec_fallback and codec == "png":
                                    raise _CodecFallback(est)
                                raise DiskBudgetError(
                                    f"estimated tile size {est:.2f} GB exceeds disk_budget_gb {self.cfg.disk_budget_gb} "
                                    f"with codec {codec}",
                                    context={"estimate_gb": est, "budget_gb": self.cfg.disk_budget_gb, "codec": codec},
                                )
                        if n_new % PROGRESS_EVERY == 0:
                            el = time.monotonic() - self.t0
                            log.info(
                                "progress: %d/%d pairs (%d this run), %.2f GB, %.1f s/pair, traffic %s",
                                done_pairs, total_pairs, n_new, bytes_done / 1024**3, el / n_new, src.traffic(),
                            )
                        if shutdown_requested():
                            stop_reason = "interrupted"
                            break
                        if self.deadline is not None and time.monotonic() > self.deadline:
                            stop_reason = "time_budget_reached"
                            break
                traffic = src.traffic()
            for w in writers.values():
                w.close()
        except BaseException:
            for w in writers.values():
                w.abort()
            raise
        finally:
            prog_writer.close()
        matcher = getattr(self, "_matcher", None)
        return {
            "stop_reason": stop_reason,
            "new_pairs": n_new,
            "traffic": traffic,
            "post_buffer": None if matcher is None else {"hits": matcher.buffered_hits, "direct_reads": matcher.direct_reads},
        }

    def run(self) -> dict[str, Any]:
        """Execute tiling; returns the report (also written to ``tiling_report.json``)."""
        self.out.mkdir(parents=True, exist_ok=True)
        register_shutdown_handlers(lambda: log.warning("shutdown requested; finishing the current pair"))
        state, progress = self._load_state()
        self._save_state(state)
        while True:
            try:
                attempt = self._attempt(state, progress)
                break
            except DiskBudgetError:
                self._save_state(state)  # keep the estimates of every attempt for the post-mortem
                raise
            except _CodecFallback as fb:
                log.warning("estimated %.2f GB > budget %.2f GB with png: restarting with jpeg95", fb.estimate_gb, self.cfg.disk_budget_gb)
                self._clean_outputs()
                progress.clear()
                state = _State(
                    codec="jpeg95",
                    config_hash=state.config_hash,
                    splits_sha256=state.splits_sha256,
                    fallback={"from": "png", "to": "jpeg95", "estimate_gb_png": fb.estimate_gb, "budget_gb": self.cfg.disk_budget_gb},
                    attempts=state.attempts,
                )
                self._save_state(state)
        self._save_state(state)
        return self._finish(state, progress, attempt)

    def _finish(self, state: _State, progress: dict[str, dict[str, Any]], attempt: dict[str, Any]) -> dict[str, Any]:
        done = [r for r in progress.values() if r["status"] == "done"]
        excluded = [r for r in progress.values() if r["status"] == "excluded"]
        no_tiles = [r for r in progress.values() if r["status"] == "no_tiles"]
        rows = [t for r in done for t in r["tiles"]]
        tiles = pd.DataFrame(rows)
        main_tiles = tiles[tiles["split"] != "ood_ext"] if len(tiles) else tiles
        restricted = tiles[tiles["split"] == "ood_ext"] if len(tiles) else tiles
        atomic_write_parquet(main_tiles.reset_index(drop=True), self.out / "manifest_tiles.parquet")
        if self.cfg.include_restricted:
            atomic_write_parquet(restricted.reset_index(drop=True), self.out / RESTRICTED_DIR / "manifest_tiles_restricted.parquet")
        excl_df = pd.DataFrame(excluded, columns=["raw_id", "event", "split", "reason", "detail"])
        atomic_write_csv(excl_df, self.out / "excluded.csv")
        complete = len(progress) == len(self.jobs) and attempt["stop_reason"] is None
        stats: dict[str, Any] | None = None
        if complete:
            stats = compute_stats(main_tiles, self.out, self.cfg.split_seed, self.cfg.ignore_index) if len(main_tiles) else {
                "n_tiles": 0, "warning": "no train tiles"
            }
            if not stats.get("n_tiles"):
                log.warning("no train tiles: stats.json has no statistics (mini-run without IID events?)")
            atomic_write_json(self.out / "stats.json", stats)
        n_attempted = len(progress)
        mismatch_frac = len(excluded) / n_attempted if n_attempted else 0.0
        present = sorted(set(main_tiles["split"]) - set(TILED_SPLITS)) if len(main_tiles) else []
        per_split = {s: int((main_tiles["split"] == s).sum()) if len(main_tiles) else 0 for s in (*TILED_SPLITS, *present)}
        per_event: dict[str, dict[str, int]] = {}
        if len(tiles):
            for (ev, s), n in tiles.groupby(["event", "split"]).size().items():
                per_event.setdefault(str(ev), {})[str(s)] = int(n)
        shift_cols = ["grid_shift_pre_px", "grid_shift_post_px"]
        max_shift = (
            {str(ev): {c: float(v) for c, v in row.items()} for ev, row in tiles.groupby("event")[shift_cols].max().iterrows()}
            if len(tiles) and set(shift_cols) <= set(tiles.columns)
            else {}
        )
        report = {
            "status": "COMPLETED" if complete else "PARTIAL",
            "stop_reason": attempt["stop_reason"],
            "codec": state.codec,
            "codec_fallback": state.fallback,
            "estimates": state.attempts,
            "pairs_total": len(self.jobs),
            "pairs_done": len(done),
            "pairs_no_tiles": len(no_tiles),
            "pairs_excluded": len(excluded),
            "excluded_reasons": dict(Counter(r["reason"] for r in excluded)),
            "grid_mismatch_frac": mismatch_frac,
            "tiles_per_split": per_split,
            "tiles_restricted": int(len(restricted)),
            "tiles_per_event": dict(sorted(per_event.items())),
            "max_corner_shift_px": {"threshold": MAX_CORNER_SHIFT_PX, "per_event": dict(sorted(max_shift.items()))},
            "size_gb": sum(dir_size_gb(d) for d in self._all_split_dirs() if d.exists()),
            "seconds_this_run": round(time.monotonic() - self.t0, 1),
            "new_pairs_this_run": attempt["new_pairs"],
            "traffic": attempt["traffic"],
            "post_buffer": attempt["post_buffer"],
            "splits_sha256": state.splits_sha256,
            "stats_file": "stats.json" if stats is not None else None,
        }
        atomic_write_json(self.out / "tiling_report.json", report)
        if mismatch_frac > MAX_GRID_MISMATCH_FRAC:
            raise DataIntegrityError(
                f"{len(excluded)}/{n_attempted} pairs ({mismatch_frac:.1%}) excluded for grid_mismatch (> 1%)",
                context={"examples": [r.get("detail") for r in excluded[:20]]},
            )
        return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.tiling", description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-budget-h", type=float, default=11.25)
    p.add_argument("--raw-ids", type=Path, default=None, help="file with one raw id per line: tile exactly these (any split)")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI entry point. PARTIAL after an interrupt -> exit 130; after the time budget -> exit 0."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    cfg = load_bright_config(args.config)
    raw_ids = None if args.raw_ids is None else read_raw_ids(args.raw_ids)
    run = TilingRun(cfg, args.meta, args.out, resume=args.resume, time_budget_h=args.time_budget_h, raw_ids=raw_ids)
    report = run.run()
    summary = [
        f"tiling: {report['status']} codec={report['codec']} pairs {report['pairs_done']}/{report['pairs_total']} "
        f"(excluded {report['pairs_excluded']}, no tiles {report['pairs_no_tiles']}) size {report['size_gb']:.2f} GB",
        "  tiles: " + ", ".join(f"{s} {n}" for s, n in report["tiles_per_split"].items()),
    ]
    if report["status"] == "PARTIAL":
        summary.append(f"  stopped: {report['stop_reason']} -> rerun with --resume")
    code = 130 if report["stop_reason"] == "interrupted" else 0
    status = report["status"] if report["stop_reason"] != "time_budget_reached" else "time_budget_reached"
    return CliResult(status=status, exit_code=code, details={k: report[k] for k in ("status", "codec", "pairs_done", "pairs_total", "size_gb")}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
