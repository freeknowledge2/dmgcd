"""``BrightTileDataset``: pre/post/mask tiles from the Stage 1 shards, decoded on the CPU.

Each item is ``{"pre": uint8 (3,S,S) RGB, "post": uint8 (1,S,S), "mask": int64 (S,S)}`` (+ ``meta``).
Optional CPU geometry (the same transform for pre, post and mask, no interpolation): horizontal flip,
vertical flip, rot90 ``k in {0..3}``, with ``np.random.Generator(PCG64(worker_seed ^ index ^ epoch))``.

Windows/DataLoader safety: the dataset is picklable and opens no file in ``__init__``; the
:class:`ShardReader` is created lazily inside each worker process (both shard layouts — local zip
archives and the Kaggle-extracted directories — are supported by the reader).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dmgcd.data.augmentations import CpuGeomCfg
from dmgcd.data.shards import ShardReader
from dmgcd.data.tables import read_parquet
from dmgcd.errors import DataIntegrityError, LicenseTrackError

__all__ = ["ALLOWED_SPLITS", "MASK_VALUES", "META_KEYS", "geom_augment", "decode_tile", "BrightTileDataset"]

log = logging.getLogger(__name__)

ALLOWED_SPLITS = ("train", "val_iid", "test_iid", "ood_test", "ood_ext")
MASK_VALUES = np.array([0, 1, 2, 3, 255], dtype=np.uint8)  # decode_tile's fast check assumes exactly this set
assert MASK_VALUES.tolist() == [0, 1, 2, 3, 255]
META_KEYS = ("tile_id", "raw_id", "event", "event_type", "split")
_COLUMNS = (*META_KEYS, "shard_pre", "member_pre", "shard_post", "member_post", "shard_mask", "member_mask")


def geom_augment(
    pre: np.ndarray, post: np.ndarray, mask: np.ndarray, rng: np.random.Generator, cfg: CpuGeomCfg
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the SAME random flips / rot90 to ``pre (3,H,W)``, ``post (1,H,W)`` and ``mask (H,W)``.

    Exactly three random numbers are drawn per call (hflip, vflip, k), whatever the configuration, so the
    stream is fixed. Returns contiguous arrays.
    """
    u = rng.random(2)
    k = int(rng.integers(0, 4))
    if not cfg.rot90:
        k = 0
    arrays = [pre, post, mask[None]]
    if u[0] < cfg.p_hflip:
        arrays = [a[..., ::-1] for a in arrays]
    if u[1] < cfg.p_vflip:
        arrays = [a[..., ::-1, :] for a in arrays]
    if k:
        arrays = [np.rot90(a, k=k, axes=(-2, -1)) for a in arrays]
    pre_o, post_o, mask_o = (np.ascontiguousarray(a) for a in arrays)
    return pre_o, post_o, mask_o[0]


def decode_tile(pre_b: bytes, post_b: bytes, mask_b: bytes, tile_id: str, size: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode PNG/JPEG bytes into ``pre uint8 (3,S,S)`` RGB, ``post uint8 (1,S,S)``, ``mask uint8 (S,S)``.

    Raises:
        DataIntegrityError: undecodable bytes, wrong dtype or shape (message names the tile and the
            shape), mask values outside {0,1,2,3,255}.
    """
    imgs = []
    for name, data in (("pre", pre_b), ("post", post_b), ("mask", mask_b)):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise DataIntegrityError(f"{tile_id}: cannot decode the {name} image", context={"tile_id": tile_id, "part": name})
        if img.dtype != np.uint8:
            raise DataIntegrityError(f"{tile_id}: {name} dtype {img.dtype}, expected uint8", context={"tile_id": tile_id})
        imgs.append(img)
    pre, post, mask = imgs
    s = size if size is not None else pre.shape[0]
    if pre.shape != (s, s, 3) or post.shape != (s, s) or mask.shape != (s, s):
        raise DataIntegrityError(
            f"{tile_id}: shapes pre {pre.shape} post {post.shape} mask {mask.shape}, expected ({s},{s},3)/({s},{s})",
            context={"tile_id": tile_id, "shapes": [list(pre.shape), list(post.shape), list(mask.shape)]},
        )
    # MASK_VALUES == {0,1,2,3,255}: "> 3 and != 255" is the exact complement (12x faster than np.isin)
    bad = (mask > 3) & (mask != 255)
    if bad.any():
        vals = sorted(set(np.unique(mask[bad]).tolist()))
        raise DataIntegrityError(f"{tile_id}: mask values {vals} outside {MASK_VALUES.tolist()}", context={"tile_id": tile_id, "values": vals})
    pre_chw = np.ascontiguousarray(pre[:, :, ::-1].transpose(2, 0, 1))  # BGR -> RGB, HWC -> CHW
    return pre_chw, post[None], mask


class BrightTileDataset(Dataset):
    """Tiles of the requested splits from ``manifest_tiles.parquet``.

    Args:
        tiles_root: tiles directory (shard ids in the manifest are relative to it).
        manifest: ``manifest_tiles.parquet`` (or the restricted manifest for ``ood_ext``).
        splits: subset of ``train, val_iid, test_iid, ood_test, ood_ext``.
        cpu_geom_aug: apply shared flips / rot90.
        return_meta: add ``meta`` = {tile_id, raw_id, event, event_type, split, index}.
        allow_ood: required for ``ood_test`` (never used for training / checkpoint selection).
        allow_restricted: required for ``ood_ext`` (license track: restricted sources).
        max_items: deterministic subset of this size (seeded), ``None`` = all.
        seed: base seed (subset selection and geometry RNG in the main process).
        tile_size: expected tile side (contract: 512); ``None`` infers it from each tile.
        geom_cfg: flip / rot90 probabilities.

    Raises:
        ValueError: unknown split, ``discard``, ``ood_test`` without ``allow_ood``, empty selection.
        LicenseTrackError: ``ood_ext`` without ``allow_restricted`` (exit code 4).
        DataIntegrityError: manifest missing required columns.
    """

    def __init__(
        self,
        tiles_root: Path,
        manifest: Path,
        splits: Sequence[str],
        cpu_geom_aug: bool,
        return_meta: bool,
        allow_ood: bool = False,
        allow_restricted: bool = False,
        max_items: int | None = None,
        seed: int = 0,
        tile_size: int | None = 512,
        geom_cfg: CpuGeomCfg | None = None,
    ) -> None:
        splits = list(splits)
        if "discard" in splits:
            raise ValueError("split 'discard' is never loaded (buffer-zone images are excluded by design)")
        unknown = [s for s in splits if s not in ALLOWED_SPLITS]
        if unknown or not splits:
            raise ValueError(f"splits must be a non-empty subset of {ALLOWED_SPLITS}, got {splits}")
        if "ood_test" in splits and not allow_ood:
            raise ValueError("ood_test requested without allow_ood=True (OOD data must never reach training/selection)")
        if "ood_ext" in splits and not allow_restricted:
            raise LicenseTrackError(
                "ood_ext (restricted sources) requested without allow_restricted=True",
                context={"splits": splits},
            )
        self.tiles_root = Path(tiles_root)
        self.manifest_path = Path(manifest)
        self.splits = splits
        self.cpu_geom_aug = cpu_geom_aug
        self.return_meta = return_meta
        self.seed = int(seed)
        self.tile_size = tile_size
        self.geom_cfg = geom_cfg or CpuGeomCfg()
        self.epoch = 0
        df = read_parquet(self.manifest_path)
        missing = [c for c in _COLUMNS if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"{self.manifest_path} lacks columns {missing}", context={"missing": missing})
        df = df[df["split"].isin(splits)].sort_values("tile_id").reset_index(drop=True)
        for s in splits:
            if not (df["split"] == s).any():
                log.warning("split %s has no tiles in %s", s, self.manifest_path)
        if max_items is not None and max_items < len(df):
            pick = np.sort(np.random.default_rng(self.seed).choice(len(df), size=max_items, replace=False))
            df = df.iloc[pick].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no tiles for splits {splits} in {self.manifest_path}")
        self.frame = df  # kept for samplers / reports (pixel counts etc.)
        self._rows = {c: df[c].astype(str).tolist() for c in _COLUMNS}
        self._reader: ShardReader | None = None

    def __len__(self) -> int:
        return len(self._rows["tile_id"])

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_reader"] = None  # never ship open handles to workers
        return state

    def set_epoch(self, epoch: int) -> None:
        """Epoch counter mixed into the geometry RNG (call before creating the iterator of each epoch)."""
        self.epoch = int(epoch)

    def _reader_for_process(self) -> ShardReader:
        if self._reader is None:
            self._reader = ShardReader(self.tiles_root)
        return self._reader

    def _worker_seed(self) -> int:
        info = torch.utils.data.get_worker_info()
        return int(info.seed) if info is not None else self.seed

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for {len(self)} tiles")
        r = self._rows
        reader = self._reader_for_process()
        tile_id = r["tile_id"][index]
        pre_b = reader.read(r["shard_pre"][index], r["member_pre"][index])
        post_b = reader.read(r["shard_post"][index], r["member_post"][index])
        mask_b = reader.read(r["shard_mask"][index], r["member_mask"][index])
        pre, post, mask = decode_tile(pre_b, post_b, mask_b, tile_id, self.tile_size)
        if self.cpu_geom_aug:
            rng = np.random.Generator(np.random.PCG64(self._worker_seed() ^ index ^ self.epoch))
            pre, post, mask = geom_augment(pre, post, mask, rng, self.geom_cfg)
        item: dict[str, Any] = {
            "pre": torch.from_numpy(pre),
            "post": torch.from_numpy(post),
            "mask": torch.from_numpy(mask.astype(np.int64)),
        }
        if self.return_meta:
            item["meta"] = {**{k: r[k][index] for k in META_KEYS}, "index": int(index)}
        return item

    def class_pixel_fractions(self) -> dict[str, float]:
        """Pixel share of classes 0-3 and 255 over the selected tiles (from the manifest counts)."""
        cols = [c for c in ("px_0", "px_1", "px_2", "px_3", "px_255") if c in self.frame.columns]
        tot = float(self.frame[cols].to_numpy(dtype=np.float64).sum())
        return {c: float(self.frame[c].sum()) / tot for c in cols} if tot else {}
