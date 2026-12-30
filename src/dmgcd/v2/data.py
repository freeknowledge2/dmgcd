"""Raw BRIGHT reader and resumable distributed sampler for the reduced official-BRIGHT baseline (B-REDUCED).

Reads the official layout ``<root>/{pre-event,post-event,target}/<id>_{pre_disaster,post_disaster,building_damage}.tif``
(1024 x 1024 tiles) with the official split lists (one id per line). Training augmentation reproduces
``bda_benchmark/dataset/imutils.py`` @59269142: random crop with up to 10 rejection tries (accept when the most
frequent non-ignored class covers < 75 % of the crop), horizontal flip p=0.5, vertical flip p=0.5, rot90 with
k in {1, 2, 3} (always rotated, as upstream). Differences from upstream, all deliberate: randomness comes from a
per-sample generator derived from (seed, epoch, index) instead of the global ``random`` state, so it is reproducible
across workers, ranks and resume; images stay uint8 (the batch contract) and are normalised on the device.

Files are opened lazily in ``__getitem__``; the dataset holds only paths and is picklable (Windows spawn workers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from dmgcd.errors import DataIntegrityError
from dmgcd.v2.seeds import derive_seed, rng_for

__all__ = ["VALID_LABELS", "read_id_list", "event_of", "BrightRawDataset", "ResumableShardSampler", "random_crop_box"]

VALID_LABELS = (0, 1, 2, 3, 255)
_SUFFIX = {"pre": ("pre-event", "_pre_disaster.tif"), "post": ("post-event", "_post_disaster.tif"),
           "mask": ("target", "_building_damage.tif")}


def read_id_list(path: Path) -> list[str]:
    """Ids of an official split file (blank lines skipped; a missing trailing newline is fine).

    Raises:
        DataIntegrityError: file missing, empty or with duplicate ids.
    """
    path = Path(path)
    if not path.is_file():
        raise DataIntegrityError(f"split list not found: {path}", context={"path": str(path)})
    ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not ids:
        raise DataIntegrityError(f"split list {path} is empty", context={"path": str(path)})
    if len(set(ids)) != len(ids):
        raise DataIntegrityError(f"split list {path} has {len(ids) - len(set(ids))} duplicate ids", context={"path": str(path)})
    return ids


def event_of(tile_id: str) -> str:
    """Event name of an official id, e.g. ``turkey-earthquake_00000123`` -> ``turkey-earthquake``."""
    return tile_id.rsplit("_", 1)[0]


def _read(path: Path) -> np.ndarray:
    """Decode one BRIGHT GeoTIFF: the loose file, or the same bytes from its folder's ZIP pack (``dmgcd.v2.packed``)."""
    import io

    import tifffile

    if path.is_file():
        return np.asarray(tifffile.imread(str(path)))
    from dmgcd.v2.packed import read_bytes

    data = read_bytes(path.parent.parent, f"{path.parent.name}/{path.name}")  # raises DataIntegrityError when missing
    return np.asarray(tifffile.imread(io.BytesIO(data)))


def random_crop_box(label: np.ndarray, crop: int, rng: np.random.Generator, *, max_ratio: float = 0.75,
                    tries: int = 10, ignore: int = 255) -> tuple[int, int]:
    """Top-left corner of the official rejection-sampled crop (label must be at least ``crop`` on both sides).

    Up to ``tries`` uniform corners are drawn; the first whose most frequent non-ignored class covers less than
    ``max_ratio`` of the non-ignored pixels is returned, otherwise the last one drawn (upstream behaviour).
    """
    h, w = label.shape
    y = x = 0
    for _ in range(tries):
        y = int(rng.integers(0, h - crop + 1))
        x = int(rng.integers(0, w - crop + 1))
        win = label[y:y + crop, x:x + crop]
        _, cnt = np.unique(win[win != ignore], return_counts=True)
        if cnt.size and cnt.max() / cnt.sum() < max_ratio:
            break
    return y, x


@dataclass
class BrightRawDataset(Dataset):
    """Official BRIGHT tiles as uint8 tensors.

    Item: ``{"pre": uint8 (3,S,S), "post": uint8 (1,S,S), "mask": int64 (S,S), "tile_id": str, "event": str}``
    where S is ``crop`` in training and the full tile size otherwise.

    Args:
        root: directory with ``pre-event``, ``post-event``, ``target``.
        ids: tile ids.
        train: apply the official augmentation (crop/flip/rot90).
        crop: training crop size (official 640).
        seed: run seed for the per-sample generators.
    """

    root: Path
    ids: Sequence[str]
    train: bool
    crop: int = 640
    seed: int = 0
    epoch: int = 0

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.ids = list(self.ids)

    def set_epoch(self, epoch: int) -> None:
        """Select the augmentation stream of ``epoch``."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.ids)

    def path(self, kind: str, tile_id: str) -> Path:
        """Path of ``kind`` in {pre, post, mask} for ``tile_id``."""
        sub, suffix = _SUFFIX[kind]
        return self.root / sub / f"{tile_id}{suffix}"

    def load(self, tile_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validated ``pre (H,W,3) uint8``, ``post (H,W) uint8``, ``mask (H,W) uint8`` of one tile.

        Raises:
            DataIntegrityError: missing file, non-uint8 image, shape mismatch or label outside {0,1,2,3,255}.
        """
        pre, post, mask = (_read(self.path(k, tile_id)) for k in ("pre", "post", "mask"))
        if pre.ndim == 3 and pre.shape[0] in (3, 4) and pre.shape[-1] not in (3, 4):
            pre = np.moveaxis(pre, 0, -1)
        pre = pre[..., :3]
        if post.ndim == 3:
            post = post[..., 0] if post.shape[-1] <= 4 else post[0]
        for name, arr in (("pre", pre), ("post", post)):
            if arr.dtype != np.uint8:
                raise DataIntegrityError(f"{tile_id}: {name} dtype {arr.dtype}, expected uint8 (official 0..255 scale)",
                                         context={"tile_id": tile_id, "array": name, "dtype": str(arr.dtype)})
        if not (pre.shape[:2] == post.shape == mask.shape):
            raise DataIntegrityError(f"{tile_id}: shapes pre {pre.shape} post {post.shape} mask {mask.shape} differ",
                                     context={"tile_id": tile_id})
        bad = ~np.isin(mask, VALID_LABELS)
        if bad.any():
            raise DataIntegrityError(f"{tile_id}: mask values {np.unique(mask[bad])[:10].tolist()} outside {VALID_LABELS}",
                                     context={"tile_id": tile_id, "path": str(self.path('mask', tile_id))})
        return pre, post, mask.astype(np.uint8)

    def augment(self, pre: np.ndarray, post: np.ndarray, mask: np.ndarray, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Official training augmentation driven by the (seed, epoch, index) generator."""
        rng = rng_for(self.seed, "aug", self.epoch, index)
        h, w = mask.shape
        if h < self.crop or w < self.crop:
            ph, pw = max(self.crop, h), max(self.crop, w)
            oy, ox = int(rng.integers(0, ph - h + 1)), int(rng.integers(0, pw - w + 1))
            p3 = np.zeros((ph, pw, 3), np.uint8)
            p1 = np.zeros((ph, pw), np.uint8)
            pm = np.full((ph, pw), 255, np.uint8)
            p3[oy:oy + h, ox:ox + w], p1[oy:oy + h, ox:ox + w], pm[oy:oy + h, ox:ox + w] = pre, post, mask
            pre, post, mask = p3, p1, pm
        y, x = random_crop_box(mask, self.crop, rng)
        pre, post, mask = (a[y:y + self.crop, x:x + self.crop] for a in (pre, post, mask))
        if rng.random() > 0.5:
            pre, post, mask = pre[:, ::-1], post[:, ::-1], mask[:, ::-1]
        if rng.random() > 0.5:
            pre, post, mask = pre[::-1], post[::-1], mask[::-1]
        k = int(rng.integers(0, 3)) + 1
        pre, post, mask = np.rot90(pre, k), np.rot90(post, k), np.rot90(mask, k)
        return pre, post, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        tid = self.ids[index]
        pre, post, mask = self.load(tid)
        if self.train:
            pre, post, mask = self.augment(pre, post, mask, index)
        return {"pre": torch.from_numpy(np.ascontiguousarray(pre.transpose(2, 0, 1))),
                "post": torch.from_numpy(np.ascontiguousarray(post[None])),
                "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(),
                "tile_id": tid, "event": event_of(tid)}


class ResumableShardSampler(Sampler[int]):
    """Infinite-epoch sampler: permutation per epoch from (seed, epoch), sharded by rank, resumable mid-epoch.

    Each epoch is padded (wrapping the permutation) to a multiple of ``world_size * batch_size`` so every rank does
    the same number of steps (DDP needs equal step counts). ``position`` counts global steps already consumed in the
    current epoch; :meth:`state_dict` / :meth:`load_state_dict` carry ``(epoch, position)``.
    """

    def __init__(self, n_items: int, *, batch_size: int, seed: int, rank: int = 0, world_size: int = 1,
                 shuffle: bool = True) -> None:
        if n_items < 1 or batch_size < 1 or world_size < 1 or not (0 <= rank < world_size):
            raise DataIntegrityError(f"bad sampler arguments n={n_items} batch={batch_size} rank={rank} world={world_size}",
                                     context={})
        self.n, self.batch, self.seed, self.rank, self.world, self.shuffle = n_items, batch_size, seed, rank, world_size, shuffle
        self.epoch = 0
        self.position = 0

    @property
    def steps_per_epoch(self) -> int:
        """Global optimizer steps per epoch (identical on all ranks)."""
        return math.ceil(self.n / (self.world * self.batch))

    def epoch_order(self, epoch: int) -> np.ndarray:
        """Padded global order of ``epoch`` (length ``steps_per_epoch * world_size * batch_size``)."""
        order = (np.random.default_rng(derive_seed(self.seed, "perm", epoch)).permutation(self.n)
                 if self.shuffle else np.arange(self.n))
        total = self.steps_per_epoch * self.world * self.batch
        return np.resize(order, total)

    def rank_indices(self, epoch: int) -> np.ndarray:
        """Indices of this rank for ``epoch``: global step s uses slot ``[s*W*B + r*B, s*W*B + (r+1)*B)``."""
        g = self.epoch_order(epoch).reshape(self.steps_per_epoch, self.world, self.batch)
        return g[:, self.rank, :].reshape(-1)

    def __iter__(self) -> Iterator[int]:
        idx = self.rank_indices(self.epoch)
        yield from (int(i) for i in idx[self.position * self.batch:])

    def __len__(self) -> int:
        return (self.steps_per_epoch - self.position) * self.batch

    def state_dict(self) -> dict[str, int]:
        """``{"epoch", "position", "seed", "world_size", "batch_size", "n_items"}``."""
        return {"epoch": self.epoch, "position": self.position, "seed": self.seed, "world_size": self.world,
                "batch_size": self.batch, "n_items": self.n}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore ``(epoch, position)``; the layout keys must match (checked by the caller)."""
        self.epoch, self.position = int(state["epoch"]), int(state["position"])
