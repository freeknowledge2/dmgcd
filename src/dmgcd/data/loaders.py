"""DataLoaders for training (infinite weighted sampling) and evaluation (disjoint shards).

``num_workers = cfg.num_workers if set else max(1, cpu_count_effective() // procs_per_node)`` (Kaggle:
4 CPUs shared by two training processes -> 2 workers each). With workers: ``persistent_workers``,
``prefetch_factor``, ``pin_memory`` only when CUDA exists, ``spawn`` context on Windows. Each worker runs
:func:`worker_init` (SIGINT/SIGTERM/SIGBREAK ignored, ``cv2.setNumThreads(0)``, ``torch.set_num_threads(1)``,
seed ``base + rank*1000 + worker_id`` for numpy/random/torch).
"""

from __future__ import annotations

import functools
import random
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dmgcd.data.augmentations import AugConfig
from dmgcd.data.dataset import BrightTileDataset
from dmgcd.data.samplers import InfiniteWeightedSampler, ShardedEvalSampler, tile_weights
from dmgcd.platform_utils import cpu_count_effective, is_windows

__all__ = ["LoaderSpec", "resolve_num_workers", "WORKER_IGNORED_SIGNALS", "ignore_shutdown_signals", "worker_init", "build_train_loader", "build_eval_loader", "to_device"]


@dataclass
class LoaderSpec:
    """Where the tiles are and which splits to load (sizes and sampler weights come from :class:`AugConfig`)."""

    tiles_root: Path
    manifest: Path | None = None
    train_splits: list[str] = field(default_factory=lambda: ["train"])
    eval_splits: list[str] = field(default_factory=lambda: ["val_iid"])
    allow_ood: bool = False
    allow_restricted: bool = False
    max_items: int | None = None
    return_meta: bool = False

    def manifest_path(self) -> Path:
        """``manifest`` or ``<tiles_root>/manifest_tiles.parquet``."""
        return Path(self.manifest) if self.manifest is not None else Path(self.tiles_root) / "manifest_tiles.parquet"


def resolve_num_workers(configured: int | None, procs_per_node: int) -> int:
    """Configured value, else ``max(1, cpu_count_effective() // procs_per_node)``."""
    if configured is not None:
        return int(configured)
    return max(1, cpu_count_effective() // max(1, procs_per_node))


WORKER_IGNORED_SIGNALS = ("SIGINT", "SIGTERM", "SIGBREAK")


def ignore_shutdown_signals() -> list[str]:
    """Make the current process ignore SIGINT / SIGTERM / SIGBREAK (whichever exist).

    Kaggle (and ``timeout``) signal the whole process group at session end. A worker that dies on that
    signal makes PyTorch raise ``DataLoader worker ... killed by signal`` in the main process before it
    can write ``last.pt``; workers therefore ignore these signals and only the main process handles them
    (it stops the workers when it exits).
    """
    names = []
    for name in WORKER_IGNORED_SIGNALS:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
            names.append(name)
    return names


def worker_init(worker_id: int, base_seed: int, rank: int) -> None:
    """DataLoader worker initialiser: shutdown signals ignored, single-threaded decoding, per-worker seeds."""
    import cv2

    ignore_shutdown_signals()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    seed = int(base_seed) + int(rank) * 1000 + int(worker_id)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _loader_kwargs(num_workers: int, base_seed: int, rank: int, prefetch_factor: int) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "num_workers": num_workers,
        "worker_init_fn": functools.partial(worker_init, base_seed=base_seed, rank=rank),
        "generator": torch.Generator().manual_seed(int(base_seed) + int(rank) * 1000),
    }
    if num_workers > 0:
        kw.update(
            persistent_workers=True,
            prefetch_factor=prefetch_factor,
            pin_memory=torch.cuda.is_available(),
        )
        if is_windows():
            kw["multiprocessing_context"] = "spawn"
    return kw


def build_train_loader(cfg: AugConfig, spec: LoaderSpec, rank: int, world_size: int, procs_per_node: int, seed: int) -> DataLoader:
    """Training loader: CPU geometry on, :class:`InfiniteWeightedSampler`, ``drop_last=True``."""
    ds = BrightTileDataset(
        spec.tiles_root,
        spec.manifest_path(),
        spec.train_splits,
        cpu_geom_aug=True,
        return_meta=spec.return_meta,
        allow_ood=spec.allow_ood,
        allow_restricted=spec.allow_restricted,
        max_items=spec.max_items,
        seed=seed,
        tile_size=cfg.loader.tile_size,
        geom_cfg=cfg.cpu_geom,
    )
    sc = cfg.sampler
    weights = tile_weights(ds.frame, sc.base_empty, sc.base_bldg, sc.alpha_damage)
    sampler = InfiniteWeightedSampler(weights, seed=seed, rank=rank, world_size=world_size, chunk=sc.chunk)
    nw = resolve_num_workers(cfg.loader.num_workers, procs_per_node)
    return DataLoader(ds, batch_size=cfg.loader.batch_size, sampler=sampler, drop_last=True,
                      **_loader_kwargs(nw, seed, rank, cfg.loader.prefetch_factor))


def build_eval_loader(cfg: AugConfig, spec: LoaderSpec, rank: int, world_size: int, procs_per_node: int, seed: int) -> DataLoader:
    """Evaluation loader: no CPU geometry, :class:`ShardedEvalSampler`, ``drop_last=False``."""
    ds = BrightTileDataset(
        spec.tiles_root,
        spec.manifest_path(),
        spec.eval_splits,
        cpu_geom_aug=False,
        return_meta=spec.return_meta,
        allow_ood=spec.allow_ood,
        allow_restricted=spec.allow_restricted,
        max_items=spec.max_items,
        seed=seed,
        tile_size=cfg.loader.tile_size,
        geom_cfg=cfg.cpu_geom,
    )
    sampler = ShardedEvalSampler(len(ds), rank=rank, world_size=world_size)
    nw = resolve_num_workers(cfg.loader.num_workers, procs_per_node)
    return DataLoader(ds, batch_size=cfg.loader.eval_batch_size, sampler=sampler, drop_last=False,
                      **_loader_kwargs(nw, seed, rank, cfg.loader.prefetch_factor))


def to_device(batch: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    """Move tensors of a batch to ``device`` with ``non_blocking=True`` (other values unchanged)."""
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
