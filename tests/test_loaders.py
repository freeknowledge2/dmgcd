"""Train/eval DataLoaders on synthetic tiles: num_workers=0 everywhere, spawn workers marked slow."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import torch

from dmgcd.data.augmentations import AugConfig, GpuPairAugment
from dmgcd.data.loaders import LoaderSpec, build_eval_loader, build_train_loader, resolve_num_workers, to_device
from dmgcd.data.samplers import InfiniteWeightedSampler, ShardedEvalSampler


def _cfg(workers: int | None) -> AugConfig:
    cfg = AugConfig()
    cfg.loader.tile_size = 32
    cfg.loader.batch_size = 4
    cfg.loader.eval_batch_size = 5
    cfg.loader.num_workers = workers
    cfg.loader.prefetch_factor = 2
    return cfg


def test_train_loader_no_workers(synth_tiles: Path) -> None:
    loader = build_train_loader(_cfg(0), LoaderSpec(tiles_root=synth_tiles), rank=0, world_size=1, procs_per_node=2, seed=0)
    assert isinstance(loader.sampler, InfiniteWeightedSampler) and loader.drop_last
    batches = list(itertools.islice(iter(loader), 3))
    b = batches[0]
    assert b["pre"].shape == (4, 3, 32, 32) and b["pre"].dtype == torch.uint8
    assert b["post"].shape == (4, 1, 32, 32) and b["mask"].dtype == torch.int64
    dev = to_device(b, "cpu")
    out = GpuPairAugment(_cfg(0), {"optical": {"mean": [1, 1, 1], "std": [1, 1, 1]}, "sar": {"mean": [1], "std": [1]}},
                         use_imagenet_norm=True, seed=0, device="cpu")(dev, train=True)
    assert out["pre"].dtype == torch.float32 and out["pre"].shape == (4, 3, 32, 32)


def test_eval_loader_covers_split_once(synth_tiles: Path) -> None:
    spec = LoaderSpec(tiles_root=synth_tiles, eval_splits=["val_iid", "test_iid"], return_meta=True)
    loaders = [build_eval_loader(_cfg(0), spec, rank=r, world_size=2, procs_per_node=1, seed=0) for r in range(2)]
    assert all(isinstance(ld.sampler, ShardedEvalSampler) and not ld.drop_last for ld in loaders)
    ids = [tid for ld in loaders for batch in ld for tid in batch["meta"]["tile_id"]]
    assert len(ids) == len(set(ids)) == len(loaders[0].dataset)


def test_resolve_num_workers() -> None:
    assert resolve_num_workers(3, 2) == 3
    assert resolve_num_workers(None, 1000) == 1
    assert resolve_num_workers(None, 1) >= 1


@pytest.mark.slow
def test_train_loader_two_spawn_workers(synth_tiles: Path) -> None:
    loader = build_train_loader(_cfg(2), LoaderSpec(tiles_root=synth_tiles), rank=0, world_size=1, procs_per_node=1, seed=1)
    assert loader.num_workers == 2 and loader.persistent_workers
    batches = list(itertools.islice(iter(loader), 6))
    assert all(b["pre"].shape == (4, 3, 32, 32) for b in batches)


def test_workers_ignore_shutdown_signals() -> None:
    """Kaggle signals the whole process group; a worker dying on SIGTERM would crash the main process."""
    import signal

    from dmgcd.data.loaders import ignore_shutdown_signals

    names = [n for n in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, n)]
    saved = {n: signal.getsignal(getattr(signal, n)) for n in names}
    try:
        assert ignore_shutdown_signals() == names
        assert all(signal.getsignal(getattr(signal, n)) is signal.SIG_IGN for n in names)
    finally:
        for n, h in saved.items():
            signal.signal(getattr(signal, n), h)
