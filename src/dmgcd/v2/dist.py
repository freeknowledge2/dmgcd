"""Process-group helpers for DMGCD 2.0 (DDP on 2x T4 with NCCL; gloo on CPU for tests).

``init_from_env`` reads the torchrun variables (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``); without them the run is a
single process. ``all_reduce_sum_int64`` sums integer count arrays (confusion matrices, component counts) exactly
across ranks, which is how evaluation metrics are aggregated under DDP: counts are summed, metrics are computed once
from the summed counts, never averaged per rank.
"""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as tdist

from dmgcd.errors import EnvironmentPreconditionError
from dmgcd.platform_utils import is_windows

__all__ = ["DistInfo", "init_from_env", "all_reduce_sum_int64", "all_gather_objects", "destroy"]


@dataclass(frozen=True)
class DistInfo:
    """Rank layout of the current process."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str | None = None

    @property
    def enabled(self) -> bool:
        """True when a process group is initialised."""
        return self.backend is not None

    @property
    def main(self) -> bool:
        """True on rank 0 (the only rank that writes files)."""
        return self.rank == 0

    def barrier(self) -> None:
        """Barrier when distributed, no-op otherwise."""
        if self.enabled:
            tdist.barrier()


def init_from_env(device: str, *, timeout_min: float = 30.0) -> tuple[DistInfo, torch.device]:
    """Initialise the process group from torchrun variables and pick this rank's device.

    ``device="cuda"`` uses NCCL and ``cuda:<LOCAL_RANK>``; ``device="cpu"`` uses gloo (tests, functional checks).

    Raises:
        EnvironmentPreconditionError: CUDA requested but unavailable, NCCL on Windows, or fewer GPUs than ranks.
    """
    if "WORLD_SIZE" not in os.environ or int(os.environ["WORLD_SIZE"]) == 1:
        if device == "cuda" and not torch.cuda.is_available():
            raise EnvironmentPreconditionError("device cuda requested but CUDA is not available", context={"device": device})
        return DistInfo(), torch.device("cuda:0" if device == "cuda" else "cpu")
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", "0"))
    timeout = _dt.timedelta(minutes=timeout_min)
    if device == "cuda":
        if is_windows():
            raise EnvironmentPreconditionError("NCCL DDP is not available on Windows", context={"world_size": world})
        if not torch.cuda.is_available() or torch.cuda.device_count() <= local:
            raise EnvironmentPreconditionError(f"rank {rank} needs cuda:{local}, visible GPUs: {torch.cuda.device_count()}",
                                               context={"local_rank": local})
        torch.cuda.set_device(local)
        tdist.init_process_group("nccl", timeout=timeout)
        return DistInfo(rank, world, local, "nccl"), torch.device(f"cuda:{local}")
    tdist.init_process_group("gloo", timeout=timeout)
    return DistInfo(rank, world, local, "gloo"), torch.device("cpu")


def all_reduce_sum_int64(arr: np.ndarray, info: DistInfo, device: torch.device) -> np.ndarray:
    """Exact elementwise sum of an integer array over ranks (identity when not distributed)."""
    a = np.asarray(arr, dtype=np.int64)
    if not info.enabled:
        return a.copy()
    t = torch.from_numpy(a.copy()).to(device)
    tdist.all_reduce(t, op=tdist.ReduceOp.SUM)
    return t.cpu().numpy().astype(np.int64)


def all_gather_objects(obj: object, info: DistInfo) -> list[object]:
    """Gather one picklable object per rank (list ordered by rank); ``[obj]`` when not distributed."""
    if not info.enabled:
        return [obj]
    out: list[object] = [None] * info.world_size
    tdist.all_gather_object(out, obj)
    return out


def destroy(info: DistInfo) -> None:
    """Destroy the process group if one was created."""
    if info.enabled and tdist.is_initialized():
        tdist.destroy_process_group()
