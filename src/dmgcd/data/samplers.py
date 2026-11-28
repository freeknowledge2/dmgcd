"""Samplers: weighted infinite sampling with bit-exact resume, and disjoint evaluation shards.

* :func:`tile_weights` — ``w = base + alpha_damage * 1[px_2 + px_3 > 0]`` with ``base = base_bldg`` for
  tiles containing building pixels (``px_1 + px_2 + px_3 > 0``) and ``base_empty`` otherwise;
* :class:`InfiniteWeightedSampler` — one global stream of indices drawn ``chunk`` at a time with
  ``torch.multinomial(weights, chunk, replacement=True, generator=g)`` from ``seed``; rank ``r`` of
  ``world_size`` takes global positions ``r, r + world_size, ...``. ``state_dict`` is
  ``{seed, rank, world_size, n_emitted}``; ``load_state_dict`` regenerates the stream and skips to the
  same position, so the continuation is bit-identical;
* :class:`ShardedEvalSampler` — ``range(rank, n, world_size)``: disjoint, no duplicates, no padding.

Note for training loops: a DataLoader with workers pulls indices ahead of what the model has consumed.
For exact resume store the number of CONSUMED samples and pass it to :meth:`InfiniteWeightedSampler.rewind_to`.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Sampler

__all__ = ["tile_weights", "InfiniteWeightedSampler", "ShardedEvalSampler"]


def tile_weights(manifest_df: pd.DataFrame, base_empty: float = 0.2, base_bldg: float = 1.0, alpha_damage: float = 2.0) -> np.ndarray:
    """Per-tile sampling weights from the pixel counts ``px_1..px_3`` of ``manifest_tiles``.

    Raises:
        KeyError: a pixel-count column is missing.
        ValueError: non-positive base weights or negative ``alpha_damage``.
    """
    if base_empty <= 0 or base_bldg <= 0 or alpha_damage < 0:
        raise ValueError(f"invalid weights base_empty={base_empty} base_bldg={base_bldg} alpha_damage={alpha_damage}")
    px1 = manifest_df["px_1"].to_numpy(np.int64)
    dmg = manifest_df["px_2"].to_numpy(np.int64) + manifest_df["px_3"].to_numpy(np.int64)
    base = np.where(px1 + dmg > 0, base_bldg, base_empty)
    return (base + alpha_damage * (dmg > 0)).astype(np.float64)


class InfiniteWeightedSampler(Sampler[int]):
    """Infinite weighted sampling with replacement, sharded by rank, resumable bit-exactly.

    Args:
        weights: non-negative weights (at least one positive).
        seed: generator seed shared by all ranks (they see disjoint positions of one stream).
        rank, world_size: shard of the global stream.
        chunk: indices drawn per ``torch.multinomial`` call.
    """

    def __init__(self, weights: np.ndarray | torch.Tensor, seed: int, rank: int = 0, world_size: int = 1, chunk: int = 65536) -> None:
        w = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=torch.float64)
        if w.ndim != 1 or w.numel() == 0 or bool((w < 0).any()) or not bool((w > 0).any()) or not bool(torch.isfinite(w).all()):
            raise ValueError("weights must be a non-empty 1-D array of finite, non-negative values with at least one > 0")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, world_size), got rank={rank} world_size={world_size}")
        if chunk <= 0:
            raise ValueError(f"chunk must be > 0, got {chunk}")
        self.weights = w
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.chunk = int(chunk)
        self.n_emitted = 0

    def _global_stream(self, start: int) -> Iterator[int]:
        """Global indices from position ``start`` (regenerates and discards earlier chunks)."""
        g = torch.Generator().manual_seed(self.seed)
        skip_chunks, offset = divmod(start, self.chunk)
        for _ in range(skip_chunks):
            torch.multinomial(self.weights, self.chunk, replacement=True, generator=g)
        while True:
            block = torch.multinomial(self.weights, self.chunk, replacement=True, generator=g).tolist()
            yield from block[offset:]
            offset = 0

    def __iter__(self) -> Iterator[int]:
        start = self.n_emitted * self.world_size + self.rank
        for pos, idx in enumerate(self._global_stream(start)):
            if pos % self.world_size == 0:
                self.n_emitted += 1
                yield int(idx)

    def state_dict(self) -> dict[str, Any]:
        """``{seed, rank, world_size, n_emitted}``."""
        return {"seed": self.seed, "rank": self.rank, "world_size": self.world_size, "n_emitted": self.n_emitted}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state; the next iterator continues the stream exactly after ``n_emitted`` indices.

        Raises:
            ValueError: the state belongs to a different seed / rank / world size.
        """
        for key in ("seed", "rank", "world_size"):
            if int(state[key]) != getattr(self, key):
                raise ValueError(f"sampler state {key}={state[key]} does not match this sampler ({getattr(self, key)})")
        self.n_emitted = int(state["n_emitted"])

    def rewind_to(self, n_consumed: int) -> None:
        """Set the position to ``n_consumed`` indices of this rank (e.g. consumed samples at a checkpoint)."""
        if n_consumed < 0:
            raise ValueError(f"n_consumed must be >= 0, got {n_consumed}")
        self.n_emitted = int(n_consumed)


class ShardedEvalSampler(Sampler[int]):
    """Deterministic evaluation shard ``range(rank, n, world_size)`` (no padding, no duplicates)."""

    def __init__(self, n: int, rank: int = 0, world_size: int = 1) -> None:
        if n < 0 or not 0 <= rank < world_size:
            raise ValueError(f"invalid ShardedEvalSampler(n={n}, rank={rank}, world_size={world_size})")
        self.n, self.rank, self.world_size = int(n), int(rank), int(world_size)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, self.n, self.world_size))

    def __len__(self) -> int:
        return len(range(self.rank, self.n, self.world_size))
