"""measure_throughput: warmup is timed separately from the measured repeats."""
from __future__ import annotations

import itertools

import torch

from dmgcd.data.smoke_data import measure_throughput


def _batches(batch_size: int = 4):
    b = {"pre": torch.zeros(batch_size, 3, 8, 8, dtype=torch.uint8), "post": torch.zeros(batch_size, 1, 8, 8, dtype=torch.uint8),
         "mask": torch.zeros(batch_size, 8, 8, dtype=torch.int64)}
    return itertools.repeat(b)


def test_measure_throughput_reports_warmup_separately() -> None:
    r = measure_throughput(_batches(), batches=3, warmup=2, repeats=2, aug=None, device=torch.device("cpu"))
    assert len(r["runs_tiles_per_s"]) == 2
    assert r["warmup"] == 2 and r["warmup_s"] >= 0.0
    assert r["warmup_tiles_per_s"] is None or r["warmup_tiles_per_s"] > 0


def test_measure_throughput_without_warmup() -> None:
    r = measure_throughput(_batches(), batches=1, warmup=0, repeats=1, aug=None, device=torch.device("cpu"))
    assert r["warmup_tiles_per_s"] is None
    assert r["median_tiles_per_s"] > 0
