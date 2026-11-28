"""tile_weights, InfiniteWeightedSampler (bit-exact resume, rank sharding) and ShardedEvalSampler."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from dmgcd.data.samplers import InfiniteWeightedSampler, ShardedEvalSampler, tile_weights


def _take(sampler: InfiniteWeightedSampler, n: int) -> list[int]:
    return list(itertools.islice(iter(sampler), n))


def test_tile_weights_formula() -> None:
    df = pd.DataFrame({"px_1": [0, 5, 0, 3, 0], "px_2": [0, 0, 2, 1, 0], "px_3": [0, 0, 0, 4, 9]})
    w = tile_weights(df, base_empty=0.2, base_bldg=1.0, alpha_damage=2.0)
    assert w.tolist() == [0.2, 1.0, 3.0, 3.0, 3.0]
    with pytest.raises(ValueError):
        tile_weights(df, base_empty=0.0)


@pytest.mark.parametrize("world_size,rank", [(1, 0), (2, 1), (3, 2)])
def test_resume_is_bit_exact(world_size: int, rank: int) -> None:
    w = np.random.default_rng(0).uniform(0.1, 3.0, 50)
    cont = InfiniteWeightedSampler(w, seed=7, rank=rank, world_size=world_size, chunk=97)
    first = _take(cont, 1000)
    state = cont.state_dict()
    assert state == {"seed": 7, "rank": rank, "world_size": world_size, "n_emitted": 1000}
    expected = _take(cont, 1000)
    resumed = InfiniteWeightedSampler(w, seed=7, rank=rank, world_size=world_size, chunk=97)
    resumed.load_state_dict(state)
    assert _take(resumed, 1000) == expected
    assert first != expected
    with pytest.raises(ValueError, match="seed"):
        InfiniteWeightedSampler(w, seed=8, rank=rank, world_size=world_size).load_state_dict(state)


def test_ranks_partition_the_global_stream() -> None:
    w = np.ones(20)
    glob = _take(InfiniteWeightedSampler(w, seed=3, chunk=64), 300)
    r0 = _take(InfiniteWeightedSampler(w, seed=3, rank=0, world_size=2, chunk=64), 150)
    r1 = _take(InfiniteWeightedSampler(w, seed=3, rank=1, world_size=2, chunk=64), 150)
    assert glob[0::2] == r0 and glob[1::2] == r1


def test_weights_drive_frequencies_and_rewind() -> None:
    w = np.array([0.0, 1.0, 3.0])
    s = InfiniteWeightedSampler(w, seed=0, chunk=4096)
    draws = np.array(_take(s, 20000))
    assert (draws != 0).all()
    ratio = (draws == 2).mean() / (draws == 1).mean()
    assert 2.7 < ratio < 3.3
    s.rewind_to(10)
    fresh = InfiniteWeightedSampler(w, seed=0, chunk=4096)
    assert _take(s, 50) == _take(fresh, 60)[10:]
    with pytest.raises(ValueError):
        InfiniteWeightedSampler(np.zeros(3), seed=0)
    with pytest.raises(ValueError):
        InfiniteWeightedSampler(w, seed=0, rank=2, world_size=2)


def test_sharded_eval_sampler() -> None:
    shards = [list(ShardedEvalSampler(10, r, 3)) for r in range(3)]
    assert sorted(sum(shards, [])) == list(range(10))
    assert [len(ShardedEvalSampler(10, r, 3)) for r in range(3)] == [4, 3, 3]
    assert list(ShardedEvalSampler(2, 2, 3)) == []
    with pytest.raises(ValueError):
        ShardedEvalSampler(5, 3, 3)
