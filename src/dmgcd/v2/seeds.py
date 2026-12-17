"""Deterministic seed derivation for DMGCD 2.0 runs.

Every random stream of a run (model init, sampler permutation of an epoch, augmentation of one sample, evaluation
order) gets its own seed derived from the run's base seed and a tuple of keys by SHA-256. Streams are therefore
independent of each other, independent of the number of DataLoader workers and of the rank layout, and an
interrupted run that resumes at (epoch, position) draws exactly the same samples and augmentations as an
uninterrupted run.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["derive_seed", "rng_for"]


def derive_seed(base: int, *keys: object) -> int:
    """Return a seed in ``[0, 2**32)`` from ``base`` and ``keys`` (stable across platforms and Python versions).

    Args:
        base: run seed, integer in ``[0, 2**32)``.
        keys: any values with a stable ``str`` (ints, strings), e.g. ``("aug", epoch, index)``.

    Raises:
        ValueError: ``base`` outside ``[0, 2**32)``.
    """
    if not (0 <= int(base) < 2**32):
        raise ValueError(f"base seed must be in [0, 2**32), got {base}")
    payload = "|".join([str(int(base))] + [str(k) for k in keys]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def rng_for(base: int, *keys: object) -> np.random.Generator:
    """NumPy ``Generator`` (PCG64) seeded with :func:`derive_seed`."""
    return np.random.default_rng(derive_seed(base, *keys))
