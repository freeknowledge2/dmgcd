"""Reproducibility helpers (Python, NumPy, torch) — torch is imported lazily and is optional."""

from __future__ import annotations

import logging
import os
import random
from typing import Any

import numpy as np

__all__ = ["seed_everything", "seed_worker"]

log = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """Seed ``random``, NumPy and (if installed) torch on CPU and all CUDA devices.

    With ``deterministic=True`` also sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8``,
    ``torch.use_deterministic_algorithms(True, warn_only=True)``, ``cudnn.deterministic=True`` and
    ``cudnn.benchmark=False``; otherwise ``cudnn.benchmark=True`` (faster on fixed 512² tiles).
    ``PYTHONHASHSEED`` is exported for child processes (it cannot change the current interpreter).

    Args:
        seed: non-negative integer < 2**32.
        deterministic: request deterministic kernels.

    Returns:
        Dict describing what was seeded (``{"seed", "deterministic", "torch": bool, "cuda_devices": int}``).

    Raises:
        ValueError: seed out of range.
    """
    if not (0 <= int(seed) < 2**32):
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    info: dict[str, Any] = {"seed": seed, "deterministic": deterministic, "torch": False, "cuda_devices": 0}
    try:
        import torch
    except ImportError:
        log.debug("torch not installed; seeded random and numpy only")
        return info
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    info["torch"] = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        info["cuda_devices"] = torch.cuda.device_count()
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    return info


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` (module-level, picklable on Windows spawn).

    Derives NumPy/``random`` seeds from ``torch.initial_seed()`` so each worker differs but is
    reproducible.
    """
    import torch

    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
