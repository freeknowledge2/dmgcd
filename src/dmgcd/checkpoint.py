"""Checkpoints for train.py: atomic save, validated load, RNG capture/restore and the run's config hash.

Checkpoints are produced by this project only and are loaded with ``weights_only=False`` (they hold
NumPy/Python RNG states). Never load a checkpoint from an untrusted source.
"""

from __future__ import annotations

import hashlib
import logging
import random
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from dmgcd import __version__
from dmgcd.config import config_hash as _dict_hash
from dmgcd.errors import ResumeError
from dmgcd.io_utils import atomic_torch_save, sha256_file
from dmgcd.platform_utils import project_root

__all__ = [
    "REQUIRED_KEYS",
    "SEMANTIC_EXCLUDE",
    "save_checkpoint",
    "load_checkpoint",
    "capture_rng_state",
    "restore_rng_state",
    "config_hash",
    "code_version",
]

log = logging.getLogger(__name__)

REQUIRED_KEYS = (
    "model", "optimizer", "scheduler", "scaler", "step", "best_metric", "best_step", "best_split", "rng",
    "sampler_state", "aug_state", "config", "config_hash", "code_version", "precision_lock", "provenance",
)
SEMANTIC_EXCLUDE = frozenset({
    "run_dir", "device", "num_workers", "procs_per_node", "time_budget_h", "resume", "resume_from_input",
    "log_every", "tiles_root", "eval_every_wall_min",
})


def save_checkpoint(path: Path, state: Mapping[str, Any]) -> Path:
    """Atomically write ``state`` (must contain :data:`REQUIRED_KEYS`) with ``atomic_torch_save``.

    Raises:
        ResumeError: required keys missing (the list is in the message) — a checkpoint that could not
            be resumed is never written.
    """
    missing = [k for k in REQUIRED_KEYS if k not in state]
    if missing:
        raise ResumeError(f"refusing to write checkpoint {path}: missing keys {missing}", context={"path": str(path), "missing": missing})
    return atomic_torch_save(dict(state), Path(path))


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load and validate a checkpoint written by :func:`save_checkpoint`.

    Raises:
        ResumeError: file missing, unreadable/corrupt (context: path, error) or keys missing (list).
    """
    path = Path(path)
    if not path.is_file():
        raise ResumeError(f"checkpoint not found: {path}", context={"path": str(path)})
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # noqa: BLE001 - any unpickling/zip error means a corrupt file
        raise ResumeError(f"corrupt or unreadable checkpoint {path}: {type(exc).__name__}: {exc}", context={"path": str(path), "error": repr(exc)}) from exc
    if not isinstance(state, dict):
        raise ResumeError(f"checkpoint {path} holds {type(state).__name__}, expected dict", context={"path": str(path)})
    missing = [k for k in REQUIRED_KEYS if k not in state]
    if missing:
        raise ResumeError(f"checkpoint {path} lacks keys {missing}", context={"path": str(path), "missing": missing})
    return state


def capture_rng_state() -> dict[str, Any]:
    """Python, NumPy, torch CPU and (if available) all CUDA generator states."""
    state: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Inverse of :func:`capture_rng_state`; CUDA states are restored only when CUDA exists.

    Raises:
        ResumeError: malformed state.
    """
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"].cpu())
        if torch.cuda.is_available() and "torch_cuda" in state:
            cuda_states = list(state["torch_cuda"])
            n = min(len(cuda_states), torch.cuda.device_count())
            if n < len(cuda_states):
                log.warning("checkpoint has %d CUDA RNG states, %d device(s) visible: restoring the first %d", len(cuda_states), n, n)
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states[:n]])
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ResumeError(f"cannot restore RNG state: {exc}", context={"keys": sorted(state)}) from exc


def config_hash(cfg: Mapping[str, Any], manifest: Path, splits_file: Path, amp_dtype: str | None) -> str:
    """SHA-256 over hash(config - SEMANTIC_EXCLUDE), sha256(manifest_tiles), sha256(splits_bright.yaml) and
    the precision lock's ``amp_dtype``.

    Raises:
        FileNotFoundError: manifest or splits file missing.
    """
    parts = [
        _dict_hash(dict(cfg), exclude=set(SEMANTIC_EXCLUDE)),
        sha256_file(Path(manifest)),
        sha256_file(Path(splits_file)),
        str(amp_dtype),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def code_version() -> str:
    """``git rev-parse HEAD`` of the repository (``+dirty`` with uncommitted changes), else ``__version__``."""
    root = project_root()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            return __version__
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True, timeout=10)
        return head.stdout.strip() + ("+dirty" if dirty.returncode == 0 and dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("git unavailable (%s): using package version", exc)
        return __version__
