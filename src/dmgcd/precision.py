"""Precision lock: dmgcd trains in FP16 autocast only (T4 / sm_75 has no native bfloat16 or TF32).

``configs/precision.lock.json`` is written by ``python -m dmgcd.env_audit`` on Kaggle after measuring
FP32/FP16/bfloat16 throughput. Training code calls :func:`load_precision_lock` and uses the returned
dtype in ``torch.autocast(device_type="cuda", dtype=...)``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from dmgcd.errors import EnvironmentPreconditionError
from dmgcd.platform_utils import project_root

__all__ = ["LOCK_RELPATH", "ALLOWED_AMP_DTYPE", "FORBIDDEN_AMP_DTYPES", "lock_path", "read_lock", "load_precision_lock"]

log = logging.getLogger(__name__)

LOCK_RELPATH = Path("configs") / "precision.lock.json"
ALLOWED_AMP_DTYPE = "float16"
FORBIDDEN_AMP_DTYPES = ("bfloat16",)


def lock_path() -> Path:
    """Return the lock path: env ``DMGCD_PRECISION_LOCK`` or ``<project_root>/configs/precision.lock.json``."""
    env = os.environ.get("DMGCD_PRECISION_LOCK")
    return Path(env) if env else project_root() / LOCK_RELPATH


def read_lock(path: Path | None = None) -> dict[str, Any]:
    """Read and validate the lock JSON.

    Returns:
        The lock dictionary.

    Raises:
        EnvironmentPreconditionError: file missing, invalid JSON, not a mapping, or
            ``amp_dtype != "float16"``.
    """
    p = Path(path) if path is not None else lock_path()
    if not p.is_file():
        raise EnvironmentPreconditionError(
            f"precision lock not found: {p} (run `python -m dmgcd.env_audit --out reports` on Kaggle T4x2)",
            context={"path": str(p)},
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentPreconditionError(f"cannot parse precision lock {p}: {exc}", context={"path": str(p)}) from exc
    if not isinstance(data, dict):
        raise EnvironmentPreconditionError(f"precision lock {p} must be a JSON object", context={"path": str(p)})
    amp = data.get("amp_dtype")
    if amp != ALLOWED_AMP_DTYPE:
        raise EnvironmentPreconditionError(
            f"precision lock {p}: amp_dtype={amp!r}, expected {ALLOWED_AMP_DTYPE!r}"
            + (" (bfloat16 is emulated on sm_75 and forbidden)" if amp in FORBIDDEN_AMP_DTYPES else ""),
            context={"path": str(p), "amp_dtype": amp, "expected": ALLOWED_AMP_DTYPE},
        )
    return data


def load_precision_lock(require: bool = True, path: Path | None = None) -> Any:
    """Return ``torch.float16`` after validating the precision lock.

    Args:
        require: when ``True`` a missing lock raises; when ``False`` a missing lock only logs a
            WARNING (local CPU development). An existing but invalid lock ALWAYS raises.
        path: explicit lock path (defaults to :func:`lock_path`).

    Returns:
        ``torch.float16`` (``torch`` is imported lazily).

    Raises:
        EnvironmentPreconditionError: missing lock (with ``require=True``), unparsable lock or
            ``amp_dtype != "float16"`` (exit code 2).
        ImportError: torch is not installed.
    """
    p = Path(path) if path is not None else lock_path()
    if p.is_file() or require:
        read_lock(p)
    else:
        log.warning("precision lock %s missing (require=False): assuming float16", p)
    import torch

    return torch.float16
