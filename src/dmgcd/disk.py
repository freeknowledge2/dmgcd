"""Disk space helpers. Units: GB = 2**30 bytes (GiB) everywhere in dmgcd."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from dmgcd.errors import DiskBudgetError

__all__ = ["GB", "free_gb", "dir_size_gb", "require_free_gb", "require_within_budget", "KAGGLE_DATA_BUDGET_GB"]

log = logging.getLogger(__name__)

GB = 1024**3
KAGGLE_DATA_BUDGET_GB = 15.0


def _existing_ancestor(path: Path) -> Path:
    p = Path(path).absolute()
    for cand in (p, *p.parents):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no existing ancestor for {path}")


def free_gb(path: Path) -> float:
    """Return free space (GB) on the filesystem holding ``path`` or its nearest existing ancestor.

    Raises:
        FileNotFoundError: no ancestor of ``path`` exists.
        OSError: ``shutil.disk_usage`` failed.
    """
    return shutil.disk_usage(_existing_ancestor(Path(path))).free / GB


def dir_size_gb(path: Path) -> float:
    """Return the total size (GB) of regular files under ``path`` (symlinks not followed).

    Files that vanish during the walk are skipped (logged at DEBUG). A missing ``path`` yields 0.0.

    Raises:
        NotADirectoryError: ``path`` exists and is a file.
    """
    root = Path(path)
    if not root.exists():
        return 0.0
    if root.is_file():
        raise NotADirectoryError(f"dir_size_gb expects a directory, got file {root}")
    total = 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        log.debug("vanished during walk: %s", entry.path)
        except FileNotFoundError:
            log.debug("directory vanished during walk: %s", cur)
    return total / GB


def require_free_gb(path: Path, need_gb: float, *, reserve_gb: float = 0.5) -> float:
    """Ensure at least ``need_gb + reserve_gb`` GB are free at ``path``.

    Args:
        path: target file or directory (need not exist yet).
        need_gb: size of the planned write in GB.
        reserve_gb: safety margin kept free.

    Returns:
        Free space in GB before the write.

    Raises:
        DiskBudgetError: not enough free space (context: path, free_gb, need_gb, reserve_gb).
    """
    free = free_gb(path)
    if free < need_gb + reserve_gb:
        raise DiskBudgetError(
            f"not enough free disk space at {path}: free {free:.2f} GB < need {need_gb:.2f} GB + reserve {reserve_gb:.2f} GB",
            context={"path": str(path), "free_gb": free, "need_gb": need_gb, "reserve_gb": reserve_gb},
        )
    return free


def require_within_budget(directory: Path, adding_gb: float, budget_gb: float = KAGGLE_DATA_BUDGET_GB) -> float:
    """Ensure that ``dir_size_gb(directory) + adding_gb <= budget_gb``.

    Returns:
        Current size of ``directory`` in GB.

    Raises:
        DiskBudgetError: the budget would be exceeded (context: directory, used_gb, adding_gb, budget_gb).
    """
    used = dir_size_gb(directory)
    if used + adding_gb > budget_gb:
        raise DiskBudgetError(
            f"data budget exceeded for {directory}: used {used:.2f} GB + adding {adding_gb:.2f} GB > budget {budget_gb:.2f} GB",
            context={"directory": str(directory), "used_gb": used, "adding_gb": adding_gb, "budget_gb": budget_gb},
        )
    return used
