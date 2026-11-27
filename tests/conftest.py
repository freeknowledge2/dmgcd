"""Shared pytest fixtures and marker handling for dmgcd."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _is_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or (os.name != "nt" and Path("/kaggle/working").is_dir())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip gpu/kaggle tests automatically when the hardware/runtime is absent."""
    skip_gpu = pytest.mark.skip(reason="no CUDA device")
    skip_kaggle = pytest.mark.skip(reason="not running on Kaggle")
    cuda = _has_cuda()
    kaggle = _is_kaggle()
    for item in items:
        if "gpu" in item.keywords and not cuda:
            item.add_marker(skip_gpu)
        if "kaggle" in item.keywords and not kaggle:
            item.add_marker(skip_kaggle)


@pytest.fixture
def repo_root() -> Path:
    """Repository root (holds pyproject.toml and configs/)."""
    return REPO_ROOT


@pytest.fixture
def subprocess_env() -> dict[str, str]:
    """Environment for ``sys.executable -m`` subprocesses: tests dir on PYTHONPATH, root pinned."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS_DIR), str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")])
    env["DMGCD_ROOT"] = str(REPO_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@pytest.fixture
def python() -> str:
    """Current interpreter."""
    return sys.executable
