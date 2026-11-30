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


@pytest.fixture(scope="session")
def synth_tiles(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-wide synthetic Stage 1 output (32 px tiles, several shards, stats.json, meta/ inside).

    Treat as read-only; copy it before modifying files.
    """
    from bright_synth import EventSpec, make_synth_bright, run_pipeline

    events = {
        "alpha-quake": EventSpec("earthquake", 4, 3, origin=(500000.0, 5000000.0)),
        "gamma-fire": EventSpec("wildfire", 3, 3, origin=(600000.0, 5100000.0)),
        "delta-quake": EventSpec("earthquake", 2, 1, origin=(700000.0, 5200000.0)),
        "eps-fire": EventSpec("wildfire", 1, 2, origin=(710000.0, 5200000.0)),
        "zeta-war": EventSpec("conflict", 2, 1, origin=(720000.0, 5200000.0)),
    }
    root = tmp_path_factory.mktemp("synth_tiles")
    sb = make_synth_bright(root, events, config_overrides={"shard_target_gb": 0.00005, "include_restricted": True})
    run_pipeline(sb)
    (sb.tiles_dir / "meta").mkdir(exist_ok=True)
    for f in sb.meta_dir.iterdir():
        (sb.tiles_dir / "meta" / f.name).write_bytes(f.read_bytes())
    return sb.tiles_dir


@pytest.fixture(scope="session")
def stage5_runs(tmp_path_factory: pytest.TempPathFactory, synth_tiles: Path) -> Path:
    """Runs root with two finished 20-iteration CPU runs ``M_s0`` / ``M_s1`` (best.pt on val_iid, last.pt).

    Treat as read-only; copy a run before modifying it.
    """
    from dmgcd.train import main as train_main
    from train_helpers import train_args, write_train_config

    root = tmp_path_factory.mktemp("stage5_runs")
    cfg = write_train_config(root / "cfg", synth_tiles, max_iters=20, eval_every=10)
    for seed in (0, 1):
        assert train_main(train_args(cfg, root / f"M_s{seed}", seed=seed)) == 0
    return root
