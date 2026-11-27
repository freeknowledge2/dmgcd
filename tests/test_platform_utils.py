"""Platform detection, shutdown handlers and platform-dependent CLI behaviour (local mode)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

import pytest

from dmgcd import platform_utils as pu
from dmgcd.seed import seed_everything


def test_cpu_count_effective_positive() -> None:
    n = pu.cpu_count_effective()
    assert isinstance(n, int) and n >= 1
    if hasattr(os, "sched_getaffinity"):
        assert n == len(os.sched_getaffinity(0))


def test_cpu_count_without_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    assert pu.cpu_count_effective() == 3


def test_is_kaggle_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert pu.is_kaggle() and pu.platform_name() == "kaggle"
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    monkeypatch.setattr(pu, "KAGGLE_WORKING", Path("/definitely/not/here"))
    assert not pu.is_kaggle()


def test_shutdown_handlers_idempotent_and_once() -> None:
    pu._reset_shutdown_handlers()
    calls: list[int] = []

    def cb() -> None:
        calls.append(1)

    try:
        names = pu.register_shutdown_handlers(cb)
        assert "SIGINT" in names
        if hasattr(signal, "SIGTERM"):
            assert "SIGTERM" in names
        if hasattr(signal, "SIGBREAK"):
            assert "SIGBREAK" in names
        assert pu.register_shutdown_handlers(cb) == names  # idempotent
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)
        assert calls == [1] and pu.shutdown_requested()
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGINT, None)
        assert calls == [1]  # never twice
    finally:
        pu._reset_shutdown_handlers()


def test_project_root(repo_root: Path) -> None:
    assert (pu.project_root() / "configs").is_dir()


def test_seed_everything_reproducible() -> None:
    import numpy as np

    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    assert (np.random.rand(3) == a).all()
    with pytest.raises(ValueError):
        seed_everything(-1)


def test_kernel_gate_local_skip(tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    pytest.importorskip("torch")
    import torch

    if torch.cuda.is_available() and os.name != "nt":
        pytest.skip("CUDA Linux host: gate actually runs")
    res = subprocess.run([python, "-m", "dmgcd.kernel_gate", "--out", str(tmp_path)], env=subprocess_env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    gate = json.loads((tmp_path / "kernel_gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "SKIPPED_PLATFORM" and gate["binding"] is False and gate["model_b"] == "crossattn_unet"


def test_env_audit_local_mode(tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    pytest.importorskip("torch")
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA host: full audit is exercised on Kaggle")
    env = dict(subprocess_env)
    env.pop("KAGGLE_KERNEL_RUN_TYPE", None)
    env["DMGCD_PRECISION_LOCK"] = str(tmp_path / "precision.lock.json")
    res = subprocess.run([python, "-m", "dmgcd.env_audit", "--out", str(tmp_path)], env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    audit = json.loads((tmp_path / "env_audit.json").read_text(encoding="utf-8"))
    assert audit["gpu"]["status"] == "skipped_no_cuda"
    assert audit["status"] == "LOCAL_NO_CUDA"
    assert not (tmp_path / "precision.lock.json").exists()
    assert audit["cpu"]["effective"] >= 1


@pytest.mark.gpu
@pytest.mark.kaggle
def test_kaggle_has_two_t4() -> None:
    import torch

    assert torch.cuda.device_count() == 2
    assert torch.cuda.get_device_capability(0) == (7, 5)
