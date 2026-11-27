"""Disk helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from dmgcd import disk
from dmgcd.errors import DiskBudgetError


def test_free_gb_for_missing_subpath(tmp_path: Path) -> None:
    assert disk.free_gb(tmp_path / "does" / "not" / "exist") > 0


def test_dir_size_gb(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f1").write_bytes(b"x" * 1024)
    (tmp_path / "f2").write_bytes(b"y" * 2048)
    assert disk.dir_size_gb(tmp_path) == pytest.approx(3072 / disk.GB)
    assert disk.dir_size_gb(tmp_path / "missing") == 0.0
    with pytest.raises(NotADirectoryError):
        disk.dir_size_gb(tmp_path / "f2")


def test_require_free_gb(tmp_path: Path) -> None:
    free = disk.require_free_gb(tmp_path, 0.0, reserve_gb=0.0)
    assert free > 0
    with pytest.raises(DiskBudgetError) as ei:
        disk.require_free_gb(tmp_path, 1e9)
    assert ei.value.exit_code == 5
    assert ei.value.context["need_gb"] == 1e9


def test_require_within_budget(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"z" * 4096)
    assert disk.require_within_budget(tmp_path, 0.0, budget_gb=1.0) > 0
    with pytest.raises(DiskBudgetError):
        disk.require_within_budget(tmp_path, 2.0, budget_gb=1.0)
