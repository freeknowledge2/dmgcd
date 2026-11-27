"""Precision lock validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dmgcd.errors import EnvironmentPreconditionError
from dmgcd.precision import load_precision_lock, read_lock


def test_missing_lock_raises(tmp_path: Path) -> None:
    with pytest.raises(EnvironmentPreconditionError) as ei:
        load_precision_lock(require=True, path=tmp_path / "precision.lock.json")
    assert ei.value.exit_code == 2


def test_wrong_dtype_raises(tmp_path: Path) -> None:
    p = tmp_path / "lock.json"
    p.write_text(json.dumps({"amp_dtype": "float32"}), encoding="utf-8")
    with pytest.raises(EnvironmentPreconditionError, match="amp_dtype"):
        read_lock(p)
    with pytest.raises(EnvironmentPreconditionError):
        load_precision_lock(require=False, path=p)  # an existing invalid lock always fails


def test_bf16_lock_rejected(tmp_path: Path) -> None:
    p = tmp_path / "lock.json"
    p.write_text(json.dumps({"amp_dtype": "bfloat16"}), encoding="utf-8")
    with pytest.raises(EnvironmentPreconditionError, match="forbidden"):
        read_lock(p)


def test_corrupt_lock(tmp_path: Path) -> None:
    p = tmp_path / "lock.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(EnvironmentPreconditionError, match="parse"):
        read_lock(p)


def test_valid_lock_returns_fp16(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    p = tmp_path / "lock.json"
    p.write_text(json.dumps({"amp_dtype": "float16", "platform": "kaggle"}), encoding="utf-8")
    assert load_precision_lock(require=True, path=p) is torch.float16


def test_missing_lock_not_required(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    assert load_precision_lock(require=False, path=tmp_path / "none.json") is torch.float16
