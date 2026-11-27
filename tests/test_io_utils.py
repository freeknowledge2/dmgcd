"""Atomic writes, Windows replace retry, hashing, JSONL robustness."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from dmgcd import io_utils
from dmgcd.logging_utils import JsonlWriter, read_jsonl


def test_atomic_write_bytes_and_no_tmp_left(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "a.bin"
    io_utils.atomic_write_bytes(p, b"hello")
    assert p.read_bytes() == b"hello"
    io_utils.atomic_write_bytes(p, b"world")
    assert p.read_bytes() == b"world"
    assert not io_utils.tmp_path_for(p).exists()


def test_atomic_write_text_keeps_lf(tmp_path: Path) -> None:
    p = tmp_path / "t.txt"
    io_utils.atomic_write_text(p, "a\nb\nżółw\n")
    assert p.read_bytes() == "a\nb\nżółw\n".encode("utf-8")


def test_atomic_write_json_strict(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    io_utils.atomic_write_json(p, {"a": float("inf"), "p": Path("q")})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": None, "p": "q"}
    with pytest.raises(ValueError):
        io_utils.atomic_write_json(p, {"a": float("nan")}, sanitize=False)
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": None, "p": "q"}  # old content intact
    assert not io_utils.tmp_path_for(p).exists()


def test_replace_retry_on_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    real = os.replace

    def flaky(src: str, dst: str) -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked by antivirus")
        real(src, dst)

    monkeypatch.setattr(io_utils, "is_windows", lambda: True)
    monkeypatch.setattr(io_utils.os, "replace", flaky)
    monkeypatch.setattr(io_utils, "_BACKOFF_S", 0.001)
    p = tmp_path / "r.txt"
    io_utils.atomic_write_text(p, "ok")
    assert p.read_text(encoding="utf-8") == "ok"
    assert calls["n"] == 3


def test_replace_gives_up_after_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def always(src: str, dst: str) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(io_utils, "is_windows", lambda: True)
    monkeypatch.setattr(io_utils.os, "replace", always)
    monkeypatch.setattr(io_utils, "_BACKOFF_S", 0.001)
    p = tmp_path / "r.txt"
    with pytest.raises(PermissionError, match="5 attempt"):
        io_utils.atomic_write_text(p, "x")
    assert not io_utils.tmp_path_for(p).exists()


def test_sha256_file(tmp_path: Path) -> None:
    p = tmp_path / "h.bin"
    data = os.urandom(3 * 1024 * 1024 + 7)
    p.write_bytes(data)
    assert io_utils.sha256_file(p, chunk_size=65536) == hashlib.sha256(data).hexdigest()


def test_atomic_torch_save_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    p = tmp_path / "ckpt.pt"
    obj = {"w": torch.arange(10, dtype=torch.float32), "step": 3}
    io_utils.atomic_torch_save(obj, p)
    assert not p.with_suffix(".pt.tmp").exists()
    loaded = torch.load(p, weights_only=True)
    assert loaded["step"] == 3 and torch.equal(loaded["w"], obj["w"])


def test_large_write_checks_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dmgcd import disk
    from dmgcd.errors import DiskBudgetError

    monkeypatch.setattr(io_utils, "LARGE_WRITE_BYTES", 10)
    monkeypatch.setattr(disk, "free_gb", lambda path: 0.0)
    with pytest.raises(DiskBudgetError):
        io_utils.atomic_write_bytes(tmp_path / "big.bin", b"x" * 100)


def test_jsonl_truncated_last_line(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    with JsonlWriter(p) as w:
        w.write({"step": 1})
        w.write({"step": 2})
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"step": 3, "lo')
    recs = list(read_jsonl(p))
    assert [r["step"] for r in recs] == [1, 2]
    assert all("ts" in r for r in recs)
