"""checkpoint.py units and the bit-exact CPU resume: 20 iterations straight == 10 + new process + 10."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from dmgcd.checkpoint import REQUIRED_KEYS, capture_rng_state, config_hash, load_checkpoint, restore_rng_state, save_checkpoint
from dmgcd.errors import ResumeError
from train_helpers import train_args, write_train_config


def _full_state() -> dict[str, object]:
    return {k: None for k in REQUIRED_KEYS} | {"step": 3, "model": {"w": torch.ones(2)}}


def test_save_load_roundtrip_and_errors(tmp_path: Path) -> None:
    p = save_checkpoint(tmp_path / "last.pt", _full_state())
    st = load_checkpoint(p)
    assert st["step"] == 3 and torch.equal(st["model"]["w"], torch.ones(2))
    with pytest.raises(ResumeError, match="missing keys"):
        save_checkpoint(tmp_path / "bad.pt", {"model": {}})
    torch.save({"model": {}}, tmp_path / "partial.pt")
    with pytest.raises(ResumeError, match="lacks keys") as ei:
        load_checkpoint(tmp_path / "partial.pt")
    assert "optimizer" in ei.value.context["missing"]
    (tmp_path / "corrupt.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ResumeError, match="corrupt") as ei2:
        load_checkpoint(tmp_path / "corrupt.pt")
    assert ei2.value.context["path"].endswith("corrupt.pt") and ei2.value.exit_code == 6
    with pytest.raises(ResumeError, match="not found"):
        load_checkpoint(tmp_path / "nope.pt")


def test_rng_roundtrip() -> None:
    st = capture_rng_state()
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    restore_rng_state(st)
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == a
    with pytest.raises(ResumeError):
        restore_rng_state({"python": None})


def test_config_hash_semantics(tmp_path: Path) -> None:
    m, s = tmp_path / "m.parquet", tmp_path / "s.yaml"
    m.write_bytes(b"manifest")
    s.write_bytes(b"splits")
    base = {"encoder": "resnet34", "run_dir": "a", "device": "cuda:0", "num_workers": 2, "log_every": 50, "tiles_root": "/x"}
    h = config_hash(base, m, s, "float16")
    assert h == config_hash({**base, "run_dir": "b", "device": "cpu", "num_workers": 0, "log_every": 10, "tiles_root": "/y"}, m, s, "float16")
    assert h != config_hash({**base, "encoder": "resnet18"}, m, s, "float16")
    assert h != config_hash(base, m, s, "float32")
    s.write_bytes(b"splits v2")
    assert h != config_hash(base, m, s, "float16")


def _run(python: str, env: dict[str, str], args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([python, "-m", "dmgcd.train", *args], env=env, capture_output=True, text=True, timeout=600)


def test_bitwise_resume_cpu(synth_tiles: Path, tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=20)
    straight, split = tmp_path / "straight", tmp_path / "split"
    p = _run(python, subprocess_env, train_args(cfg, straight))
    assert p.returncode == 0, p.stderr[-3000:]
    p1 = _run(python, subprocess_env, train_args(cfg, split, "--stop-after", "10"))
    assert p1.returncode == 0, p1.stderr[-3000:]
    assert json.loads((split / "run_state.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    assert torch.load(split / "last.pt", weights_only=False)["step"] == 10
    p2 = _run(python, subprocess_env, train_args(cfg, split, "--resume", "auto"))
    assert p2.returncode == 0, p2.stderr[-3000:]
    a = torch.load(straight / "last.pt", weights_only=False)
    b = torch.load(split / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 20
    assert a["model"].keys() == b["model"].keys()
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for key in sa[i]:
            assert torch.equal(torch.as_tensor(sa[i][key]), torch.as_tensor(sb[i][key])), (i, key)
    assert a["scheduler"]["last_epoch"] == b["scheduler"]["last_epoch"]
    assert a["sampler_state"] == b["sampler_state"]
    assert json.loads((split / "run_state.json").read_text(encoding="utf-8"))["status"] == "completed"
    steps = [json.loads(x)["step"] for x in (split / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(x)["type"] == "train"]
    assert steps == sorted(set(steps)) == [5, 10, 15, 20]
    p3 = _run(python, subprocess_env, train_args(cfg, split, "--resume", "auto"))
    assert p3.returncode == 0 and "already completed" in p3.stdout + p3.stderr
