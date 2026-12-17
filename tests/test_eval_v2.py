"""CPU tests of eval_v2: count aggregation, DDP (gloo) == single process, access lock in the CLI, log lock."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bright_raw_synth import make_bright_raw
from dmgcd.access_lock import exclusive_log
from dmgcd.errors import DataLeakError
from dmgcd.metrics_v2 import EventAccumulator, event_table, macro_summary
from dmgcd.v2.models import BrightUNetV2
from dmgcd.v2.evaluate import summarise, tile_record

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _drop_checkpoints(tmp_path: Path):  # noqa: ANN202 - pytest fixture
    """Delete checkpoints after each test: UNet checkpoints with optimizer state are ~0.4 GB each and would otherwise
    accumulate in pytest's retained tmp directories and starve later disk-budget tests of the suite."""
    yield
    for p in tmp_path.rglob("*.pt"):
        p.unlink(missing_ok=True)


def test_tile_records_match_direct_accumulator() -> None:
    rng = np.random.default_rng(3)
    recs, acc = [], EventAccumulator()
    for k in range(6):
        gt = np.zeros((40, 40), np.uint8)
        for _ in range(5):
            y, x = rng.integers(0, 30, 2)
            gt[y:y + 6, x:x + 6] = rng.integers(1, 4)
        gt[0, :5] = 255
        pred = rng.integers(0, 4, (40, 40)).astype(np.uint8)
        ev = "a" if k < 3 else "b"
        recs.append(tile_record(f"{ev}_{k}", ev, gt, pred))
        acc.add(ev, gt, pred)
    s = summarise(recs, min_components=2)
    direct = macro_summary(event_table(acc, min_components=2))
    for key, val in direct.items():
        got = s["macro"][key]
        assert got == val or (isinstance(val, float) and np.isnan(val) and np.isnan(got)), key


def _fixture(tmp: Path) -> tuple[Path, Path]:
    ids = make_bright_raw(tmp / "bright", {"turkey-earthquake": 3, "noto-earthquake": 2}, size=64, seed=5)
    (tmp / "val.txt").write_text("\n".join(ids), encoding="utf-8")  # 5 tiles: odd count across 2 ranks
    torch.manual_seed(0)
    ck = tmp / "ck.pt"
    torch.save({"model": BrightUNetV2().state_dict(), "config": {"model": "bright_unet"}, "config_hash": "testhash", "step": 0}, ck)
    pol = json.loads((ROOT / "configs" / "v2" / "access_policy.json").read_text(encoding="utf-8"))
    pol["protected_events"]["fold_B"] = ["haiti-earthquake"]
    (tmp / "policy.json").write_text(json.dumps(pol), encoding="utf-8")
    return ck, tmp / "val.txt"


def _eval(tmp: Path, ck: Path, lst: Path, out: str, *, split: str = "val_iid", purpose: str = "monitoring",
          nproc: int = 1, policy: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    base = ["-m", "dmgcd.v2.evaluate", "--checkpoint", str(ck), "--data-root", str(tmp / "bright"), "--split-list", str(lst),
            "--split-name", split, "--purpose", purpose, "--policy", str(policy or tmp / "policy.json"), "--phase", "campaign1", "--access-log", str(tmp / "access.jsonl"),
            "--min-components", "1", "--batch-size", "2", "--num-workers", "0", "--device", "cpu", "--out", str(tmp / out)]
    cmd = [sys.executable, *base] if nproc == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                      "--nproc_per_node", str(nproc), *base]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, cwd=ROOT)


def test_ddp_eval_equals_single_process(tmp_path: Path) -> None:
    ck, lst = _fixture(tmp_path)
    one = _eval(tmp_path, ck, lst, "one")
    assert one.returncode == 0, one.stderr[-3000:]
    two = _eval(tmp_path, ck, lst, "two", nproc=2)
    assert two.returncode == 0, two.stderr[-3000:]
    assert (tmp_path / "one" / "per_tile_counts.csv").read_text() == (tmp_path / "two" / "per_tile_counts.csv").read_text()
    s1 = json.loads((tmp_path / "one" / "eval_summary.json").read_text())
    s2 = json.loads((tmp_path / "two" / "eval_summary.json").read_text())
    assert s1["macro"] == s2["macro"] and s1["n_tiles"] == s2["n_tiles"] == 5


def test_cli_refuses_protected_and_unknown_splits(tmp_path: Path) -> None:
    ck, lst = _fixture(tmp_path)
    r = _eval(tmp_path, ck, lst, "fb", split="fold_B", purpose="monitoring")
    assert r.returncode == 3, r.stderr[-2000:]
    r = _eval(tmp_path, ck, lst, "unk", split="la2025_holdout", purpose="final_confirmation")
    assert r.returncode == 3, r.stderr[-2000:]
    r = _eval(tmp_path, ck, lst, "sel", split="ood_test", purpose="checkpoint_selection")
    assert r.returncode == 3, r.stderr[-2000:]


def test_exclusive_log_blocks_second_writer(tmp_path: Path) -> None:
    log = tmp_path / "access.jsonl"
    with exclusive_log(log):
        with pytest.raises(DataLeakError):
            with exclusive_log(log, timeout_s=0.3):
                pass
    with exclusive_log(log, timeout_s=0.3):  # released after the block
        pass
    lock = Path(str(log) + ".lock")
    lock.write_text("123\n")
    os.utime(lock, (0, 0))  # stale lock from a killed process
    with exclusive_log(log, timeout_s=0.3, stale_s=1.0):
        pass


def test_cli_event_content_lock(tmp_path: Path) -> None:
    ck, lst = _fixture(tmp_path)
    r = _eval(tmp_path, ck, lst, "pend", policy=ROOT / "configs" / "v2" / "access_policy.json")
    assert r.returncode == 3, r.stderr[-2000:]  # fold_B composition pending -> fail closed
    pol = json.loads((tmp_path / "policy.json").read_text())
    pol["protected_events"]["fold_B"] = ["noto-earthquake"]  # one of the evaluated events
    (tmp_path / "p2.json").write_text(json.dumps(pol))
    r = _eval(tmp_path, ck, lst, "leak", policy=tmp_path / "p2.json")
    assert r.returncode == 3, r.stderr[-2000:]
