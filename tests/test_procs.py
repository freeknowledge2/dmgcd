"""GpuSlotRunner / launch_two with dummy jobs; static guard: no Popen( outside procs.py (and the audits)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from dmgcd import launch_two
from dmgcd.platform_utils import _reset_shutdown_handlers
from dmgcd.procs import GpuJob, GpuSlotRunner

SRC = Path(__file__).resolve().parents[1] / "src" / "dmgcd"
TESTS = Path(__file__).resolve().parent
ALLOWED_POPEN = {"procs.py", "env_audit.py", "kernel_gate.py"}


@pytest.fixture(autouse=True)
def _reset_handlers():
    yield
    _reset_shutdown_handlers()


def _wait_for(path: Path, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > end:
            raise AssertionError(f"{path} did not appear within {timeout} s")
        time.sleep(0.05)


def _job(name: str, run_dir: Path, gpu: int, code: int, sleep: float) -> GpuJob:
    return GpuJob(name=name, argv=["dummy_job", "--code", str(code), "--sleep", str(sleep), "--run-dir", str(run_dir)], run_dir=run_dir, gpu_ids=(gpu,))


def test_static_no_popen_outside_procs() -> None:
    hits = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if p.name not in ALLOWED_POPEN and "Popen(" in p.read_text(encoding="utf-8")]
    assert not hits, f"subprocess.Popen used outside procs.py: {hits}"


def test_runner_slots_args_and_exit_codes(tmp_path: Path, subprocess_env: dict[str, str]) -> None:
    runner = GpuSlotRunner(num_slots=2, workers_per_proc=2, env={"PYTHONPATH": subprocess_env["PYTHONPATH"]})
    runner.start(_job("a", tmp_path / "a", 0, 3, 0.3))
    assert runner.free_slots() == [1]
    with pytest.raises(ValueError, match="no free slot"):
        runner.start(_job("c", tmp_path / "c", 0, 0, 0.0))
    runner.start(_job("b", tmp_path / "b", 1, 0, 0.1))
    with pytest.raises(ValueError, match="use_torchrun"):
        runner.start(GpuJob(name="d", argv=["dummy_job"], run_dir=tmp_path / "d", gpu_ids=(0, 1)))
    results = []
    end = time.monotonic() + 60
    while runner.running and time.monotonic() < end:
        results += runner.poll()
        time.sleep(0.05)
    codes = {r.name: r.exit_code for r in results}
    assert codes == {"a": 3, "b": 0} and max(codes.values()) == 3
    info = json.loads((tmp_path / "b" / "argv.json").read_text(encoding="utf-8"))
    assert info["cuda_visible_devices"] == "1"
    assert info["extra"] == ["--device", "cuda:0", "--num-workers", "2", "--procs-per-node", "2"]
    assert any("dummy job" in line for line in next(r for r in results if r.name == "a").tail)
    assert "dummy job" in (tmp_path / "a" / "stdout.log").read_text(encoding="utf-8")


def test_shutdown_forwards_signal(tmp_path: Path, subprocess_env: dict[str, str]) -> None:
    runner = GpuSlotRunner(num_slots=2, env={"PYTHONPATH": subprocess_env["PYTHONPATH"]})
    runner.start(_job("long0", tmp_path / "l0", 0, 0, 120))
    runner.start(_job("long1", tmp_path / "l1", 1, 0, 120))
    _wait_for(tmp_path / "l0" / "ready")
    _wait_for(tmp_path / "l1" / "ready")
    results = runner.shutdown(timeout_s=30)
    assert {r.name for r in results} == {"long0", "long1"}
    for r, d in ((next(x for x in results if x.name == n), tmp_path / s) for n, s in (("long0", "l0"), ("long1", "l1"))):
        assert not r.killed, runner.warnings
        assert r.exit_code == 130 and (d / "signalled").is_file()
    assert not runner.running


def test_launch_two_exit_code_is_max(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subprocess_env: dict[str, str]) -> None:
    monkeypatch.setenv("PYTHONPATH", subprocess_env["PYTHONPATH"])
    out = tmp_path / "out"
    code = launch_two.main([
        "--job", f"dummy_job --code 4 --sleep 0.2 --run-dir {(tmp_path / 'j0').as_posix()}",
        "--job", f"dummy_job --code 1 --sleep 0.1 --run-dir {(tmp_path / 'j1').as_posix()}",
        "--out", str(out), "--poll-s", "0.1",
    ])
    assert code == 4
    rep = json.loads((out / "launch_report.json").read_text(encoding="utf-8"))
    assert rep["exit_code"] == 4 and sorted(r["exit_code"] for r in rep["results"]) == [1, 4]
    assert [j["gpu_ids"] for j in rep["jobs"]] == [[0], [1]]
    assert os.path.isfile(tmp_path / "j0" / "stdout.log")


def test_parse_job_prepends_train_module(tmp_path: Path) -> None:
    job = launch_two.parse_job("--config c.yaml --run-dir runs/x --seed 1", 1, tmp_path)
    assert job.argv[0] == "dmgcd.train" and job.run_dir == Path("runs/x") and job.gpu_ids == (1,)
    with pytest.raises(ValueError):
        launch_two.parse_job("   ", 0, tmp_path)
