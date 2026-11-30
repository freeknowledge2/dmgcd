"""run_matrix: state transitions, reuse of finished runs by config_hash (Kaggle v6 A_r34_s0/s1), exit-code
policy, scheduling (eval first, partial before pending, 2 slots, ddp, time budget), import of previous
outputs, and a real GpuSlotRunner round with dummy processes."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from dmgcd import run_matrix as rm
from dmgcd.errors import EnvironmentPreconditionError, ResumeError
from dmgcd.io_utils import sha256_file
from dmgcd.platform_utils import _reset_shutdown_handlers
from dmgcd.procs import GpuJob, GpuSlotRunner, JobResult
from dmgcd.run_matrix import MatrixRunner, classify_run_dir, import_state, load_matrix, transition_after_exit
from dmgcd.train import run_config_hash
from train_helpers import write_train_config


@pytest.fixture(autouse=True)
def _reset_handlers():
    yield
    _reset_shutdown_handlers()


# ------------------------------------------------------------------------------------------ helpers
class FakeRunner:
    """In-memory slot runner: ``poll`` finishes every running job with the next scripted exit code."""

    def __init__(self, num_slots: int, script: dict[str, list[int]], effect: Callable[[GpuJob, int], None]) -> None:
        self.num_slots, self.script, self.effect = num_slots, script, effect
        self.running: dict[str, GpuJob] = {}
        self.started: list[GpuJob] = []
        self.max_concurrent = 0

    def free_slots(self) -> list[int]:
        used = {g for j in self.running.values() for g in j.gpu_ids}
        return [s for s in range(self.num_slots) if s not in used]

    def start(self, job: GpuJob) -> GpuJob:
        busy = set(job.gpu_ids) - set(self.free_slots())
        if busy or job.name in self.running:
            raise ValueError(f"slot busy for {job.name}: {busy}")
        self.running[job.name] = job
        self.started.append(job)
        self.max_concurrent = max(self.max_concurrent, len(self.running))
        return job

    def poll(self) -> list[JobResult]:
        done = []
        for name, job in list(self.running.items()):
            codes = self.script.get(name, [])
            code = codes.pop(0) if codes else 0
            self.effect(job, code)
            done.append(JobResult(name=name, exit_code=code, wall_s=1.0, tail=[f"{name} exit {code}"]))
            del self.running[name]
        return done

    def shutdown(self, timeout_s: float = 120.0) -> list[JobResult]:
        return []


def _arg(job: GpuJob, flag: str) -> str:
    return job.argv[job.argv.index(flag) + 1]


def make_effect(next_status: dict[str, list[str]] | None = None) -> Callable[[GpuJob, int], None]:
    """Training jobs write run_state/final_report like dmgcd.train (status per job from ``next_status``)."""
    next_status = next_status or {}

    def effect(job: GpuJob, code: int) -> None:
        if not job.name.endswith(":train"):
            return
        run_dir = Path(_arg(job, "--run-dir"))
        run_dir.mkdir(parents=True, exist_ok=True)
        statuses = next_status.get(job.name.split(":")[0], [])
        status = statuses.pop(0) if statuses else ("completed" if code == 0 else "interrupted")
        (run_dir / "run_state.json").write_text(json.dumps({"status": status, "step": 5}), encoding="utf-8")
        if status == "completed":
            overrides = [job.argv[i + 1] for i, a in enumerate(job.argv) if a == "--override"]
            chash = run_config_hash(Path(_arg(job, "--config")), int(_arg(job, "--seed")), overrides)[0]  # what dmgcd.train records
            (run_dir / "final_report.json").write_text(json.dumps({"status": "completed", "step": 5, "config_hash": chash}), encoding="utf-8")
        else:
            (run_dir / "last.pt").write_bytes(b"checkpoint")

    return effect


def write_matrix(path: Path, jobs: list[dict[str, Any]], **over: Any) -> Path:
    data = {"model_b": str(path.parent / "model_b.json"), "eval_splits": ["val_iid", "test_iid", "ood_test"],
            "eval_checkpoints": ["best", "last"], "jobs": jobs, **over}
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture()
def cfg(tmp_path: Path, synth_tiles: Path) -> Path:
    return write_train_config(tmp_path / "cfg", synth_tiles)


def _completed_run(run_dir: Path, chash: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "final_report.json").write_text(json.dumps({"status": "completed", "step": 25000, "config_hash": chash}), encoding="utf-8")
    (run_dir / "run_state.json").write_text(json.dumps({"status": "completed", "step": 25000}), encoding="utf-8")
    (run_dir / "best.pt").write_bytes(b"best")
    (run_dir / "last.pt").write_bytes(b"last")


def _runner(matrix: Path, runs: Path, script: dict[str, list[int]] | None = None, effect: Callable[[GpuJob, int], None] | None = None,
            budget_h: float = 11.25, clock: Callable[[], float] = time.monotonic) -> tuple[MatrixRunner, list[FakeRunner]]:
    made: list[FakeRunner] = []

    def factory(m: rm.MatrixConfig) -> FakeRunner:
        made.append(FakeRunner(m.num_slots, script or {}, effect or make_effect()))
        return made[-1]

    mr = MatrixRunner(load_matrix(matrix), runs, budget_h, runner_factory=factory, poll_s=0.0, clock=clock)
    return mr, made


# ------------------------------------------------------------------------------------------ pure rules
@pytest.mark.parametrize("code,attempts,run_status,files,want", [
    (0, 1, "completed", {"final_report.json"}, ("pending", "eval")),
    (0, 1, "time_budget_reached", {"last.pt"}, ("partial", "train")),
    (0, 1, "interrupted", {"last.pt"}, ("partial", "train")),
    (4, 1, None, set(), ("failed", "train")),
    (6, 1, None, {"last.pt"}, ("failed", "train")),
    (7, 1, None, {"last.pt"}, ("failed", "train")),
    (1, 1, None, {"last.pt"}, ("partial", "train")),
    (1, 1, None, set(), ("pending", "train")),
    (1, 2, None, {"last.pt"}, ("failed", "train")),
    (130, 1, None, {"last.pt"}, ("partial", "train")),
    (-15, 3, None, {"last.pt"}, ("partial", "train")),
    (3, 1, None, set(), ("failed", "train")),
    (5, 1, None, set(), ("failed", "train")),
])
def test_transition_after_exit(tmp_path: Path, code: int, attempts: int, run_status: str | None, files: set[str], want: tuple[str, str]) -> None:
    if run_status:
        (tmp_path / "run_state.json").write_text(json.dumps({"status": run_status}), encoding="utf-8")
    if "final_report.json" in files:
        (tmp_path / "final_report.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    if "last.pt" in files:
        (tmp_path / "last.pt").write_bytes(b"x")
    assert transition_after_exit({"attempts": attempts}, code, tmp_path) == want


def test_classify_run_dir(tmp_path: Path) -> None:
    assert classify_run_dir(tmp_path / "none", "h")[0] == "absent"
    _completed_run(tmp_path / "ok", "h1")
    assert classify_run_dir(tmp_path / "ok", "h1")[0] == "completed"
    kind, reason, _ = classify_run_dir(tmp_path / "ok", "h2")
    assert kind == "hash_mismatch" and "h1" in reason and "h2" in reason
    (tmp_path / "part").mkdir()
    (tmp_path / "part" / "last.pt").write_bytes(b"x")
    assert classify_run_dir(tmp_path / "part", "h")[0] == "partial"
    (tmp_path / "tb").mkdir()
    (tmp_path / "tb" / "run_state.json").write_text(json.dumps({"status": "time_budget_reached"}), encoding="utf-8")
    assert classify_run_dir(tmp_path / "tb", "h")[0] == "partial"


# ------------------------------------------------------------------------------------------ reuse by hash
def test_completed_runs_with_equal_hash_are_reused_not_retrained(tmp_path: Path, cfg: Path) -> None:
    """Version #6 situation: A_r34_s0 / A_r34_s1 finished with the matrix's config_hash -> only evaluated;
    A_r34_s2 is trained; a finished run with another hash is failed (6) and never touched."""
    runs = tmp_path / "runs"
    for s in (0, 1):
        _completed_run(runs / f"A_r34_s{s}", run_config_hash(cfg, s)[0])
    _completed_run(runs / "A_old_s0", "0" * 64)
    jobs = [{"name": f"A_r34_s{s}", "config": str(cfg), "seed": s} for s in range(3)] + [{"name": "A_old_s0", "config": str(cfg), "seed": 0}]
    matrix = write_matrix(tmp_path / "matrix.yaml", jobs)
    mr, made = _runner(matrix, runs)
    mr.classify()
    st = mr.state["jobs"]
    assert (st["A_r34_s0"]["status"], st["A_r34_s0"]["phase"], st["A_r34_s0"]["action"]) == ("pending", "eval", "reused")
    assert (st["A_r34_s1"]["status"], st["A_r34_s1"]["phase"]) == ("pending", "eval")
    assert (st["A_r34_s2"]["status"], st["A_r34_s2"]["phase"]) == ("pending", "train")
    assert st["A_old_s0"]["status"] == "failed" and st["A_old_s0"]["exit_codes"] == [6] and "config_hash" in st["A_old_s0"]["reason"]
    assert mr.run() == "failed_jobs"
    started = [j.name for j in made[0].started]
    assert "A_r34_s0:train" not in started and "A_r34_s1:train" not in started and "A_old_s0:train" not in started
    assert {"A_r34_s0:eval", "A_r34_s1:eval", "A_r34_s2:train", "A_r34_s2:eval"} == set(started)
    ev = next(j for j in made[0].started if j.name == "A_r34_s0:eval")
    assert ev.argv[0] == "dmgcd.evaluate_run" and _arg(ev, "--checkpoints") == "best,last" and _arg(ev, "--splits") == "val_iid,test_iid,ood_test"
    tr = next(j for j in made[0].started if j.name == "A_r34_s2:train")
    assert tr.argv[0] == "dmgcd.train" and _arg(tr, "--resume") == "auto" and _arg(tr, "--seed") == "2"
    final = json.loads((runs / "matrix_state.json").read_text(encoding="utf-8"))["jobs"]
    assert [final[f"A_r34_s{s}"]["status"] for s in range(3)] == ["done", "done", "done"]
    assert final["A_r34_s2"]["action"] == "started" and final["A_r34_s0"]["action"] == "reused"
    assert (runs / "A_old_s0" / "best.pt").read_bytes() == b"best"  # nothing deleted
    assert "A_r34_s0 | done" in (runs / "matrix_report.md").read_text(encoding="utf-8")


def test_reused_run_with_fresh_evaluation_is_done_without_any_job(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    run = runs / "A_r34_s0"
    _completed_run(run, run_config_hash(cfg, 0)[0])
    splits = ["val_iid", "test_iid", "ood_test"]
    state = {}
    for tag, summ, tiles in (("best", "eval_summary.json", "per_tile_counts.parquet"), ("last", "eval_summary_last.json", "per_tile_counts_last.parquet")):
        (run / summ).write_text("{}", encoding="utf-8")
        (run / tiles).write_bytes(b"x")
        state[tag] = {"key": {"checkpoint_sha256": sha256_file(run / f"{tag}.pt")}, "splits": {s: {} for s in splits}}
    (run / "eval_state.json").write_text(json.dumps(state), encoding="utf-8")
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "A_r34_s0", "config": str(cfg), "seed": 0}])
    mr, made = _runner(matrix, runs)
    mr.classify()
    assert mr.state["jobs"]["A_r34_s0"]["status"] == "done"
    assert mr.run() == "complete" and made[0].started == []


def test_hash_includes_overrides_and_seed(cfg: Path) -> None:
    h0 = run_config_hash(cfg, 0)[0]
    assert h0 == run_config_hash(cfg, 0, [])[0]
    assert h0 != run_config_hash(cfg, 1)[0]
    assert h0 != run_config_hash(cfg, 0, ["batch_size=4"])[0]


# ------------------------------------------------------------------------------------------ exit-code policy
def test_exit_codes_retries_and_resume(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    names = ["retry_ok_s0", "config_s0", "diverged_s0", "killed_s0", "retry_fail_s0"]
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": n, "config": str(cfg), "seed": 0} for n in names])
    script = {"retry_ok_s0:train": [1, 0], "config_s0:train": [6], "diverged_s0:train": [7], "killed_s0:train": [130, 0], "retry_fail_s0:train": [1, 1]}
    mr, made = _runner(matrix, runs, script=script)
    mr.classify()
    assert mr.run() == "incomplete"  # killed_s0 waits for the next session
    assert mr.state["jobs"]["killed_s0"]["status"] == "partial"
    mr, made2 = _runner(matrix, runs, script=script)  # next session: same runs root, persisted state
    mr.classify()
    assert mr.run() == "failed_jobs"
    started2 = [j.name for j in made2[0].started]
    assert [n for n in started2 if n.endswith(":train")] == ["killed_s0:train"]  # finished runs are never retrained
    assert "killed_s0:eval" in started2
    st = mr.state["jobs"]
    assert (st["retry_ok_s0"]["status"], st["retry_ok_s0"]["attempts"], st["retry_ok_s0"]["exit_codes"]) == ("done", 2, [1, 0])
    assert (st["config_s0"]["status"], st["config_s0"]["attempts"]) == ("failed", 1)
    assert (st["diverged_s0"]["status"], st["diverged_s0"]["attempts"]) == ("failed", 1)
    assert (st["killed_s0"]["status"], st["killed_s0"]["attempts"], st["killed_s0"]["action"]) == ("done", 2, "resumed")
    assert (st["retry_fail_s0"]["status"], st["retry_fail_s0"]["exit_codes"]) == ("failed", [1, 1])
    assert st["config_s0"]["tail"] == ["config_s0:train exit 6"]
    assert made[0].max_concurrent <= 2


def test_cli_exit_code_is_highest_failed_code(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    _completed_run(runs / "A_old_s0", "0" * 64)
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "A_old_s0", "config": str(cfg), "seed": 0}])
    assert rm.main(["--matrix", str(matrix), "--runs-root", str(runs), "--dry-run"]) == 6
    rep = json.loads((runs / "report_run_matrix.json").read_text(encoding="utf-8"))
    assert rep["status"] == "FAILED_JOBS" and rep["details"]["counts"]["failed"] == 1


# ------------------------------------------------------------------------------------------ scheduling
def test_partial_first_two_slots_and_budget_argument(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "P_s0").mkdir(parents=True)
    (runs / "P_s0" / "last.pt").write_bytes(b"x")
    jobs = [{"name": "N1_s0", "config": str(cfg), "seed": 0}, {"name": "N2_s1", "config": str(cfg), "seed": 1},
            {"name": "P_s0", "config": str(cfg), "seed": 0}]
    matrix = write_matrix(tmp_path / "matrix.yaml", jobs)
    t = [1000.0]
    mr, made = _runner(matrix, runs, budget_h=1.0, clock=lambda: t[0])
    mr.classify()
    assert mr.state["jobs"]["P_s0"]["status"] == "partial"
    assert mr._queue() == ["P_s0", "N1_s0", "N2_s1"]
    assert mr.run() == "complete"
    first_two = [j.name for j in made[0].started[:2]]
    assert first_two == ["P_s0:train", "N1_s0:train"] and made[0].max_concurrent == 2
    budget = float(_arg(made[0].started[0], "--time-budget-h"))
    assert budget == pytest.approx((60.0 - 10.0) / 60.0, abs=1e-3)
    assert mr.state["jobs"]["P_s0"]["action"] == "resumed" and mr.state["jobs"]["N1_s0"]["action"] == "started"


def test_no_new_training_with_less_than_25_min_left(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    _completed_run(runs / "R_s0", run_config_hash(cfg, 0)[0])
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "R_s0", "config": str(cfg), "seed": 0}, {"name": "T_s0", "config": str(cfg), "seed": 0}])
    t = [0.0]
    mr, made = _runner(matrix, runs, budget_h=20.0 / 60.0, clock=lambda: t[0])  # 20 min left
    mr.classify()
    assert mr.run() == "incomplete"
    assert [j.name for j in made[0].started] == ["R_s0:eval"]  # evaluation still fits (>= 10 min)
    assert mr.state["jobs"]["T_s0"]["status"] == "pending" and mr.state["jobs"]["R_s0"]["status"] == "done"


def _model_b(tmp_path: Path, cfg: Path, overrides: list[str]) -> Path:
    path = tmp_path / "model_b.json"
    path.write_text(json.dumps({"model": "crossattn_unet", "config": str(cfg), "overrides": overrides, "reason": "test",
                                "batch_size": 4, "ddp": "ddp=true" in overrides}), encoding="utf-8")
    return path


def test_ddp_job_uses_both_gpus_and_torchrun(tmp_path: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rm, "is_windows", lambda: False)
    _model_b(tmp_path, cfg, ["batch_size=4", "ddp=true"])
    runs = tmp_path / "runs"
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "A_s0", "config": str(cfg), "seed": 0}, {"name": "B_s0", "config": "@model_b", "seed": 0}])
    mr, made = _runner(matrix, runs)
    mr.classify()
    assert mr.resolved["B_s0"]["ddp"] and mr.resolved["B_s0"]["config_hash"] != run_config_hash(cfg, 0)[0]
    assert mr.run() == "complete"
    b = next(j for j in made[0].started if j.name == "B_s0:train")
    assert b.use_torchrun and b.gpu_ids == (0, 1)
    assert b.argv.count("--override") == 2 and "ddp=true" in b.argv and "batch_size=4" in b.argv
    assert mr.state["model_b"]["overrides"] == ["batch_size=4", "ddp=true"]


def test_ddp_job_on_windows_is_exit_2(tmp_path: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rm, "is_windows", lambda: True)
    _model_b(tmp_path, cfg, ["ddp=true"])
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "B_s0", "config": "@model_b", "seed": 0}])
    mr, _ = _runner(matrix, tmp_path / "runs")
    mr.classify()
    with pytest.raises(EnvironmentPreconditionError) as ei:
        mr.run()
    assert ei.value.exit_code == 2


def test_model_b_missing_is_failed_and_choice_is_frozen(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "B_s0", "config": "@model_b", "seed": 0}])
    mr, _ = _runner(matrix, runs)
    mr.classify()
    assert mr.state["jobs"]["B_s0"]["status"] == "failed" and "model_b_gate" in mr.state["jobs"]["B_s0"]["reason"]
    (runs / "matrix_state.json").unlink()
    _model_b(tmp_path, cfg, [])
    mr, _ = _runner(matrix, runs)
    mr.classify()
    frozen_hash = mr.resolved["B_s0"]["config_hash"]
    _model_b(tmp_path, cfg, ["batch_size=4"])  # a later gate run must not change Model B mid-matrix
    mr2, _ = _runner(matrix, runs)
    mr2.classify()
    assert mr2.state["model_b"]["overrides"] == [] and mr2.resolved["B_s0"]["config_hash"] == frozen_hash
    assert mr2.state["sessions"] == 2


def test_running_job_of_a_dead_session_becomes_partial(tmp_path: Path, cfg: Path) -> None:
    runs = tmp_path / "runs"
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "X_s0", "config": str(cfg), "seed": 0}])
    (runs / "X_s0").mkdir(parents=True)
    (runs / "X_s0" / "last.pt").write_bytes(b"x")
    (runs / "matrix_state.json").write_text(json.dumps({"jobs": {"X_s0": {"status": "running", "phase": "train", "attempts": 1}}}), encoding="utf-8")
    mr, made = _runner(matrix, runs)
    assert mr.state["jobs"]["X_s0"]["status"] == "partial"
    mr.classify()
    assert mr.run() == "complete"
    assert mr.state["jobs"]["X_s0"]["attempts"] == 2 and mr.state["jobs"]["X_s0"]["action"] == "resumed"


# ------------------------------------------------------------------------------------------ inputs
def test_import_state_from_v6_output_and_previous_session(tmp_path: Path) -> None:
    v6 = tmp_path / "v6_output"
    for s in (0, 1):
        (v6 / "runs" / f"A_r34_s{s}").mkdir(parents=True)
        (v6 / "runs" / f"A_r34_s{s}" / "final_report.json").write_text("{}", encoding="utf-8")
    prev = tmp_path / "prev"
    (prev / "B_s0").mkdir(parents=True)
    (prev / "matrix_state.json").write_text(json.dumps({"jobs": {"B_s0": {"status": "partial"}, "B_s1": {"status": "pending"}}}), encoding="utf-8")
    runs = tmp_path / "runs"
    res = import_state([v6, prev], runs, ["A_r34_s0", "A_r34_s1", "B_s0", "B_s1"])
    assert sorted(res["copied"]) == ["A_r34_s0", "A_r34_s1", "B_s0"] and res["state_from"].endswith("matrix_state.json")
    assert (runs / "A_r34_s1" / "final_report.json").is_file() and (runs / "matrix_state.json").is_file()
    again = import_state([v6], runs, ["A_r34_s0"])
    assert again["copied"] == {} and "not empty" in again["skipped"]
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "matrix_state.json").write_text(json.dumps({"jobs": {"B_s2": {"status": "done"}}}), encoding="utf-8")
    with pytest.raises(ResumeError) as ei:
        import_state([bad], tmp_path / "runs2", ["B_s2"])
    assert ei.value.exit_code == 6
    with pytest.raises(ResumeError):
        import_state([tmp_path / "missing"], tmp_path / "runs3", ["B_s2"])


def test_cli_dry_run_with_state_from_input(tmp_path: Path, cfg: Path) -> None:
    v6 = tmp_path / "v6"
    for s in (0, 1):
        _completed_run(v6 / "runs" / f"A_r34_s{s}", run_config_hash(cfg, s)[0])
    jobs = [{"name": f"A_r34_s{s}", "config": str(cfg), "seed": s} for s in range(3)]
    matrix = write_matrix(tmp_path / "matrix.yaml", jobs)
    runs = tmp_path / "runs"
    assert rm.main(["--matrix", str(matrix), "--runs-root", str(runs), "--state-from-input", str(v6), "--dry-run"]) == 0
    rep = json.loads((runs / "report_run_matrix.json").read_text(encoding="utf-8"))
    st = rep["details"]["state"]["jobs"]
    assert [st[f"A_r34_s{s}"]["action"] for s in range(2)] == ["reused", "reused"] and st["A_r34_s2"]["phase"] == "train"
    assert sorted(rep["details"]["imported"]["copied"]) == ["A_r34_s0", "A_r34_s1"]


# ------------------------------------------------------------------------------------------ real processes
def test_real_gpu_slot_runner_with_dummy_processes(tmp_path: Path, cfg: Path, subprocess_env: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    (runs / "T_s1").mkdir(parents=True)
    (runs / "T_s1" / "next_status").write_text("time_budget_reached", encoding="utf-8")
    matrix = write_matrix(tmp_path / "matrix.yaml", [{"name": "T_s0", "config": str(cfg), "seed": 0}, {"name": "T_s1", "config": str(cfg), "seed": 1}])
    mr = MatrixRunner(load_matrix(matrix), runs, 11.25, poll_s=0.05, train_module="matrix_dummy_job", eval_module="matrix_dummy_job",
                      runner_factory=lambda m: GpuSlotRunner(num_slots=2, workers_per_proc=2, env={"PYTHONPATH": subprocess_env["PYTHONPATH"]}))
    mr.classify()
    assert mr.run() == "incomplete"  # T_s1 stopped at its time budget -> partial, resumed in the next session
    st = mr.state["jobs"]
    assert st["T_s0"]["status"] == "done" and st["T_s1"]["status"] == "partial"
    calls = [json.loads(x) for x in (runs / "T_s0" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["kind"] for c in calls] == ["train", "eval"]
    argv = calls[0]["argv"]
    for flag, value in (("--resume", "auto"), ("--device", "cuda:0"), ("--num-workers", "2"), ("--procs-per-node", "2"), ("--seed", "0")):
        assert argv[argv.index(flag) + 1] == value
    assert {c["cuda_visible_devices"] for c in calls} <= {"0", "1"}
    assert "dummy train -> completed" in (runs / "T_s0" / "stdout.log").read_text(encoding="utf-8")


def _kaggle_session_output(root: Path) -> None:
    """Layout of a Stage 4 notebook output: runs/ (state + run dirs) and stage4/ (a copy of the state only)."""
    jobs = {"A_r34_s0": {"status": "done"}, "B_s2": {"status": "partial"}, "A_noshift_s0": {"status": "pending"}}
    for sub in ("runs", "stage4"):
        (root / sub).mkdir(parents=True)
        (root / sub / "matrix_state.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    for name in ("A_r34_s0", "B_s2"):
        (root / "runs" / name).mkdir()
        (root / "runs" / name / "run_state.json").write_text("{}", encoding="utf-8")


def test_discover_state_inputs_skips_the_state_copy_without_run_dirs(tmp_path: Path) -> None:
    mount = tmp_path / "input"
    prev = mount / "notebooks" / "user" / "nb"
    _kaggle_session_output(prev)
    (mount / "broken").mkdir(parents=True)
    (mount / "broken" / "matrix_state.json").write_text("{not json", encoding="utf-8")
    found = rm.discover_state_inputs(mount)
    assert found == [prev / "runs"]
    # the copy is what made session 2 fail before the fix: import_state refuses it
    with pytest.raises(ResumeError):
        import_state([prev / "stage4"], tmp_path / "runs_bad", ["A_r34_s0", "B_s2"])
    res = import_state(found, tmp_path / "runs_ok", ["A_r34_s0", "B_s2", "A_noshift_s0"])
    assert sorted(res["copied"]) == ["A_r34_s0", "B_s2"] and res["state_from"] == str(prev / "runs" / "matrix_state.json")
    assert rm.discover_state_inputs(tmp_path / "missing") == []


def test_stage4_notebook_generator_uses_discover_state_inputs(tmp_path: Path) -> None:
    import subprocess
    import sys

    gen = Path(__file__).resolve().parents[1] / "tools" / "kaggle" / "make_nb_stage4.py"
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(gen), "--out", str(out)], check=True, capture_output=True, text=True)
    cells = json.loads(out.read_text(encoding="utf-8"))["cells"]
    setup = "".join(cells[1]["source"])
    assert "PREV = discover_state_inputs(Path('/kaggle/input'))" in setup
    assert "glob.glob('/kaggle/input/**/matrix_state.json'" not in setup
    for c in cells[1:]:
        compile("".join(c["source"]), "<cell>", "exec")
