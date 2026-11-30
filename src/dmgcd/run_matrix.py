"""Stage 4 run matrix on 2xT4 with a persistent state across Kaggle sessions.

``python -m dmgcd.run_matrix --matrix configs/matrix.yaml --runs-root <dir> [--state-from-input <dir> ...]
[--time-budget-h 11.25] [--dry-run]``

* Jobs: ``configs/matrix.yaml`` (:class:`MatrixConfig`); run directory ``<runs-root>/<name>``; config
  ``"@model_b"`` = config + batch overrides chosen by ``model_b_gate`` (``reports/model_b.json``; the choice
  is frozen in the state at first use so later sessions train the same Model B).
* Reuse: a run directory with ``final_report.json`` ``status == "completed"`` and the ``config_hash``
  that ``dmgcd.train`` would compute for this job (:func:`dmgcd.train.run_config_hash`, same formula) is
  done — e.g. ``A_r34_s0`` / ``A_r34_s1`` of Kaggle version #6. A completed run with a different hash is
  ``failed`` (exit 6, nothing deleted). Interrupted runs (``last.pt`` or run state
  ``time_budget_reached`` / ``interrupted``) are ``partial`` and resume from ``last.pt``
  (``--resume auto``; train.py re-checks the hash of the checkpoint).
* Scheduling: :class:`dmgcd.procs.GpuSlotRunner` (num_slots=2, workers_per_proc=2) is the only process
  starter (no Popen and no signal handling here). Partial jobs before pending ones; no new training job
  when less than ``min_start_min`` (25 min) of the session budget is left; each job gets
  ``--time-budget-h = remaining - budget_reserve_min`` (10 min). A ``ddp: true`` job uses
  ``GpuJob(gpu_ids=(0, 1), use_torchrun=True)`` and both slots (Kaggle only; Windows -> exit 2).
* After ``completed`` the job runs ``dmgcd.evaluate_run`` (``eval_splits`` x ``eval_checkpoints``) in a
  slot; the job is ``done`` when training and evaluation are finished.
* Exit codes of a job: 0 -> read the run state (completed -> eval, time_budget_reached/interrupted ->
  partial); 4/6 -> failed at once (configuration error, not retried); 7 -> failed after one attempt;
  1 -> two attempts in total; 130 or killed by a signal -> partial; any other -> failed. A job that stopped at
  its time budget or on a signal is resumed in the NEXT session (the current one is ending), never in a loop.
* State: ``<runs-root>/matrix_state.json`` (atomic, after every change) with per job status
  (pending|running|partial|done|failed), phase (train|eval), action (reused|resumed|started), attempts,
  exit codes, the last 50 log lines, config hash, times; plus ``matrix_report.md``.
* ``--state-from-input`` (repeatable; e.g. the mounted output of Kaggle version #6 and of the previous
  matrix session): when ``runs-root`` is empty, copies ``matrix_state.json`` and the run directories of the
  matrix jobs found there; a state that lists a started job without its directory -> ResumeError (6).
  :func:`discover_state_inputs` finds the usable states under a mount point (e.g. ``/kaggle/input``): a
  notebook that also keeps a copy of the state elsewhere (``stage4/matrix_state.json``, without run
  directories) must not pass that copy, or the import stops with ResumeError.

Exit code: 0 when no job failed (also when the session budget left jobs pending/partial: status
``incomplete``), otherwise the highest exit code among the failed jobs.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from dmgcd.config import load_yaml_config
from dmgcd.disk import dir_size_gb, require_free_gb
from dmgcd.errors import CliResult, ConfigMismatchError, EnvironmentPreconditionError, ResumeError, cli_entry
from dmgcd.evaluate_run import eval_is_fresh
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import is_windows, project_root, shutdown_requested
from dmgcd.procs import GpuJob, GpuSlotRunner, JobResult

__all__ = [
    "STATUSES",
    "MODEL_B_MARKER",
    "MatrixJob",
    "MatrixConfig",
    "load_matrix",
    "resolve_job",
    "classify_run_dir",
    "transition_after_exit",
    "import_state",
    "discover_state_inputs",
    "MatrixRunner",
    "main",
]

log = logging.getLogger(__name__)

STATUSES = ("pending", "running", "partial", "done", "failed")
MODEL_B_MARKER = "@model_b"
STATE_FILE = "matrix_state.json"
_NO_RETRY = (4, 6)
_SIGNAL_CODES = (130, -2, -9, -15, 137, 143)
_PARTIAL_RUN_STATES = ("time_budget_reached", "interrupted", "running", "failed", "diverged")


# ------------------------------------------------------------------------------------------ config
@dataclass
class MatrixJob:
    """One matrix entry: run ``<runs-root>/<name>`` with ``config`` (path or ``@model_b``) and ``seed``."""

    name: str
    config: str
    seed: int
    overrides: list[str] = field(default_factory=list)


@dataclass
class MatrixConfig:
    """Schema of ``configs/matrix.yaml``."""

    jobs: list[MatrixJob]
    model_b: str = "reports/model_b.json"
    eval_splits: list[str] = field(default_factory=lambda: ["val_iid", "test_iid", "ood_test"])
    eval_checkpoints: list[str] = field(default_factory=lambda: ["best", "last"])
    min_start_min: float = 25.0
    budget_reserve_min: float = 10.0
    num_slots: int = 2
    workers_per_proc: int = 2

    def __post_init__(self) -> None:
        names = [j.name for j in self.jobs]
        dup = sorted({n for n in names if names.count(n) > 1})
        problems = []
        if not self.jobs:
            problems.append("jobs is empty")
        if dup:
            problems.append(f"duplicate job names {dup}")
        if any(not n or "/" in n or "\\" in n for n in names):
            problems.append(f"job names must be plain directory names, got {names}")
        if self.min_start_min <= self.budget_reserve_min:
            problems.append(f"min_start_min {self.min_start_min} must exceed budget_reserve_min {self.budget_reserve_min}")
        if self.num_slots < 1:
            problems.append(f"num_slots must be >= 1, got {self.num_slots}")
        if problems:
            raise ConfigMismatchError("invalid matrix config: " + "; ".join(problems), context={"problems": problems})


def load_matrix(path: Path) -> MatrixConfig:
    """Load and validate a matrix YAML (``base:`` supported)."""
    return load_yaml_config(Path(path), MatrixConfig)


def _repo_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else project_root() / p


def resolve_job(job: MatrixJob, matrix: MatrixConfig, model_b: dict[str, Any] | None) -> dict[str, Any]:
    """Config path, overrides, ddp flag and expected ``config_hash`` of ``job``.

    Raises:
        ConfigMismatchError: ``@model_b`` without a model_b decision, or an invalid config / override.
    """
    from dmgcd.train import load_train_config, run_config_hash

    overrides = list(job.overrides)
    if job.config == MODEL_B_MARKER:
        if not model_b:
            raise ConfigMismatchError(
                f"job {job.name} uses {MODEL_B_MARKER} but there is no Model B decision ({matrix.model_b} missing): run python -m dmgcd.model_b_gate first",
                context={"job": job.name, "model_b": matrix.model_b},
            )
        config = str(model_b["config"])
        overrides = [*model_b.get("overrides", []), *overrides]
    else:
        config = job.config
    cfg_path = _repo_path(config)
    chash, resolved = run_config_hash(cfg_path, job.seed, overrides)
    cfg, _ = load_train_config(cfg_path, overrides)
    return {"config": str(cfg_path), "overrides": overrides, "ddp": bool(cfg.ddp), "config_hash": chash, "max_iters": int(resolved["max_iters"])}


# ------------------------------------------------------------------------------------------ state rules
def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        log.warning("%s unreadable: %s", path, exc)
        return None


def classify_run_dir(run_dir: Path, expected_hash: str) -> tuple[str, str, dict[str, Any]]:
    """Status of an existing run directory for the scheduler.

    Returns:
        ``(status, reason, info)`` with status ``completed`` (hash equal), ``hash_mismatch`` (completed with
        another hash), ``partial`` (resumable) or ``absent`` (nothing to resume).
    """
    final = _read_json(run_dir / "final_report.json")
    state = _read_json(run_dir / "run_state.json")
    info = {"final_status": (final or {}).get("status"), "run_state": (state or {}).get("status"), "step": (final or state or {}).get("step")}
    if final is not None and final.get("status") == "completed":
        if final.get("config_hash") == expected_hash:
            return "completed", f"final_report.json completed at step {final.get('step')} with equal config_hash", info
        return "hash_mismatch", f"completed run has config_hash {final.get('config_hash')}, the matrix expects {expected_hash}", info
    if (run_dir / "last.pt").is_file() or (state or {}).get("status") in _PARTIAL_RUN_STATES:
        return "partial", f"resumable (run state {info['run_state']}, step {info['step']})", info
    return "absent", "no checkpoint", info


def transition_after_exit(job: dict[str, Any], code: int, run_dir: Path) -> tuple[str, str]:
    """New ``(status, phase)`` of a job after its training process exited with ``code``.

    ``job['attempts']`` must already count the finished attempt.
    """
    if code == 0:
        state = _read_json(run_dir / "run_state.json") or {}
        final = _read_json(run_dir / "final_report.json") or {}
        if final.get("status") == "completed" or state.get("status") == "completed":
            return "pending", "eval"
        return "partial", "train"
    if code in _NO_RETRY:
        return "failed", "train"
    if code == 7:
        return "failed", "train"
    if code == 1:
        if job["attempts"] < 2:
            return ("partial" if (run_dir / "last.pt").is_file() else "pending"), "train"
        return "failed", "train"
    if code in _SIGNAL_CODES or code < 0:
        return "partial", "train"
    return "failed", "train"


def _new_job_state(job: MatrixJob) -> dict[str, Any]:
    return {"name": job.name, "status": "pending", "phase": "train", "action": None, "attempts": 0, "eval_attempts": 0,
            "exit_codes": [], "eval_exit_codes": [], "tail": [], "config_hash": None, "reason": "", "history": []}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------ input import
def import_state(inputs: list[Path], runs_root: Path, job_names: list[str]) -> dict[str, Any]:
    """Copy ``matrix_state.json`` and matrix run directories from ``inputs`` into an empty ``runs_root``.

    Inputs are scanned in order; a run directory is taken from the first input that has it (its
    ``<input>/<name>`` or ``<input>/runs/<name>``). The last input with a ``matrix_state.json`` provides
    the state.

    Returns:
        ``{"copied": {name: source}, "state_from": path | None, "skipped": reason | None}``.

    Raises:
        ResumeError: an input is missing, or a state lists a started job whose directory is absent there.
    """
    runs_root.mkdir(parents=True, exist_ok=True)
    existing = [p for p in runs_root.iterdir() if p.name not in ("log.txt", "report.json", "report_run_matrix.json")]
    if existing:
        msg = f"{runs_root} is not empty ({sorted(p.name for p in existing)[:5]}...): --state-from-input ignored"
        log.info(msg)
        return {"copied": {}, "state_from": None, "skipped": msg}
    copied: dict[str, str] = {}
    state_from: Path | None = None
    for inp in inputs:
        inp = Path(inp)
        if not inp.is_dir():
            raise ResumeError(f"--state-from-input {inp} is not a directory", context={"input": str(inp)})
        st_path = inp / STATE_FILE
        if st_path.is_file():
            st = json.loads(st_path.read_text(encoding="utf-8"))
            for name, js in st.get("jobs", {}).items():
                if js.get("status") != "pending" and not (inp / name).is_dir():
                    raise ResumeError(f"{st_path}: job {name} is {js.get('status')} but {inp / name} is missing",
                                      context={"input": str(inp), "job": name, "status": js.get("status")})
            state_from = st_path
        for name in job_names:
            if name in copied:
                continue
            for cand in (inp / name, inp / "runs" / name):
                if cand.is_dir():
                    need = dir_size_gb(cand)
                    require_free_gb(runs_root, need + 1.0)
                    shutil.copytree(cand, runs_root / name)
                    copied[name] = str(cand)
                    log.info("copied %s (%.2f GB) from %s", name, need, cand)
                    break
    if state_from is not None:
        shutil.copy2(state_from, runs_root / STATE_FILE)
    return {"copied": copied, "state_from": str(state_from) if state_from else None, "skipped": None}


def discover_state_inputs(root: Path) -> list[Path]:
    """Directories under ``root`` whose ``matrix_state.json`` :func:`import_state` can use, sorted.

    A state is usable when every job it lists with a status other than ``pending`` has its run directory
    next to the state file (the check :func:`import_state` applies). A copy of the state saved without the
    run directories (Kaggle Stage 4 notebook: ``stage4/matrix_state.json`` next to ``runs/``) is skipped
    with a log line; an unreadable state file is skipped as well (warning from ``_read_json``).

    Args:
        root: directory searched recursively (e.g. ``/kaggle/input``); a missing root gives ``[]``.

    Returns:
        The parent directories of the usable state files, to be passed as ``--state-from-input``.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for st_path in sorted(root.rglob(STATE_FILE)):
        st = _read_json(st_path)
        if st is None:
            continue
        missing = sorted(name for name, js in st.get("jobs", {}).items()
                         if js.get("status") != "pending" and not (st_path.parent / name).is_dir())
        if missing:
            log.info("%s skipped: started jobs without a run directory there: %s", st_path, missing)
            continue
        found.append(st_path.parent)
    return found


# ------------------------------------------------------------------------------------------ runner
class SlotRunner(Protocol):
    """The part of :class:`GpuSlotRunner` the matrix uses (a fake can replace it in tests)."""

    running: dict[str, Any]

    def free_slots(self) -> list[int]: ...
    def start(self, job: GpuJob) -> Any: ...
    def poll(self) -> list[JobResult]: ...
    def shutdown(self, timeout_s: float = 120.0) -> list[JobResult]: ...


class MatrixRunner:
    """Holds the matrix, the persistent state and the scheduling loop.

    Args:
        matrix: parsed matrix.
        runs_root: directory of the run directories and ``matrix_state.json``.
        time_budget_h: session budget measured from construction.
        runner_factory: builds the slot runner (default :class:`GpuSlotRunner`).
        train_module / eval_module: modules started for training / evaluation (tests use stand-ins).
        poll_s: seconds between polls.
        clock: monotonic clock (tests).
    """

    def __init__(self, matrix: MatrixConfig, runs_root: Path, time_budget_h: float, *, model_b_path: Path | None = None,
                 runner_factory: Callable[[MatrixConfig], SlotRunner] | None = None, train_module: str = "dmgcd.train",
                 eval_module: str = "dmgcd.evaluate_run", poll_s: float = 30.0, clock: Callable[[], float] = time.monotonic,
                 extra_train_args: list[str] | None = None) -> None:
        self.matrix, self.runs_root = matrix, Path(runs_root)
        self.budget_s = float(time_budget_h) * 3600.0
        self.clock = clock
        self.t0 = clock()
        self.runner_factory = runner_factory or (lambda m: GpuSlotRunner(num_slots=m.num_slots, workers_per_proc=m.workers_per_proc))
        self.train_module, self.eval_module = train_module, eval_module
        self.poll_s = float(poll_s)
        self.extra_train_args = list(extra_train_args or [])
        self.model_b_path = model_b_path if model_b_path is not None else _repo_path(matrix.model_b)
        self.state_path = self.runs_root / STATE_FILE
        self.state = self._load_state()
        self.resolved: dict[str, dict[str, Any]] = {}
        # jobs that stopped in THIS session at their time budget / on a signal: resumed in the next session only
        self.deferred: set[str] = set()

    # ---- state
    def _load_state(self) -> dict[str, Any]:
        st = _read_json(self.state_path) or {}
        jobs = st.get("jobs", {})
        st = {"created": st.get("created", _now()), "sessions": int(st.get("sessions", 0)) + 1, "model_b": st.get("model_b"),
              "jobs": {}, "updated": _now()}
        for job in self.matrix.jobs:
            js = _new_job_state(job)
            js.update(jobs.get(job.name, {}))
            if js["status"] == "running":  # a previous session died while it ran
                js["status"] = "partial" if js.get("phase") == "train" else "pending"
                js["reason"] = "was running when the previous session ended"
            st["jobs"][job.name] = js
        unknown = sorted(set(jobs) - {j.name for j in self.matrix.jobs})
        if unknown:
            log.warning("matrix_state.json has jobs not in the matrix (ignored): %s", unknown)
        return st

    def save(self) -> None:
        self.state["updated"] = _now()
        atomic_write_json(self.state_path, self.state)
        atomic_write_text(self.runs_root / "matrix_report.md", self.report_md())

    def _event(self, name: str, what: str) -> None:
        js = self.state["jobs"][name]
        js["history"] = [*js.get("history", []), f"{_now()} {what}"][-30:]
        log.info("%s: %s", name, what)

    def remaining_s(self) -> float:
        return self.budget_s - (self.clock() - self.t0)

    # ---- model B decision (frozen in the state)
    def model_b(self) -> dict[str, Any] | None:
        if not any(j.config == MODEL_B_MARKER for j in self.matrix.jobs):
            return None
        current = _read_json(self.model_b_path)
        frozen = self.state.get("model_b")
        if frozen is not None:
            if current is not None and {k: current.get(k) for k in ("model", "config", "overrides")} != {k: frozen.get(k) for k in ("model", "config", "overrides")}:
                log.warning("%s (%s) differs from the Model B frozen in matrix_state.json (%s): keeping the frozen choice",
                            self.model_b_path, current.get("model"), frozen.get("model"))
            return frozen
        if current is not None:
            self.state["model_b"] = {k: current.get(k) for k in ("model", "config", "overrides", "reason", "batch_size", "ddp")}
            return self.state["model_b"]
        return None

    # ---- classification of every job at session start
    def classify(self) -> None:
        mb = self.model_b()
        for job in self.matrix.jobs:
            js = self.state["jobs"][job.name]
            try:
                res = resolve_job(job, self.matrix, mb)
            except ConfigMismatchError as exc:
                js.update(status="failed", reason=str(exc), exit_codes=[*js["exit_codes"], 6])
                self._event(job.name, f"failed: {exc}")
                continue
            self.resolved[job.name] = res
            js["config_hash"] = res["config_hash"]
            js["config"] = res["config"]
            js["overrides"] = res["overrides"]
            if js["status"] == "failed":
                continue
            run_dir = self.runs_root / job.name
            kind, reason, info = classify_run_dir(run_dir, res["config_hash"])
            js["run_info"] = info
            if kind == "completed":
                js["action"] = js.get("action") or "reused"
                if all(eval_is_fresh(run_dir, t, self.matrix.eval_splits) for t in self.matrix.eval_checkpoints):
                    js.update(status="done", phase="eval", reason=reason + "; evaluation fresh")
                else:
                    js.update(status="pending", phase="eval", reason=reason + "; evaluation pending")
            elif kind == "hash_mismatch":
                js.update(status="failed", phase="train", reason=reason, exit_codes=[*js["exit_codes"], 6])
            elif kind == "partial":
                js.update(status="partial", phase="train", reason=reason)
            else:
                if js["status"] in ("partial", "done"):
                    log.warning("%s: state says %s but %s has no checkpoint: starting from scratch", job.name, js["status"], run_dir)
                js.update(status="pending", phase="train", reason=reason)
            self._event(job.name, f"classified {js['status']}/{js['phase']}: {js['reason']}")
        self.save()

    # ---- scheduling
    def _queue(self) -> list[str]:
        jobs = self.state["jobs"]
        order = [j.name for j in self.matrix.jobs]
        evals = [n for n in order if jobs[n]["status"] == "pending" and jobs[n]["phase"] == "eval" and n not in self.deferred]
        partial = [n for n in order if jobs[n]["status"] == "partial" and n not in self.deferred]
        pending = [n for n in order if jobs[n]["status"] == "pending" and jobs[n]["phase"] == "train"]
        return evals + partial + pending

    def _gpu_job(self, name: str, slots: tuple[int, ...]) -> GpuJob:
        js, res = self.state["jobs"][name], self.resolved[name]
        run_dir = self.runs_root / name
        if js["phase"] == "eval":
            argv = [self.eval_module, "--run-dir", str(run_dir), "--splits", ",".join(self.matrix.eval_splits),
                    "--checkpoints", ",".join(self.matrix.eval_checkpoints)]
            return GpuJob(name=f"{name}:eval", argv=argv, run_dir=run_dir, gpu_ids=slots[:1])
        budget_h = max(0.05, (self.remaining_s() / 60.0 - self.matrix.budget_reserve_min) / 60.0)
        job = next(j for j in self.matrix.jobs if j.name == name)
        argv = [self.train_module, "--config", res["config"], "--run-dir", str(run_dir), "--seed", str(job.seed),
                "--resume", "auto", "--time-budget-h", f"{budget_h:.4f}", *self.extra_train_args]
        for item in res["overrides"]:
            argv += ["--override", item]
        if res["ddp"]:
            return GpuJob(name=f"{name}:train", argv=argv, run_dir=run_dir, gpu_ids=tuple(range(self.matrix.num_slots)), use_torchrun=True)
        return GpuJob(name=f"{name}:train", argv=argv, run_dir=run_dir, gpu_ids=slots[:1])

    def _can_start(self, name: str, free: list[int]) -> bool:
        js = self.state["jobs"][name]
        rem_min = self.remaining_s() / 60.0
        if js["phase"] == "eval":
            return bool(free) and rem_min >= self.matrix.budget_reserve_min
        if rem_min < self.matrix.min_start_min:
            return False
        if self.resolved[name]["ddp"]:
            return len(free) == self.matrix.num_slots
        return bool(free)

    def _start(self, runner: SlotRunner, name: str) -> None:
        js = self.state["jobs"][name]
        free = runner.free_slots()
        gj = self._gpu_job(name, tuple(free))
        if gj.use_torchrun and is_windows():
            raise EnvironmentPreconditionError(f"job {name}: ddp: true needs torchrun/NCCL (Kaggle only), not available on Windows",
                                               context={"job": name})
        if js["phase"] == "train":
            js["attempts"] += 1
            if js["action"] is None:
                js["action"] = "resumed" if js["status"] == "partial" else "started"
            elif js["status"] == "partial":
                js["action"] = "resumed"
        else:
            js["eval_attempts"] += 1
        js["status"] = "running"
        js["started"] = _now()
        runner.start(gj)
        self._event(name, f"started {js['phase']} on GPU {list(gj.gpu_ids)} (attempt {js['attempts'] if js['phase'] == 'train' else js['eval_attempts']})")
        self.save()

    def _finish(self, res: JobResult) -> None:
        name, kind = res.name.rsplit(":", 1)
        js = self.state["jobs"][name]
        js["tail"] = list(res.tail)[-50:]
        js["finished"] = _now()
        run_dir = self.runs_root / name
        if kind == "train":
            js["exit_codes"] = [*js["exit_codes"], int(res.exit_code)]
            status, phase = transition_after_exit(js, int(res.exit_code), run_dir)
            js.update(status=status, phase=phase, reason=f"train exit {res.exit_code} after {res.wall_s / 60:.1f} min")
            if status == "partial" and res.exit_code != 1:
                self.deferred.add(name)  # time budget / interruption: the session is ending, resume next time
        else:
            js["eval_exit_codes"] = [*js["eval_exit_codes"], int(res.exit_code)]
            if res.exit_code == 0:
                js.update(status="done", reason=f"evaluated in {res.wall_s / 60:.1f} min")
            elif res.exit_code == 1 and js["eval_attempts"] < 2:
                js.update(status="pending", reason=f"eval exit {res.exit_code}: will retry")
            elif res.exit_code in _SIGNAL_CODES or res.exit_code < 0:
                js.update(status="pending", reason=f"eval exit {res.exit_code} (interrupted): next session")
                self.deferred.add(name)
            else:
                js.update(status="failed", reason=f"eval exit {res.exit_code}")
        self._event(name, f"{kind} finished with exit {res.exit_code} -> {js['status']}/{js['phase']}")
        self.save()

    def run(self) -> str:
        """Schedule until everything is done/failed, the budget forbids new starts, or a shutdown arrives.

        Returns:
            ``"complete"`` (all done), ``"failed_jobs"`` (nothing left to run, some failed),
            ``"incomplete"`` (budget exhausted) or ``"interrupted"``.
        """
        runner = self.runner_factory(self.matrix)
        while True:
            if shutdown_requested():
                for r in runner.shutdown():
                    self._finish(r)
                self.save()
                return "interrupted"
            for r in runner.poll():
                self._finish(r)
            started = False
            for name in self._queue():
                free = runner.free_slots()
                if self._can_start(name, free):
                    self._start(runner, name)
                    started = True
            if not runner.running and not started:
                if any(js["status"] in ("pending", "partial") for js in self.state["jobs"].values()):
                    return "incomplete"
                return "complete" if all(js["status"] == "done" for js in self.state["jobs"].values()) else "failed_jobs"
            if runner.running:
                time.sleep(self.poll_s)

    # ---- reporting
    def report_md(self) -> str:
        lines = ["# Stage 4 run matrix", "", f"updated {self.state['updated']}, session {self.state['sessions']}", ""]
        mb = self.state.get("model_b")
        if mb:
            lines += [f"Model B: **{mb.get('model')}** ({mb.get('config')}, overrides {mb.get('overrides')}) — {mb.get('reason')}", ""]
        lines += ["| job | status | phase | action | attempts | exit codes | eval exit codes | reason |", "|---|---|---|---|---|---|---|---|"]
        for job in self.matrix.jobs:
            js = self.state["jobs"][job.name]
            lines.append(f"| {job.name} | {js['status']} | {js['phase']} | {js.get('action') or '-'} | {js['attempts']} | "
                         f"{js['exit_codes']} | {js['eval_exit_codes']} | {str(js.get('reason', '')).replace('|', '/')} |")
        return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------ CLI
def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.run_matrix", description=__doc__.splitlines()[0])
    p.add_argument("--matrix", type=Path, default=Path("configs/matrix.yaml"))
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--state-from-input", type=Path, action="append", default=[], help="previous output(s) with runs; repeatable")
    p.add_argument("--time-budget-h", type=float, default=11.25)
    p.add_argument("--model-b", type=Path, default=None, help="default: model_b of the matrix (reports/model_b.json)")
    p.add_argument("--poll-s", type=float, default=30.0)
    p.add_argument("--prewarm-threads", type=int, default=0, help="passed to every training job (Kaggle cold cache)")
    p.add_argument("--dry-run", action="store_true", help="classify the jobs (reuse / resume / start) and exit")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("runs-root", command="run_matrix")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring for the exit code."""
    args = _parse_args(argv)
    runs_root = Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    setup_logging(runs_root, args.log_level)
    matrix = load_matrix(_repo_path(str(args.matrix)) if not Path(args.matrix).is_file() else Path(args.matrix))
    imported = import_state(list(args.state_from_input), runs_root, [j.name for j in matrix.jobs]) if args.state_from_input else None
    extra = ["--prewarm-threads", str(args.prewarm_threads)] if args.prewarm_threads > 0 else []
    mr = MatrixRunner(matrix, runs_root, args.time_budget_h, model_b_path=args.model_b, poll_s=args.poll_s, extra_train_args=extra)
    mr.classify()
    outcome = "dry_run" if args.dry_run else mr.run()
    mr.save()
    jobs = mr.state["jobs"]
    failed = {n: js for n, js in jobs.items() if js["status"] == "failed"}
    codes = [c for js in failed.values() for c in (js["exit_codes"] + js["eval_exit_codes"])[-1:]]
    exit_code = max([c for c in codes if c > 0], default=1) if failed else 0
    counts = {s: sum(1 for js in jobs.values() if js["status"] == s) for s in STATUSES}
    summary = [f"run_matrix: {outcome}; " + ", ".join(f"{s} {n}" for s, n in counts.items() if n)]
    for job in matrix.jobs:
        js = jobs[job.name]
        summary.append(f"  {job.name:<14} {js['status']:<8} {js['phase']:<5} {js.get('action') or '-':<8} {js.get('reason', '')}")
    details = {"outcome": outcome, "counts": counts, "imported": imported, "state": mr.state, "resolved": mr.resolved}
    return CliResult(status=outcome if not failed else "FAILED_JOBS", exit_code=exit_code, details=details, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
