"""The ONLY place that starts GPU training processes (used by ``launch_two`` and Stage 4 ``run_matrix``).

Each job gets its own GPU(s) through ``CUDA_VISIBLE_DEVICES`` and the arguments
``--device cuda:0 --num-workers <workers_per_proc> --procs-per-node <num_slots>``; output goes to
``<run_dir>/stdout.log`` (append, line-buffered). Shutdown forwards SIGTERM (Linux) or CTRL_BREAK_EVENT
(Windows, children run in their own process group) and kills stragglers after a timeout.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from dmgcd.platform_utils import is_windows, register_shutdown_handlers

__all__ = ["GpuJob", "JobHandle", "JobResult", "GpuSlotRunner"]

log = logging.getLogger(__name__)

_TAIL_LINES = 50


@dataclass
class GpuJob:
    """A training job. ``argv`` excludes the interpreter: ``["dmgcd.train", "--config", ...]`` (module + args)."""

    name: str
    argv: list[str]
    run_dir: Path
    gpu_ids: tuple[int, ...]
    use_torchrun: bool = False


@dataclass
class JobHandle:
    """A running job."""

    job: GpuJob
    proc: subprocess.Popen
    slots: tuple[int, ...]
    started: float
    log_fh: IO[str]
    cmd: list[str] = field(default_factory=list)


@dataclass
class JobResult:
    """A finished job."""

    name: str
    exit_code: int
    wall_s: float
    tail: list[str]
    killed: bool = False


def _tail(path: Path, n: int = _TAIL_LINES) -> list[str]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\n") for line in deque(fh, maxlen=n)]


class GpuSlotRunner:
    """Runs jobs on ``num_slots`` GPU slots (one slot = one GPU).

    Args:
        num_slots: GPUs available (Kaggle: 2).
        workers_per_proc: DataLoader workers passed to every job.
        env: extra environment variables for the children (merged over ``os.environ``).
    """

    def __init__(self, num_slots: int = 2, workers_per_proc: int = 2, env: dict[str, str] | None = None) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        self.num_slots = int(num_slots)
        self.workers_per_proc = int(workers_per_proc)
        self.env = dict(env or {})
        self.running: dict[str, JobHandle] = {}
        self.warnings: list[str] = []
        self._killed: set[str] = set()
        register_shutdown_handlers(self.shutdown)

    def free_slots(self) -> list[int]:
        """Slots (GPU ids) not used by a running job."""
        used = {s for h in self.running.values() for s in h.slots}
        return [s for s in range(self.num_slots) if s not in used]

    def start(self, job: GpuJob) -> JobHandle:
        """Start ``job`` on its ``gpu_ids``.

        Raises:
            ValueError: duplicate name, empty/unknown gpu ids or a needed slot is busy.
        """
        if job.name in self.running:
            raise ValueError(f"job {job.name!r} is already running")
        if not job.gpu_ids or any(g < 0 or g >= self.num_slots for g in job.gpu_ids):
            raise ValueError(f"job {job.name!r}: gpu_ids {job.gpu_ids} outside slots 0..{self.num_slots - 1}")
        if not job.use_torchrun and len(job.gpu_ids) != 1:
            raise ValueError(f"job {job.name!r}: {len(job.gpu_ids)} GPUs need use_torchrun=True")
        busy = sorted(set(job.gpu_ids) - set(self.free_slots()))
        if busy:
            raise ValueError(f"job {job.name!r}: no free slot for GPU(s) {busy} (free: {self.free_slots()})")
        extra = ["--device", "cuda:0", "--num-workers", str(self.workers_per_proc), "--procs-per-node", str(self.num_slots)]
        if job.use_torchrun:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(len(job.gpu_ids)), "-m", *job.argv, *extra]
        else:
            cmd = [sys.executable, "-m", *job.argv, *extra]
        env = {**os.environ, **self.env, "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in job.gpu_ids), "PYTHONUNBUFFERED": "1"}
        run_dir = Path(job.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = open(run_dir / "stdout.log", "a", encoding="utf-8", buffering=1)
        kwargs: dict[str, Any] = {"stdout": fh, "stderr": subprocess.STDOUT, "env": env}
        if is_windows():
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError:
            fh.close()
            raise
        handle = JobHandle(job=job, proc=proc, slots=tuple(job.gpu_ids), started=time.monotonic(), log_fh=fh, cmd=cmd)
        self.running[job.name] = handle
        log.info("started %s (pid %d) on GPU %s: %s", job.name, proc.pid, job.gpu_ids, " ".join(cmd))
        return handle

    def poll(self) -> list[JobResult]:
        """Collect jobs that finished since the last call."""
        done: list[JobResult] = []
        for name, h in list(self.running.items()):
            code = h.proc.poll()
            if code is None:
                continue
            h.log_fh.close()
            done.append(JobResult(name=name, exit_code=int(code), wall_s=time.monotonic() - h.started,
                                  tail=_tail(Path(h.job.run_dir) / "stdout.log"), killed=name in self._killed))
            del self.running[name]
            log.info("job %s finished with exit code %d after %.0f s", name, code, done[-1].wall_s)
        return done

    def _signal(self, h: JobHandle) -> None:
        try:
            if is_windows():
                h.proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                h.proc.send_signal(signal.SIGTERM)
        except (OSError, ValueError) as exc:
            msg = f"could not signal {h.job.name} (pid {h.proc.pid}): {exc}"
            log.warning(msg)
            self.warnings.append(msg)

    def shutdown(self, timeout_s: float = 120.0) -> list[JobResult]:
        """Ask every running child to stop (they checkpoint), wait up to ``timeout_s``, then kill the rest.

        Returns:
            Results of the jobs that ended during shutdown (killed ones flagged).
        """
        handles = [h for h in self.running.values() if h.proc.poll() is None]
        for h in handles:
            log.warning("forwarding shutdown to %s (pid %d)", h.job.name, h.proc.pid)
            self._signal(h)
        deadline = time.monotonic() + float(timeout_s)
        for h in handles:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                h.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                msg = f"{h.job.name} (pid {h.proc.pid}) did not stop within {timeout_s:.0f} s: killed"
                log.warning(msg)
                self.warnings.append(msg)
                self._killed.add(h.job.name)
                h.proc.kill()
                h.proc.wait()
        return self.poll()
