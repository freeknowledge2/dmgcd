"""Compute-budget logging for Kaggle campaigns (append-only JSON lines, one record per event).

Each record carries wall time since the process started, the run's cumulative wall time across resumed sessions,
optimizer steps, samples seen, world size and two GPU-hour figures: ``gpu_h_device`` (wall x GPUs, physical use)
and ``quota_h_if_1x`` / ``quota_h_if_2x`` (the two hypotheses of how Kaggle bills a 2x T4 session, which is
unverified, see owner decision N7). A campaign total is the sum of the last record of every session.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import time
from pathlib import Path
from typing import Any

__all__ = ["BudgetLogger", "summarise_budget_log"]


class BudgetLogger:
    """Appends budget records to ``path`` (rank 0 only; other ranks get a disabled logger)."""

    def __init__(self, path: Path, *, run_id: str, world_size: int, n_gpus: int, enabled: bool = True,
                 prior_wall_s: float = 0.0, t0: float | None = None) -> None:
        self.path, self.run_id, self.world, self.n_gpus, self.enabled = Path(path), run_id, world_size, n_gpus, enabled
        self.t0 = time.monotonic() if t0 is None else float(t0)  # pass the process start to count setup time
        self.prior_wall_s = float(prior_wall_s)
        self.session = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def session_wall_s(self) -> float:
        """Seconds since this logger (session) started."""
        return time.monotonic() - self.t0

    def total_wall_s(self) -> float:
        """Run wall seconds including earlier sessions restored from the checkpoint."""
        return self.prior_wall_s + self.session_wall_s()

    def record(self, event: str, *, step: int, samples: int, **extra: Any) -> dict[str, Any]:
        """Append one record and return it (also when disabled, without writing)."""
        wall = self.session_wall_s()
        rec: dict[str, Any] = {
            "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
            "session": self.session, "event": event, "step": int(step), "samples": int(samples),
            "session_wall_s": round(wall, 3), "run_wall_s": round(self.prior_wall_s + wall, 3),
            "world_size": self.world, "n_gpus": self.n_gpus,
            "gpu_h_device": round(wall * max(self.n_gpus, 0) / 3600.0, 5),
            "quota_h_if_1x": round(wall / 3600.0, 5) if self.n_gpus > 0 else 0.0,
            "quota_h_if_2x": round(wall * self.n_gpus / 3600.0, 5) if self.n_gpus > 0 else 0.0,
        }
        rec.update(extra)
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return rec


def summarise_budget_log(path: Path) -> dict[str, Any]:
    """Sum the last record of every session in a budget log (a truncated final line is ignored)."""
    last: dict[str, dict[str, Any]] = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines() if Path(path).is_file() else []
    for i, ln in enumerate(lines):
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
        last[rec["session"]] = rec
    keys = ("session_wall_s", "gpu_h_device", "quota_h_if_1x", "quota_h_if_2x")
    out: dict[str, Any] = {k: round(sum(float(r[k]) for r in last.values()), 5) for k in keys}
    out["n_sessions"] = len(last)
    out["last_step"] = max((int(r["step"]) for r in last.values()), default=0)
    return out
