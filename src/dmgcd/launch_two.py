"""Run two independent training jobs on 2xT4: ``python -m dmgcd.launch_two --job "<args>" --job "<args>"``.

Thin wrapper over :class:`dmgcd.procs.GpuSlotRunner` (num_slots=2): job 1 on GPU 0, job 2 on GPU 1. A job
string holds the ``dmgcd.train`` arguments (``--config ... --run-dir ... --seed ...``); the module name
is prepended when missing. Exit code = max of the children; summary in ``<out>/launch_report.json``.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import time
from pathlib import Path

from dmgcd.errors import CliResult, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.procs import GpuJob, GpuSlotRunner

__all__ = ["parse_job", "main"]

log = logging.getLogger(__name__)

DEFAULT_MODULE = "dmgcd.train"


def parse_job(spec: str, index: int, default_run_dir: Path) -> GpuJob:
    """``"--config c.yaml --run-dir r --seed 0"`` -> GpuJob on GPU ``index`` (run dir from ``--run-dir``).

    Raises:
        ValueError: empty job string.
    """
    argv = shlex.split(spec, posix=True)
    if not argv:
        raise ValueError(f"job {index}: empty argument string")
    if argv[0].startswith("-"):
        argv = [DEFAULT_MODULE, *argv]
    run_dir = default_run_dir / f"job{index}"
    for i, tok in enumerate(argv):
        if tok == "--run-dir" and i + 1 < len(argv):
            run_dir = Path(argv[i + 1])
        elif tok.startswith("--run-dir="):
            run_dir = Path(tok.split("=", 1)[1])
    return GpuJob(name=f"job{index}", argv=argv, run_dir=run_dir, gpu_ids=(index,))


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.launch_two", description=__doc__.splitlines()[0])
    p.add_argument("--job", action="append", required=True, help="arguments of one dmgcd.train run (quoted); give exactly two")
    p.add_argument("--out", type=Path, default=Path("reports/launch_two"))
    p.add_argument("--workers-per-proc", type=int, default=2)
    p.add_argument("--poll-s", type=float, default=10.0)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="launch_two")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; exit code = max exit code of the two jobs."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    if len(args.job) != 2:
        raise ValueError(f"launch_two needs exactly two --job arguments, got {len(args.job)}")
    jobs = [parse_job(spec, i, Path(args.out)) for i, spec in enumerate(args.job)]
    runner = GpuSlotRunner(num_slots=2, workers_per_proc=args.workers_per_proc)
    for job in jobs:
        runner.start(job)
    results = []
    while runner.running:
        time.sleep(args.poll_s)
        results += runner.poll()
    results += runner.poll()
    code = max((r.exit_code for r in results), default=0)
    report = {
        "jobs": [{"name": j.name, "argv": j.argv, "run_dir": str(j.run_dir), "gpu_ids": list(j.gpu_ids)} for j in jobs],
        "results": [{"name": r.name, "exit_code": r.exit_code, "wall_s": r.wall_s, "killed": r.killed, "tail": r.tail} for r in results],
        "exit_code": code,
        "warnings": runner.warnings,
    }
    atomic_write_json(Path(args.out) / "launch_report.json", report)
    summary = [f"launch_two: exit {code}"] + [f"  {r.name}: exit {r.exit_code} after {r.wall_s / 60:.1f} min" for r in results]
    return CliResult(status="OK" if code == 0 else "FAIL", exit_code=code, details=report, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
