"""NCCL all-reduce benchmark, launched by ``env_audit`` via torchrun.

``python -m torch.distributed.run --nproc_per_node=2 -m dmgcd.nccl_bench --size-mb 100 --iters 20 --out reports/nccl.json``

Rank 0 writes ``{world_size, size_mb, iters, median_ms, algbw_gbps, busbw_gbps, times_ms}``.
``busbw = algbw * 2 (n-1) / n`` (ring all-reduce convention of nccl-tests). GB = 1e9 bytes here,
as in nccl-tests.
"""

from __future__ import annotations

import argparse
import logging
import os
import statistics
from pathlib import Path

from dmgcd.errors import CliResult, EnvironmentPreconditionError, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging

__all__ = ["run_allreduce", "main"]

log = logging.getLogger(__name__)


def run_allreduce(size_mb: float, iters: int, warmup: int = 5) -> dict[str, float | int | list[float]]:
    """Benchmark ``dist.all_reduce`` on a float32 CUDA tensor of ``size_mb`` MiB.

    Must run inside an initialised NCCL process group (torchrun env: RANK, WORLD_SIZE, LOCAL_RANK).

    Returns:
        Metrics dict (identical on every rank).

    Raises:
        EnvironmentPreconditionError: CUDA unavailable or torchrun env missing.
    """
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise EnvironmentPreconditionError("nccl_bench requires CUDA")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    world = dist.get_world_size()
    numel = int(size_mb * 1024 * 1024 // 4)
    x = torch.ones(numel, dtype=torch.float32, device=f"cuda:{local_rank}")
    for _ in range(warmup):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_reduce(x)
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    med = statistics.median(times)
    nbytes = numel * 4
    algbw = nbytes / (med / 1000.0) / 1e9
    return {
        "world_size": world,
        "size_mb": size_mb,
        "iters": iters,
        "median_ms": med,
        "algbw_gbps": algbw,
        "busbw_gbps": algbw * 2 * (world - 1) / world,
        "times_ms": times,
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.nccl_bench")
    p.add_argument("--size-mb", type=float, default=100.0)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("reports/nccl.json"), help="JSON output file (rank 0)")
    p.add_argument("--report-dir", type=Path, default=None, help="report.json directory (default: parent of --out)")
    return p.parse_args(argv)


def _report_dir_default(argv: list[str]) -> list[str]:
    if any(a == "--report-dir" or a.startswith("--report-dir=") for a in argv):
        return argv
    out = Path("reports/nccl.json")
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            out = Path(argv[i + 1])
        elif a.startswith("--out="):
            out = Path(a.split("=", 1)[1])
    return [*argv, "--report-dir", str(out.parent)]


@cli_entry("report-dir", command="nccl_bench")
def _main(argv: list[str]) -> CliResult:
    import torch.distributed as dist

    args = _parse_args(argv)
    setup_logging(None, "INFO")
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        if var not in os.environ:
            raise EnvironmentPreconditionError(f"nccl_bench must be launched by torchrun (missing env {var})")
    dist.init_process_group(backend="nccl")
    try:
        metrics = run_allreduce(args.size_mb, args.iters)
        if dist.get_rank() == 0:
            atomic_write_json(args.out, metrics)
        dist.barrier()
    finally:
        dist.destroy_process_group()
    return CliResult(
        status="OK",
        details={k: v for k, v in metrics.items() if k != "times_ms"},
        summary=[f"NCCL all_reduce {args.size_mb} MiB: busbw {metrics['busbw_gbps']:.2f} GB/s"]
        if os.environ.get("RANK") == "0"
        else [],
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry: adds ``--report-dir <parent of --out>`` and runs the benchmark."""
    import sys

    return _main(_report_dir_default(list(sys.argv[1:] if argv is None else argv)))


if __name__ == "__main__":
    raise SystemExit(main())
