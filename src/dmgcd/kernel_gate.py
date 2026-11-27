"""Mamba kernel gate: decides whether model B can be ChangeMamba (mamba_ssm CUDA kernels on sm_75).

``python -m dmgcd.kernel_gate --out reports [--try-install] [--compile-timeout-min 40]``

* Windows or no CUDA -> ``SKIPPED_PLATFORM``, ``binding: false``, ``model_b: crossattn_unet``.
* Otherwise: import ``mamba_ssm`` (optionally build it with ``TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=4``),
  compare ``selective_scan_fn`` with ``selective_scan_ref`` (batch 2, dim 192, L 4096, dstate 16,
  seed 0) in FP32 and FP16 on outputs and gradients (u, delta, A, B, C, D), measure fwd+bwd speed-up.
* Thresholds: FP32 rel err < 1e-4, FP16 rel err < 2e-2, no NaN/Inf, speed-up >= 5×.
  ``rel err = max|kernel - ref| / max(max|ref|, 1e-12)`` (scale-normalised, robust near zero).
* ``binding`` is ``True`` only on Kaggle. Any exception -> FAIL with traceback. Exit code is always 0
  (gate result), except when the report cannot be written (exit 1).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from dmgcd.errors import CliResult, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import is_kaggle, is_windows, platform_name

__all__ = ["THRESHOLDS", "rel_err", "try_install", "check_selective_scan", "run_gate", "main"]

log = logging.getLogger(__name__)

THRESHOLDS: dict[str, float] = {"fp32_rel_err": 1e-4, "fp16_rel_err": 2e-2, "min_speedup": 5.0}
SHAPE = {"batch": 2, "dim": 192, "seqlen": 4096, "dstate": 16}
GRAD_NAMES = ("u", "delta", "A", "B", "C", "D")
MODEL_B_PASS = "changemamba"
MODEL_B_FALLBACK = "crossattn_unet"


def rel_err(a: Any, ref: Any) -> float:
    """Scale-normalised max error ``max|a-ref| / max(max|ref|, 1e-12)`` computed in FP32."""
    a32 = a.detach().float()
    r32 = ref.detach().float()
    denom = max(float(r32.abs().max()), 1e-12)
    return float((a32 - r32).abs().max()) / denom


def _finite(t: Any) -> bool:
    import torch

    return bool(torch.isfinite(t.detach().float()).all())


def try_install(log_path: Path, timeout_min: float) -> dict[str, Any]:
    """Build ``causal-conv1d`` and ``mamba-ssm`` from source for sm_75 (``--no-build-isolation``).

    Output is streamed to ``log_path``. Returns ``{"status": "ok"|"failed"|"compile_timeout", ...}``.
    """
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST="7.5", MAX_JOBS="4")
    cmd = [sys.executable, "-m", "pip", "install", "causal-conv1d", "mamba-ssm", "--no-build-isolation"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"$ {' '.join(cmd)}\n# TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=4\n")
        fh.flush()
        try:
            res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout_min * 60, check=False)
        except subprocess.TimeoutExpired:
            fh.write(f"\n# TIMEOUT after {timeout_min} min\n")
            return {"status": "compile_timeout", "seconds": time.perf_counter() - t0, "log": log_path}
    status = "ok" if res.returncode == 0 else "failed"
    return {"status": status, "returncode": res.returncode, "seconds": time.perf_counter() - t0, "log": log_path}


def _make_inputs(dtype: Any) -> dict[str, Any]:
    import torch

    g = torch.Generator(device="cuda").manual_seed(0)
    b, d, L, n = SHAPE["batch"], SHAPE["dim"], SHAPE["seqlen"], SHAPE["dstate"]

    def rnd(*shape: int, dt: Any = dtype, scale: float = 1.0, shift: float = 0.0) -> Any:
        return (torch.randn(*shape, device="cuda", generator=g, dtype=torch.float32) * scale + shift).to(dt)

    return {
        "u": rnd(b, d, L),
        "delta": (torch.rand(b, d, L, device="cuda", generator=g) * 0.5).to(dtype),
        "A": -(torch.rand(d, n, device="cuda", generator=g) * 0.5 + 0.5),  # weights stay FP32
        "B": rnd(b, n, L),
        "C": rnd(b, n, L),
        "D": torch.randn(d, device="cuda", generator=g),
        "delta_bias": torch.rand(d, device="cuda", generator=g) * 0.1,
    }


def _fwd_bwd(fn: Callable[..., Any], inp: dict[str, Any], grad_out: Any) -> tuple[Any, dict[str, Any]]:
    leaves = {k: inp[k].detach().clone().requires_grad_(True) for k in GRAD_NAMES}
    out = fn(
        leaves["u"], leaves["delta"], leaves["A"], leaves["B"], leaves["C"], leaves["D"],
        z=None, delta_bias=inp["delta_bias"], delta_softplus=True,
    )
    out.backward(grad_out)
    return out.detach(), {k: v.grad for k, v in leaves.items()}


def _time_fwd_bwd(fn: Callable[..., Any], inp: dict[str, Any], grad_out: Any, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        _fwd_bwd(fn, inp, grad_out)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _fwd_bwd(fn, inp, grad_out)
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    return statistics.median(times)


def check_selective_scan() -> tuple[dict[str, Any], list[str]]:
    """Compare mamba_ssm ``selective_scan_fn`` against ``selective_scan_ref``.

    Returns:
        ``(metrics, reasons)``; empty ``reasons`` == all thresholds met.

    Raises:
        ImportError / RuntimeError: kernel missing or crashing (caller converts to FAIL).
    """
    import torch
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

    metrics: dict[str, Any] = {"shape": SHAPE, "thresholds": THRESHOLDS}
    reasons: list[str] = []
    for tag, dtype, thr in (("fp32", torch.float32, THRESHOLDS["fp32_rel_err"]), ("fp16", torch.float16, THRESHOLDS["fp16_rel_err"])):
        inp = _make_inputs(dtype)
        g = torch.Generator(device="cuda").manual_seed(1)
        grad_out = torch.randn(SHAPE["batch"], SHAPE["dim"], SHAPE["seqlen"], device="cuda", generator=g).to(dtype)
        out_k, grads_k = _fwd_bwd(selective_scan_fn, inp, grad_out)
        # Reference on FP32 copies of the very same inputs.
        inp_ref = {k: v.float() for k, v in inp.items()}
        out_r, grads_r = _fwd_bwd(selective_scan_ref, inp_ref, grad_out.float())
        errs = {"out": rel_err(out_k, out_r)}
        finite = {"out": _finite(out_k)}
        for name in GRAD_NAMES:
            gk, gr = grads_k[name], grads_r[name]
            if gk is None or gr is None:
                errs[name] = float("inf")
                finite[name] = False
                continue
            errs[name] = rel_err(gk, gr)
            finite[name] = _finite(gk)
        metrics[tag] = {"rel_err": errs, "finite": finite, "max_rel_err": max(errs.values())}
        for name, e in errs.items():
            if not finite[name]:
                reasons.append(f"{tag}: NaN/Inf in {name}")
            elif e >= thr:
                reasons.append(f"{tag}: rel err {name} = {e:.3e} >= {thr:.0e}")
    inp = _make_inputs(torch.float32)
    grad_out = torch.randn(SHAPE["batch"], SHAPE["dim"], SHAPE["seqlen"], device="cuda")
    t_kernel = _time_fwd_bwd(selective_scan_fn, inp, grad_out, warmup=3, iters=10)
    t_ref = _time_fwd_bwd(selective_scan_ref, inp, grad_out, warmup=1, iters=3)
    speedup = t_ref / t_kernel if t_kernel > 0 else float("inf")
    metrics["timing_ms"] = {"kernel_fwd_bwd": t_kernel, "ref_fwd_bwd": t_ref, "speedup": speedup}
    if speedup < THRESHOLDS["min_speedup"]:
        reasons.append(f"speed-up {speedup:.2f}x < {THRESHOLDS['min_speedup']}x")
    return metrics, reasons


def run_gate(out_dir: Path, try_install_flag: bool, compile_timeout_min: float) -> dict[str, Any]:
    """Execute the gate and return the ``kernel_gate.json`` payload (never raises for gate failures)."""
    plat = platform_name()
    binding = is_kaggle()
    result: dict[str, Any] = {"status": "FAIL", "binding": binding, "platform": plat, "reasons": [], "metrics": {}, "model_b": MODEL_B_FALLBACK}
    cuda = False
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        result["metrics"]["torch"] = torch.__version__
    except ImportError:
        result["reasons"].append("torch not installed")
    if is_windows() or not cuda:
        result.update(status="SKIPPED_PLATFORM", binding=False)
        result["reasons"].append("Windows" if is_windows() else "no CUDA device")
        return result
    try:
        import torch

        cap = torch.cuda.get_device_capability(0)
        result["metrics"]["gpu"] = torch.cuda.get_device_name(0)
        result["metrics"]["capability"] = list(cap)
        try:
            importlib.import_module("mamba_ssm")
        except ImportError as exc:
            if not try_install_flag:
                result["reasons"].append(f"mamba_ssm not importable ({exc}); rerun with --try-install")
                return result
            inst = try_install(Path(out_dir) / "kernel_build.log", compile_timeout_min)
            result["metrics"]["install"] = inst
            if inst["status"] != "ok":
                result["reasons"].append(inst["status"])
                return result
            importlib.invalidate_caches()
            importlib.import_module("mamba_ssm")
        metrics, reasons = check_selective_scan()
        result["metrics"].update(metrics)
        result["reasons"] += reasons
        if not reasons:
            result.update(status="PASS", model_b=MODEL_B_PASS)
    except Exception as exc:  # noqa: BLE001 - every failure is a gate FAIL by contract
        tb = traceback.format_exc()
        log.error("kernel gate failed: %s\n%s", exc, tb)
        result["reasons"].append(f"exception: {type(exc).__name__}: {exc}")
        result["traceback"] = tb
        result.update(status="FAIL", model_b=MODEL_B_FALLBACK)
    return result


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.kernel_gate", description="mamba_ssm kernel gate for sm_75")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--try-install", action="store_true")
    p.add_argument("--compile-timeout-min", type=float, default=40.0)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI entry; writes ``<out>/kernel_gate.json``; exit 0 for any gate result."""
    args = _parse_args(argv)
    setup_logging(None, args.log_level)
    result = run_gate(args.out, args.try_install, args.compile_timeout_min)
    atomic_write_json(Path(args.out) / "kernel_gate.json", result)
    summary = [
        f"kernel_gate: {result['status']} binding={result['binding']} platform={result['platform']} model_b={result['model_b']}",
        *[f"  reason: {r}" for r in result["reasons"]],
    ]
    return CliResult(status=result["status"], details={k: result[k] for k in ("binding", "platform", "reasons", "model_b")}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
