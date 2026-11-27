"""Environment audit for Kaggle 2×T4 and the precision decision (writes configs/precision.lock.json).

``python -m dmgcd.env_audit --out reports [--write-requirements] [--install-missing]``

Local mode (no CUDA): collects CPU / RAM / disk / package versions, GPU section is
``{"status": "skipped_no_cuda"}``, exit 0, the lock is NOT written.

Kaggle mode: additionally nvidia-smi, device properties, P2P and copy bandwidth, NCCL all-reduce
(torchrun subprocess), FP32 / FP16 / bfloat16 micro-benchmarks (matmul, conv2d, timm resnet34) and SDPA
backends. Rule: FP16 (autocast + GradScaler) resnet34 throughput >= 1.5× FP32 -> lock
``amp_dtype=float16``; otherwise :class:`EnvironmentPreconditionError` (exit 2). bfloat16 faster than
FP16 by > 5 % is logged as an anomaly; the lock stays float16 (sm_75 has no native bfloat16 —
``torch.cuda.is_bf16_supported()`` returning True there means emulation).

report.json status PASS when: 2 GPUs, FP16 matmul >= 3× FP32 (8192²), lock written.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import logging
import platform
import re
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterator

import psutil

from dmgcd.disk import GB
from dmgcd.errors import CliResult, EnvironmentPreconditionError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import (
    KAGGLE_INPUT,
    KAGGLE_WORKING,
    cpu_count_effective,
    is_kaggle,
    platform_name,
    project_root,
)
from dmgcd.precision import lock_path

__all__ = [
    "AUDITED_PACKAGES",
    "REQUIREMENTS_EXCLUDE",
    "collect_cpu",
    "collect_ram",
    "collect_disks",
    "collect_versions",
    "collect_nvidia_smi",
    "collect_torch_cuda",
    "bench_bandwidth",
    "bench_matmul",
    "bench_conv",
    "bench_resnet",
    "bench_sdpa",
    "decide_precision",
    "project_requirements",
    "write_requirements",
    "install_missing",
    "run_audit",
    "main",
]

log = logging.getLogger(__name__)

AUDITED_PACKAGES = (
    "torch", "torchvision", "torchaudio", "triton", "timm", "numpy", "pandas", "pyarrow", "pyyaml",
    "opencv-python-headless", "opencv-python", "pillow", "tifffile", "scipy", "matplotlib",
    "huggingface_hub", "requests", "psutil", "rasterio", "shapely", "pyproj", "mamba-ssm",
    "causal-conv1d", "pytest", "pytest-timeout",
)
REQUIREMENTS_EXCLUDE = re.compile(r"^(torch|torchvision|torchaudio|triton|nvidia-.*|dmgcd)$")
FP16_OVER_FP32_MIN = 1.5
FP16_MATMUL_PASS = 3.0
BF16_ANOMALY = 1.05
WARMUP = 10
ITERS = 50
BF16_NOTE = "True on sm_75 = emulation (no native bfloat16 tensor cores on T4)"


# --------------------------------------------------------------------------- host
def collect_cpu() -> dict[str, Any]:
    """CPU info: effective/logical/physical counts, model (``/proc/cpuinfo`` only if present)."""
    model: str | None = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {
        "effective": cpu_count_effective(),
        "logical": psutil.cpu_count(logical=True),
        "physical": psutil.cpu_count(logical=False),
        "model": model or platform.processor() or None,
    }


def collect_ram() -> dict[str, float]:
    """RAM totals in GB (2**30)."""
    vm = psutil.virtual_memory()
    return {"total_gb": vm.total / GB, "available_gb": vm.available / GB}


def collect_disks() -> dict[str, Any]:
    """Disk usage for Kaggle paths (or cwd / project root locally) in GB."""
    if is_kaggle():
        paths = [KAGGLE_WORKING, KAGGLE_INPUT, Path("/tmp"), Path("/")]
    else:
        paths = [Path.cwd(), project_root(), Path.home()]
    out: dict[str, Any] = {}
    for p in paths:
        key = p.as_posix()
        if not p.exists():
            out[key] = {"status": "missing"}
            continue
        u = psutil.disk_usage(str(p))
        out[key] = {"total_gb": u.total / GB, "used_gb": u.used / GB, "free_gb": u.free / GB}
    return out


def collect_versions() -> dict[str, Any]:
    """Python/platform and installed versions of :data:`AUDITED_PACKAGES` (``None`` = missing)."""
    pkgs: dict[str, str | None] = {}
    for name in AUDITED_PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": pkgs}


def collect_nvidia_smi(timeout_s: float = 30.0) -> dict[str, Any]:
    """Query ``nvidia-smi`` (name, memory, driver, power limit, max SM clock) per GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm",
        "--format=csv,noheader",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except FileNotFoundError:
        return {"status": "nvidia_smi_missing"}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_s": timeout_s}
    if res.returncode != 0:
        return {"status": "error", "returncode": res.returncode, "stderr": res.stderr.strip()[-2000:]}
    gpus = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            gpus.append(dict(zip(["name", "memory_total", "driver", "power_limit", "max_sm_clock"], parts)))
    return {"status": "ok", "gpus": gpus}


# --------------------------------------------------------------------------- torch helpers
def _torch() -> Any:
    import torch

    return torch


def collect_torch_cuda() -> dict[str, Any]:
    """torch / CUDA / cuDNN / NCCL versions, device properties, capability check, bfloat16 flag."""
    torch = _torch()
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "warnings": [],
    }
    try:
        nccl = torch.cuda.nccl.version()
        info["nccl"] = ".".join(str(x) for x in nccl) if isinstance(nccl, tuple) else str(nccl)
    except (AttributeError, RuntimeError) as exc:
        info["nccl"] = None
        info["warnings"].append(f"NCCL version unavailable: {exc}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        cap = [int(p.major), int(p.minor)]
        info["devices"].append(
            {"index": i, "name": p.name, "total_memory_gb": p.total_memory / GB, "sm_count": p.multi_processor_count, "capability": cap}
        )
        if tuple(cap) != (7, 5):
            msg = f"GPU {i} ({p.name}) capability {tuple(cap)} != (7, 5); the plan assumes T4"
            log.warning(msg)
            info["warnings"].append(msg)
    info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    info["bf16_supported_note"] = BF16_NOTE
    return info


def _time_cuda(fn: Callable[[], Any], warmup: int = WARMUP, iters: int = ITERS) -> dict[str, float]:
    torch = _torch()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    return {"median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times)}


def _guarded(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a benchmark, converting failures (e.g. unsupported dtype) into ``{"error": ...}``."""
    torch = _torch()
    try:
        return fn()
    except (RuntimeError, ValueError, TypeError, NotImplementedError, AssertionError) as exc:
        log.warning("benchmark %s failed: %s: %s", name, type(exc).__name__, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        torch.cuda.empty_cache()


def _dtypes() -> dict[str, Any]:
    torch = _torch()
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


@contextlib.contextmanager
def _amp(dtype: Any | None) -> Iterator[None]:
    torch = _torch()
    if dtype is None:
        yield
    else:
        with torch.autocast(device_type="cuda", dtype=dtype):
            yield


# --------------------------------------------------------------------------- benchmarks
def bench_bandwidth(nbytes: int = GB, reps: int = 5) -> dict[str, Any]:
    """P2P capability, GPU0->GPU1 copy and pinned host->GPU0 copy bandwidth (GB/s, GB = 2**30)."""
    torch = _torch()
    out: dict[str, Any] = {"bytes": nbytes, "reps": reps}
    n = torch.cuda.device_count()
    out["p2p_0_1"] = bool(torch.cuda.can_device_access_peer(0, 1)) if n >= 2 else None

    def _measure(dst: Any, src: Any) -> dict[str, float]:
        times = []
        with torch.cuda.device(0):
            for _ in range(reps + 1):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                dst.copy_(src, non_blocking=True)
                end.record()
                end.synchronize()
                for d in range(n):
                    torch.cuda.synchronize(d)
                times.append(float(start.elapsed_time(end)))
        med = statistics.median(times[1:])
        return {"median_ms": med, "gbps": nbytes / GB / (med / 1000.0)}

    def _h2d() -> dict[str, Any]:
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
        res = _measure(dev, host)
        del host, dev
        return res

    out["h2d_pinned"] = _guarded("h2d_pinned", _h2d)
    if n >= 2:

        def _d2d() -> dict[str, Any]:
            a = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
            b = torch.empty(nbytes, dtype=torch.uint8, device="cuda:1")
            res = _measure(b, a)
            del a, b
            return res

        out["gpu0_to_gpu1"] = _guarded("gpu0_to_gpu1", _d2d)
    else:
        out["gpu0_to_gpu1"] = {"status": "skipped_single_gpu"}
    return out


def bench_matmul(sizes: tuple[int, ...] = (4096, 8192)) -> dict[str, Any]:
    """Square matmul TFLOPS for FP32 / FP16 / bfloat16 (``2 n^3`` FLOPs per product)."""
    torch = _torch()
    out: dict[str, Any] = {}
    for n in sizes:
        row: dict[str, Any] = {}
        for name, dt in _dtypes().items():

            def _run(dt: Any = dt, n: int = n) -> dict[str, Any]:
                a = torch.randn(n, n, device="cuda", dtype=dt)
                b = torch.randn(n, n, device="cuda", dtype=dt)
                t = _time_cuda(lambda: torch.mm(a, b))
                return {**t, "tflops": 2 * n**3 / (t["median_ms"] / 1000.0) / 1e12}

            row[name] = _guarded(f"matmul{n}_{name}", _run)
        out[str(n)] = row
    return out


def bench_conv() -> dict[str, Any]:
    """conv2d 3×3 fwd+bwd (N=8, C=256, 128², channels_last): FP32 / autocast FP16 / autocast bfloat16."""
    torch = _torch()
    nn = torch.nn
    out: dict[str, Any] = {}
    for name, dt in _dtypes().items():

        def _run(dt: Any = dt, name: str = name) -> dict[str, Any]:
            conv = nn.Conv2d(256, 256, 3, padding=1).cuda().to(memory_format=torch.channels_last)
            x = torch.randn(8, 256, 128, 128, device="cuda").to(memory_format=torch.channels_last).requires_grad_()
            amp_dtype = None if name == "fp32" else dt

            def step() -> None:
                conv.zero_grad(set_to_none=True)
                x.grad = None
                with _amp(amp_dtype):
                    y = conv(x)
                y.float().sum().backward()

            t = _time_cuda(step)
            flops = 3 * 2 * 8 * 256 * 128 * 128 * 256 * 9
            return {**t, "tflops": flops / (t["median_ms"] / 1000.0) / 1e12}

        out[name] = _guarded(f"conv_{name}", _run)
    return out


def bench_resnet(batch: int = 8, size: int = 512) -> dict[str, Any]:
    """timm resnet34 (random init) train step: FP32 / FP16 autocast + GradScaler / bfloat16 autocast."""
    torch = _torch()
    import timm

    F = torch.nn.functional
    out: dict[str, Any] = {}
    for name, dt in _dtypes().items():

        def _run(dt: Any = dt, name: str = name) -> dict[str, Any]:
            model = timm.create_model("resnet34", pretrained=False).cuda().to(memory_format=torch.channels_last)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
            x = torch.randn(batch, 3, size, size, device="cuda").to(memory_format=torch.channels_last)
            y = torch.randint(0, 1000, (batch,), device="cuda")
            amp_dtype = None if name == "fp32" else dt
            scaler = torch.amp.GradScaler("cuda") if name == "fp16" else None

            def step() -> None:
                opt.zero_grad(set_to_none=True)
                with _amp(amp_dtype):
                    logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

            torch.cuda.reset_peak_memory_stats()
            t = _time_cuda(step)
            res = {**t, "img_per_s": batch / (t["median_ms"] / 1000.0), "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / GB}
            return res

        out[name] = _guarded(f"resnet34_{name}", _run)
    return out


def bench_sdpa() -> dict[str, Any]:
    """FP16 SDPA (B=8, h=8, L=1024, d=64) per backend; an exception marks the backend unavailable."""
    torch = _torch()
    F = torch.nn.functional
    q, k, v = (torch.randn(8, 8, 1024, 64, device="cuda", dtype=torch.float16) for _ in range(3))
    out: dict[str, Any] = {}
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        def ctx(name: str) -> Any:
            return sdpa_kernel(getattr(SDPBackend, name))

    except ImportError:

        def ctx(name: str) -> Any:
            return torch.backends.cuda.sdp_kernel(
                enable_flash=name == "FLASH_ATTENTION",
                enable_mem_efficient=name == "EFFICIENT_ATTENTION",
                enable_math=name == "MATH",
            )

    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
        try:
            with ctx(name):
                t = _time_cuda(lambda: F.scaled_dot_product_attention(q, k, v), warmup=3, iters=10)
            out[name] = {"available": True, **t}
        except (RuntimeError, ValueError, AttributeError) as exc:
            out[name] = {"available": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return out


def bench_nccl(out_dir: Path, timeout_s: float = 300.0) -> dict[str, Any]:
    """Run :mod:`dmgcd.nccl_bench` under torchrun with 2 processes; failure -> WARNING, not error."""
    out_file = Path(out_dir) / "nccl.json"
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "-m", "dmgcd.nccl_bench",
        "--size-mb", "100", "--iters", "20", "--out", str(out_file),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        log.warning("NCCL benchmark timed out after %.0fs", timeout_s)
        return {"status": "timeout", "timeout_s": timeout_s}
    if res.returncode != 0 or not out_file.is_file():
        log.warning("NCCL benchmark failed (rc=%d): %s", res.returncode, res.stderr[-1500:])
        return {"status": "failed", "returncode": res.returncode, "stderr_tail": res.stderr[-3000:]}
    return {"status": "ok", **json.loads(out_file.read_text(encoding="utf-8"))}


# --------------------------------------------------------------------------- decision
def _metric(d: dict[str, Any], *keys: str) -> float | None:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


def decide_precision(resnet: dict[str, Any], gpu_name: str | None, torch_version: str) -> tuple[dict[str, Any], list[str]]:
    """Build the precision lock from resnet34 results.

    Returns:
        ``(lock_dict, warnings)``.

    Raises:
        EnvironmentPreconditionError: FP16/FP32 throughput missing or ratio < 1.5.
    """
    fp32 = _metric(resnet, "fp32", "img_per_s")
    fp16 = _metric(resnet, "fp16", "img_per_s")
    bf16 = _metric(resnet, "bf16", "img_per_s")
    warnings: list[str] = []
    if fp32 is None or fp16 is None:
        raise EnvironmentPreconditionError(
            "resnet34 FP32/FP16 benchmark failed; cannot decide precision", context={"resnet": resnet}
        )
    ratio = fp16 / fp32
    if ratio < FP16_OVER_FP32_MIN:
        raise EnvironmentPreconditionError(
            f"FP16 resnet34 speed-up {ratio:.2f}x < {FP16_OVER_FP32_MIN}x over FP32; expected T4 tensor cores",
            context={"fp16_img_s": fp16, "fp32_img_s": fp32},
        )
    bf_ratio = bf16 / fp16 if bf16 is not None else None
    if bf_ratio is not None and bf_ratio > BF16_ANOMALY:
        msg = f"anomaly: bfloat16 {bf_ratio:.2f}x faster than FP16 on resnet34; lock stays float16"
        log.warning(msg)
        warnings.append(msg)
    lock = {
        "amp_dtype": "float16",
        "fp16_over_fp32_resnet": ratio,
        "bf16_over_fp16_resnet": bf_ratio,
        "gpu": gpu_name,
        "capability": [7, 5],
        "torch": torch_version,
        "decided_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "platform": "kaggle",
    }
    return lock, warnings


# --------------------------------------------------------------------------- requirements
def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?")


def _requires(dist_name: str, extras: set[str]) -> list[str]:
    try:
        reqs = metadata.requires(dist_name) or []
    except metadata.PackageNotFoundError:
        return []
    names: list[str] = []
    for r in reqs:
        req, _, marker = r.partition(";")
        m_extra = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", marker)
        if m_extra and m_extra.group(1) not in extras:
            continue
        m = _REQ_NAME.match(req)
        if m:
            names.append(m.group(1))
    return names


def project_requirements(extras: tuple[str, ...] = ("geo",)) -> dict[str, str]:
    """Pinned versions of the transitive dependency closure of ``dmgcd[extras]`` that is installed.

    Excludes :data:`REQUIREMENTS_EXCLUDE` (torch family, triton, nvidia-*, dmgcd itself).

    Raises:
        EnvironmentPreconditionError: dmgcd is not installed (``pip install -e .`` first).
    """
    try:
        metadata.version("dmgcd")
    except metadata.PackageNotFoundError as exc:
        raise EnvironmentPreconditionError("dmgcd is not installed; run `pip install -e .[geo]`") from exc
    seen: dict[str, str] = {}
    stack = _requires("dmgcd", set(extras))
    while stack:
        name = stack.pop()
        key = _norm(name)
        if key in seen or REQUIREMENTS_EXCLUDE.match(key):
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = f"{dist.metadata['Name']}=={dist.version}"
        stack.extend(_requires(name, set()))
    return dict(sorted(seen.items()))


def write_requirements(path: Path) -> Path:
    """Write ``requirements-kaggle.txt`` (header + one ``name==version`` per line)."""
    reqs = project_requirements()
    header = (
        "# Generated by `python -m dmgcd.env_audit --write-requirements` on Kaggle "
        f"({_dt.date.today().isoformat()}). torch/torchvision/torchaudio/triton/nvidia-* excluded: Kaggle provides them.\n"
    )
    return atomic_write_text(path, header + "\n".join(reqs.values()) + "\n")


def install_missing(timeout_s: float = 1800.0) -> dict[str, Any]:
    """``pip install`` direct dependencies of ``dmgcd[geo]`` that are not installed."""
    wanted = _requires("dmgcd", {"geo"})
    missing = []
    for spec_name in wanted:
        try:
            metadata.version(spec_name)
        except metadata.PackageNotFoundError:
            missing.append(spec_name)
    if not missing:
        return {"status": "nothing_missing"}
    cmd = [sys.executable, "-m", "pip", "install", "-q", *missing]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    return {"status": "ok" if res.returncode == 0 else "failed", "packages": missing, "returncode": res.returncode, "stderr_tail": res.stderr[-2000:]}


# --------------------------------------------------------------------------- orchestration
def _cuda_available() -> tuple[bool, str | None]:
    try:
        import torch
    except ImportError:
        return False, None
    return bool(torch.cuda.is_available()), torch.__version__


def run_audit(out_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Collect everything; returns ``(audit, reasons)`` where ``reasons`` lists PASS-criteria failures.

    Raises:
        EnvironmentPreconditionError: Kaggle without CUDA, or the precision rule fails.
    """
    audit: dict[str, Any] = {
        "platform": platform_name(),
        "kaggle": is_kaggle(),
        "cpu": collect_cpu(),
        "ram": collect_ram(),
        "disks": collect_disks(),
        "versions": collect_versions(),
        "warnings": [],
    }
    cuda, torch_version = _cuda_available()
    if not cuda:
        audit["gpu"] = {"status": "skipped_no_cuda", "torch": torch_version}
        if is_kaggle():
            raise EnvironmentPreconditionError(
                "Kaggle session without CUDA: enable accelerator 'GPU T4 x2' (the precision lock needs it)",
                context={"torch": torch_version},
            )
        return audit, ["local mode without CUDA: lock not written (non-binding)"]
    t0 = time.perf_counter()
    audit["nvidia_smi"] = collect_nvidia_smi()
    tc = collect_torch_cuda()
    audit["gpu"] = tc
    audit["warnings"] += tc["warnings"]
    audit["bandwidth"] = bench_bandwidth()
    audit["nccl"] = bench_nccl(out_dir) if tc["device_count"] >= 2 else {"status": "skipped_single_gpu"}
    if audit["nccl"].get("status") not in ("ok", "skipped_single_gpu"):
        audit["warnings"].append(f"NCCL benchmark: {audit['nccl'].get('status')}")
    audit["matmul"] = bench_matmul()
    audit["conv2d"] = bench_conv()
    audit["resnet34"] = bench_resnet()
    audit["sdpa"] = bench_sdpa()
    audit["bench_seconds"] = time.perf_counter() - t0
    reasons: list[str] = []
    if tc["device_count"] != 2:
        reasons.append(f"expected 2 GPUs, found {tc['device_count']}")
    mm32 = _metric(audit["matmul"], "8192", "fp32", "tflops")
    mm16 = _metric(audit["matmul"], "8192", "fp16", "tflops")
    mm_ratio = (mm16 / mm32) if (mm16 and mm32) else None
    audit["fp16_over_fp32_matmul_8192"] = mm_ratio
    if mm_ratio is None or mm_ratio < FP16_MATMUL_PASS:
        reasons.append(f"FP16 matmul 8192² speed-up {mm_ratio} < {FP16_MATMUL_PASS}x")
    gpu_name = tc["devices"][0]["name"] if tc["devices"] else None
    try:
        lock, warns = decide_precision(audit["resnet34"], gpu_name, tc["torch"])
    except EnvironmentPreconditionError as exc:
        # Keep the measurements for diagnosis before failing with exit 2.
        audit.update(status="FAIL", reasons=[*reasons, exc.message])
        audit["precision_lock"] = {"written": False, "error": exc.message}
        atomic_write_json(Path(out_dir) / "env_audit.json", audit)
        raise
    audit["warnings"] += warns
    if is_kaggle():
        atomic_write_json(lock_path(), lock)
        audit["precision_lock"] = {"written": True, "path": lock_path(), **lock}
    else:
        audit["precision_lock"] = {"written": False, "reason": "lock is written on Kaggle only", **lock}
        reasons.append("not on Kaggle: precision lock not written")
    return audit, reasons


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.env_audit", description="Kaggle 2xT4 audit + precision lock")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--write-requirements", action="store_true", help="write requirements-kaggle.txt (Kaggle only)")
    p.add_argument("--install-missing", action="store_true", help="pip install missing dmgcd[geo] dependencies")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI entry; see module docstring for the PASS criteria and exit codes."""
    args = _parse_args(argv)
    setup_logging(None, args.log_level)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extra: dict[str, Any] = {}
    if args.install_missing:
        extra["install_missing"] = install_missing()
    audit, reasons = run_audit(out)
    audit.update(extra)
    if args.write_requirements:
        if is_kaggle():
            req_path = write_requirements(project_root() / "requirements-kaggle.txt")
            audit["requirements"] = {"written": True, "path": req_path}
        else:
            audit["requirements"] = {"written": False, "reason": "requirements-kaggle.txt is generated on Kaggle only"}
            log.warning("--write-requirements ignored outside Kaggle")
    local = audit["gpu"].get("status") == "skipped_no_cuda"
    status = "LOCAL_NO_CUDA" if local else ("PASS" if not reasons else "FAIL")
    audit["status"] = status
    audit["reasons"] = reasons
    atomic_write_json(out / "env_audit.json", audit)
    summary = [f"env_audit: {status} (platform {audit['platform']}) -> {out / 'env_audit.json'}"]
    summary += [f"  reason: {r}" for r in reasons] + [f"  WARNING {w}" for w in audit["warnings"]]
    if not local:
        lk = audit["precision_lock"]
        summary.append(
            f"  amp_dtype={lk['amp_dtype']} fp16/fp32 resnet={lk['fp16_over_fp32_resnet']:.2f}x "
            f"matmul8192 fp16/fp32={audit.get('fp16_over_fp32_matmul_8192')}"
        )
    return CliResult(status=status, details={"reasons": reasons, "warnings": audit["warnings"]}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
