"""Decide Model B: ChangeMamba only after a binding sm_75 kernel gate, otherwise CrossAttn-UNet; pick its batch.

``python -m dmgcd.model_b_gate --out reports`` writes ``<out>/model_b.json``::

    {"model": "crossattn_unet" | "changemamba", "config": "configs/train_B_*.yaml", "reason": ...,
     "binding": bool, "batch_size": int, "ddp": bool, "overrides": ["batch_size=6", "ddp=true"],
     "batch_probe": {...}, "benchmark": {...}, "kernel_gate": {...}, "decided_at": ...}

1. ``reports/kernel_gate.json`` not PASS / not binding / not from Kaggle, ChangeMamba not available
   (:func:`dmgcd.models.changemamba_wrapper.changemamba_status`) or no CUDA -> ``crossattn_unet`` with the
   reason. Otherwise both models run 50 FP16 training iterations (AGENTS.md contract: autocast float16,
   GradScaler, FP32 loss) on random 4x512² batches: ChangeMamba must have zero NaN/Inf, max_mem < 15 GB and
   at least 0.5x the CrossAttn-UNet throughput measured here; any failure -> fallback with the reason.
2. Batch rule for the chosen model (CUDA only): one FP16 fwd+bwd+step at batch 8, 6, 4 on 512², each in a
   separate process (``--probe``, ``torch.cuda.reset_peak_memory_stats``); the largest batch with
   max_mem < 15 GB wins, batch < 6 adds ``ddp: true``. Even batch 4 over the limit: ChangeMamba falls back
   to CrossAttn-UNet ("OOM"), CrossAttn-UNet itself -> QualityGateError (exit 8). Without CUDA the batch
   of the config is kept and the probe is recorded as skipped.

Exit 0 for every decision (a fallback is a result, not an error); 8 only for the CrossAttn-UNet OOM.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from dmgcd.errors import CliResult, QualityGateError, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.losses import DamageLoss
from dmgcd.models.changemamba_wrapper import changemamba_status
from dmgcd.models.registry import build_model
from dmgcd.platform_utils import project_root
from dmgcd.precision import load_precision_lock

__all__ = ["MODEL_CONFIGS", "MEM_LIMIT_GB", "BATCH_CANDIDATES", "read_kernel_gate", "fp16_steps", "decide", "main"]

log = logging.getLogger(__name__)

MODEL_CONFIGS = {"crossattn_unet": "configs/train_B_crossattn.yaml", "changemamba": "configs/train_B_changemamba.yaml"}
MEM_LIMIT_GB = 15.0
BATCH_CANDIDATES = (8, 6, 4)
BENCH_BATCH = 4
TILE = 512
MIN_SPEED_RATIO = 0.5
_PROBE_TIMEOUT_S = 900


def read_kernel_gate(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """``(report, None)`` when the gate allows ChangeMamba, else ``(report_or_None, reason)``."""
    if not path.is_file():
        return None, f"gate not binding: {path} not found"
    try:
        gate = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"gate not binding: {path} unreadable ({exc})"
    if gate.get("binding") is not True or gate.get("platform") != "kaggle":
        return gate, f"gate not binding (binding={gate.get('binding')}, platform={gate.get('platform')})"
    if gate.get("status") != "PASS":
        return gate, f"kernel gate {gate.get('status')}: {gate.get('reasons')}"
    return gate, None


def _model_cfg(model: str, root: Path) -> Any:
    from dmgcd.train import load_train_config

    cfg, _ = load_train_config(root / MODEL_CONFIGS[model])
    return dataclasses.replace(cfg, pretrained=False)  # memory/speed do not depend on the weights; no download


def fp16_steps(model: torch.nn.Module, batch: int, iters: int, device: torch.device, size: int = TILE, seed: int = 0) -> dict[str, Any]:
    """``iters`` FP16 training steps on random data (autocast float16, GradScaler, FP32 loss, AdamW).

    Returns:
        ``{"it_s", "max_mem_gb", "non_finite", "iters", "batch"}``; ``it_s`` excludes the first step
        (allocation / cuDNN autotuning).
    """
    amp = load_precision_lock(require=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model = model.to(device).train()
    crit = DamageLoss(dmg_class_weights=torch.ones(3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    pre = torch.randn(batch, 3, size, size, generator=g).to(device).contiguous(memory_format=torch.channels_last)
    post = torch.randn(batch, 1, size, size, generator=g).to(device).contiguous(memory_format=torch.channels_last)
    mask = torch.randint(0, 4, (batch, size, size), generator=g).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    non_finite = 0
    t0 = time.monotonic()
    for i in range(iters):
        if i == 1:
            torch.cuda.synchronize(device)
            t0 = time.monotonic()
        with torch.autocast(device_type="cuda", dtype=amp):
            out = model(pre, post)
        if not all(bool(torch.isfinite(v).all()) for v in out.values()):
            non_finite += 1
        loss, _ = crit({k: v.float() for k, v in out.items()}, mask)
        if not bool(torch.isfinite(loss)):
            non_finite += 1
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize(device)
    timed = max(1, iters - 1)
    return {"it_s": timed / max(1e-9, time.monotonic() - t0), "max_mem_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
            "non_finite": non_finite, "iters": iters, "batch": batch}


def _probe_subprocess(model: str, batch: int, out: Path) -> dict[str, Any]:
    """Run ``--probe`` in a fresh process (clean CUDA allocator) and read its report."""
    probe_dir = out / "probes" / f"{model}_b{batch}"
    cmd = [sys.executable, "-m", "dmgcd.model_b_gate", "--probe", "--model", model, "--batch", str(batch), "--out", str(probe_dir)]
    log.info("memory probe: %s", " ".join(cmd))
    res = subprocess.run(cmd, cwd=project_root(), capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S)
    rep_path = probe_dir / "report_model_b_gate.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    details = rep.get("details", {})
    if res.returncode != 0 or "max_mem_gb" not in details:
        tail = (res.stdout + res.stderr).strip().splitlines()[-5:]
        oom = "out of memory" in (res.stdout + res.stderr).lower()
        return {"batch": batch, "ok": False, "exit_code": res.returncode, "oom": oom, "max_mem_gb": math.inf if oom else None, "tail": tail}
    return {"batch": batch, "ok": True, "exit_code": 0, "oom": False, "max_mem_gb": float(details["max_mem_gb"]), "it_s": details.get("it_s")}


def _pick_batch(probes: list[dict[str, Any]]) -> int | None:
    fits = [p["batch"] for p in probes if p["ok"] and p["max_mem_gb"] < MEM_LIMIT_GB]
    return max(fits) if fits else None


def decide(out: Path, kernel_gate: Path, bench_iters: int = 50, root: Path | None = None) -> dict[str, Any]:
    """Full decision (module docstring) -> the ``model_b.json`` payload (not written here).

    Raises:
        QualityGateError: CrossAttn-UNet does not fit even at batch 4 (exit 8).
    """
    root = Path(root) if root is not None else project_root()
    gate, reason = read_kernel_gate(kernel_gate)
    cuda = torch.cuda.is_available()
    model = "crossattn_unet"
    benchmark: dict[str, Any] = {}
    if reason is None:
        status = changemamba_status(root, kernel_gate)
        if not status.available:
            reason = "changemamba unavailable: " + "; ".join(status.reasons)
        elif not cuda:
            reason = "no CUDA for the ChangeMamba FP16 benchmark"
        else:
            device = torch.device("cuda:0")
            try:
                benchmark["changemamba"] = fp16_steps(build_model(_model_cfg("changemamba", root), bldg_prior=0.2), BENCH_BATCH, bench_iters, device)
            except (RuntimeError, ImportError, ValueError) as exc:  # CUDA OOM / kernel errors / bad mapping: fallback with the reason
                log.warning("changemamba FP16 benchmark failed: %s: %s", type(exc).__name__, exc)
                benchmark["changemamba"] = {"error": f"{type(exc).__name__}: {exc}"}
            torch.cuda.empty_cache()
            benchmark["crossattn_unet"] = fp16_steps(build_model(_model_cfg("crossattn_unet", root), bldg_prior=0.2), BENCH_BATCH, bench_iters, device)
            cm, ca = benchmark["changemamba"], benchmark["crossattn_unet"]
            problems = []
            if "error" in cm:
                problems.append(f"benchmark error {cm['error']}")
            else:
                if cm["non_finite"]:
                    problems.append(f"{cm['non_finite']} non-finite steps")
                if cm["max_mem_gb"] >= MEM_LIMIT_GB:
                    problems.append(f"max_mem {cm['max_mem_gb']:.2f} GB >= {MEM_LIMIT_GB}")
                if cm["it_s"] < MIN_SPEED_RATIO * ca["it_s"]:
                    problems.append(f"throughput {cm['it_s']:.2f} it/s < {MIN_SPEED_RATIO} x crossattn {ca['it_s']:.2f}")
            if problems:
                reason = "changemamba benchmark failed: " + "; ".join(problems)
            else:
                model = "changemamba"
                reason = "kernel gate PASS (binding) and benchmark passed"
    assert reason is not None
    cfg = _model_cfg(model, root)
    batch_probe: dict[str, Any]
    if not cuda:
        batch, ddp = int(cfg.batch_size), bool(cfg.ddp)
        batch_probe = {"status": "SKIPPED_NO_CUDA", "note": f"batch {batch} / ddp {ddp} taken from {MODEL_CONFIGS[model]}"}
    else:
        probes = [_probe_subprocess(model, b, out) for b in BATCH_CANDIDATES]
        chosen = _pick_batch(probes)
        if chosen is None and model == "changemamba":
            log.warning("changemamba does not fit at batch %s: falling back to crossattn_unet (OOM)", BATCH_CANDIDATES)
            model, reason = "crossattn_unet", "changemamba OOM at batch 4 (> 15 GB)"
            cfg = _model_cfg(model, root)
            probes = [_probe_subprocess(model, b, out) for b in BATCH_CANDIDATES]
            chosen = _pick_batch(probes)
        if chosen is None:
            raise QualityGateError(
                f"crossattn_unet does not fit in {MEM_LIMIT_GB} GB even at batch {min(BATCH_CANDIDATES)}",
                context={"probes": probes},
            )
        batch, ddp = int(chosen), bool(chosen < 6)
        batch_probe = {"status": "MEASURED", "probes": probes, "limit_gb": MEM_LIMIT_GB}
    overrides = []
    if batch != int(cfg.batch_size):
        overrides.append(f"batch_size={batch}")
    if ddp != bool(cfg.ddp):
        overrides.append(f"ddp={'true' if ddp else 'false'}")
    return {
        "model": model, "config": MODEL_CONFIGS[model], "reason": reason,
        "binding": bool(gate.get("binding")) if isinstance(gate, dict) else False,
        "batch_size": batch, "ddp": ddp, "overrides": overrides, "batch_probe": batch_probe, "benchmark": benchmark,
        "kernel_gate": {k: gate.get(k) for k in ("status", "binding", "platform", "reasons")} if isinstance(gate, dict) else None,
        "decided_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.model_b_gate", description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--kernel-gate", type=Path, default=None, help="default <repo>/reports/kernel_gate.json")
    p.add_argument("--bench-iters", type=int, default=50)
    p.add_argument("--probe", action="store_true", help="internal: one memory probe (used in a subprocess)")
    p.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="crossattn_unet")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="model_b_gate")
def main(argv: list[str]) -> CliResult:
    """CLI entry point (see module docstring)."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    if args.probe:
        if not torch.cuda.is_available():
            raise QualityGateError("--probe needs CUDA", context={"model": args.model})
        res = fp16_steps(build_model(_model_cfg(args.model, project_root()), bldg_prior=0.2), args.batch, 2, torch.device("cuda:0"))
        return CliResult(status="OK", details=res, summary=[f"probe {args.model} batch {args.batch}: max_mem {res['max_mem_gb']:.2f} GB"])
    gate_path = Path(args.kernel_gate) if args.kernel_gate is not None else project_root() / "reports" / "kernel_gate.json"
    decision = decide(out, gate_path, args.bench_iters)
    atomic_write_json(out / "model_b.json", decision)
    summary = [
        f"model_b_gate: {decision['model']} ({decision['reason']})",
        f"  batch_size {decision['batch_size']}, ddp {decision['ddp']}, probe {decision['batch_probe']['status']} -> {out / 'model_b.json'}",
    ]
    return CliResult(status="OK", details=decision, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
