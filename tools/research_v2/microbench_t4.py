"""Training-step microbenchmark for campaign planning (Phase 01, P01-6). Prepared, NOT run on GPU in Phase 01.

``python tools/research_v2/microbench_t4.py --model bright_unet --crop 640 --batch 8 --out <dir> [--iters 200]``
``python tools/research_v2/microbench_t4.py --model a_r34 --crop 512 --batch 8 --out <dir>``
``python tools/research_v2/microbench_t4.py --model bright_unet --crop 64 --batch 2 --iters 3 --warmup 1 --device cpu --out <dir>``

On CUDA: FP16 only, ``torch.autocast(device_type="cuda", dtype=torch.float16)`` + ``torch.amp.GradScaler("cuda")``,
loss in FP32 (CE + Lovasz-free CE proxy: cross entropy on FP32 logits), order scale(loss).backward -> unscale_ ->
clip_grad_norm_ -> step -> update; ``channels_last``; synthetic tensors with the shapes of the tensor contract, so the
data loader is excluded (measured separately by M2). Reports samples/s, ms/step, peak VRAM and GPU clocks if
``nvidia-smi`` is available. On CPU it runs FP32 as a dry run (``status = DRY_RUN_CPU``): a functional check, never a
throughput measurement. Writes ``microbench_<model>_<crop>_bs<batch>.json`` atomically.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from dmgcd.errors import CliResult, ConfigMismatchError, EnvironmentPreconditionError, cli_entry
from dmgcd.io_utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[2]


def build(name: str) -> tuple[torch.nn.Module, str]:
    """Model and its input style (``concat6`` for the official UNet, ``pair`` for 1.x models)."""
    if name == "bright_unet":
        from dmgcd.models.bright_unet import BrightUNet

        return BrightUNet(in_channels=6, num_classes=4), "concat6"
    cfg_file = {"a_r34": "train_A.yaml", "b_crossattn": "train_B_crossattn.yaml"}.get(name)
    if cfg_file is None:
        raise ConfigMismatchError(f"unknown model {name!r}; expected bright_unet, a_r34 or b_crossattn", context={"model": name})
    from dmgcd.models.registry import build_model

    cfg = yaml.safe_load((ROOT / "configs" / cfg_file).read_text(encoding="utf-8"))
    cfg["pretrained"] = False                                       # throughput does not depend on the weights
    return build_model(types.SimpleNamespace(**cfg), 0.1), "pair"


def _loss(out: Any, target: torch.Tensor) -> torch.Tensor:
    if isinstance(out, dict):
        dmg = out["dmg"].float()
        loc = out["loc"].float()
        return F.cross_entropy(dmg, target.clamp(max=2)) + F.binary_cross_entropy_with_logits(loc[:, 0], (target > 0).float())
    return F.cross_entropy(out.float(), target)


def _clocks() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    r = subprocess.run([exe, "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=10, check=False)
    return r.stdout.strip() or None


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=("bright_unet", "a_r34", "b_crossattn"))
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="microbench_t4")
def main(argv: list[str] | None = None) -> CliResult:
    """Time ``iters`` training steps after ``warmup`` steps and write the result."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    if a.device == "cuda" and not torch.cuda.is_available():
        raise EnvironmentPreconditionError("CUDA requested but not available; use --device cpu for a dry run", context={})
    dev = torch.device(a.device)
    model, style = build(a.model)
    model = model.to(dev).to(memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    cuda = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    g = torch.Generator().manual_seed(0)
    pre = torch.rand(a.batch, 3, a.crop, a.crop, generator=g).to(dev).contiguous(memory_format=torch.channels_last)
    post = torch.rand(a.batch, 1, a.crop, a.crop, generator=g).to(dev).contiguous(memory_format=torch.channels_last)
    target = torch.randint(0, 4, (a.batch, a.crop, a.crop), generator=g).to(dev)
    x6 = torch.cat([pre, post.expand(-1, 3, -1, -1)], dim=1).contiguous(memory_format=torch.channels_last)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
            out = model(x6) if style == "concat6" else model(pre, post)
        loss = _loss(out, target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return float(loss.detach())

    for _ in range(a.warmup):
        step()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    last = 0.0
    for _ in range(a.iters):
        last = step()
    if cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"model": a.model, "crop": a.crop, "batch": a.batch, "iters": a.iters, "warmup": a.warmup, "device": a.device,
           "precision": "fp16_autocast" if cuda else "fp32_cpu_dry_run", "seconds": dt,
           "samples_per_s": a.batch * a.iters / dt, "ms_per_step": 1000 * dt / a.iters, "last_loss": last,
           "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
           "gpu_name": torch.cuda.get_device_name(0) if cuda else None, "clocks_after": _clocks() if cuda else None,
           "torch": torch.__version__}
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(a.out / f"microbench_{a.model}_{a.crop}_bs{a.batch}.json", res)
    return CliResult(status="OK" if cuda else "DRY_RUN_CPU", details=res,
                     summary=[f"{a.model} crop {a.crop} bs {a.batch}: {res['samples_per_s']:.2f} samples/s ({res['precision']})"])


if __name__ == "__main__":
    raise SystemExit(main())
