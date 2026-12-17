"""Training-step microbenchmark for campaign planning (Phase 01, P01-6). Prepared, NOT run on GPU in Phase 01.

``python tools/research_v2/microbench_t4.py --model bright_unet --crop 640 --batch 8 --out <dir> [--iters 200]``
``python tools/research_v2/microbench_t4.py --model a_r34 --crop 512 --batch 8 --out <dir>``
``python tools/research_v2/microbench_t4.py --model bright_unet --crop 64 --batch 2 --iters 3 --warmup 1 --device cpu --out <dir>``
DDP (Phase 01B): ``torchrun --standalone --nproc_per_node 2 tools/research_v2/microbench_t4.py --model bright_unet --crop 640
--batch 8 --out <dir>`` (``--batch`` is per rank; the result reports global samples/s and the DDP efficiency needs the
1-GPU run of the same config: eff = global_2gpu / (2 * single_gpu)). ``--official-loss`` uses CE + 0.75 Lovasz
(the B-REDUCED loss) instead of the CE proxy. On CUDA the precision lock is required (``dmgcd.precision``).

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
from dmgcd.precision import load_precision_lock
from dmgcd.v2.dist import all_gather_objects, destroy, init_from_env

ROOT = Path(__file__).resolve().parents[2]


V2_MODELS = ("v2_bright_unet", "dual_r34_unet", "damageformer")


def build(name: str, grad_checkpoint: bool = False) -> tuple[torch.nn.Module, str]:
    """Model and its input style (``concat6`` official UNet, ``pair`` 1.x models, ``v2`` campaign-I models on uint8)."""
    if name in V2_MODELS:
        from dmgcd.v2.models import build_model

        return build_model({"model": name.removeprefix("v2_"), "grad_checkpoint": grad_checkpoint}), "v2"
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


def _loss(out: Any, target: torch.Tensor, official: bool = False) -> torch.Tensor:
    if official and not isinstance(out, dict):
        from dmgcd.v2.train import loss_fn

        return loss_fn(out, target, 0.75)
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
    ap.add_argument("--model", required=True, choices=("bright_unet", "a_r34", "b_crossattn", *V2_MODELS))
    ap.add_argument("--micro-batch", type=int, default=None, help="v2 models: gradient accumulation micro-batch per rank")
    ap.add_argument("--grad-checkpoint", action="store_true", help="damageformer: checkpoint every Swin stage")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--official-loss", action="store_true", help="CE + 0.75 Lovasz (B-REDUCED) instead of the CE proxy")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="microbench_t4")
def main(argv: list[str] | None = None) -> CliResult:
    """Time ``iters`` training steps after ``warmup`` steps and write the result."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    if a.device == "cuda" and not torch.cuda.is_available():
        raise EnvironmentPreconditionError("CUDA requested but not available; use --device cpu for a dry run", context={})
    info, dev = init_from_env(a.device)
    try:
        return _bench(a, info, dev)
    finally:
        destroy(info)


def _bench(a: argparse.Namespace, info: Any, dev: torch.device) -> CliResult:
    cuda = dev.type == "cuda"
    if cuda:
        load_precision_lock(require=True)
    model, style = build(a.model, a.grad_checkpoint)
    model = model.to(dev).to(memory_format=torch.channels_last).train()
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if info.enabled:
        if cuda:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[info.local_rank] if cuda else None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    g = torch.Generator().manual_seed(1000 + info.rank)
    pre = torch.rand(a.batch, 3, a.crop, a.crop, generator=g).to(dev).contiguous(memory_format=torch.channels_last)
    post = torch.rand(a.batch, 1, a.crop, a.crop, generator=g).to(dev).contiguous(memory_format=torch.channels_last)
    target = torch.randint(0, 4, (a.batch, a.crop, a.crop), generator=g).to(dev)
    x6 = torch.cat([pre, post.expand(-1, 3, -1, -1)], dim=1).contiguous(memory_format=torch.channels_last)
    micro = int(a.micro_batch or a.batch)
    if a.batch % micro:
        raise ConfigMismatchError(f"--batch {a.batch} not divisible by --micro-batch {micro}", context={})
    pre8 = torch.randint(0, 256, (a.batch, 3, a.crop, a.crop), dtype=torch.uint8, generator=g).to(dev)
    post8 = torch.randint(0, 256, (a.batch, 1, a.crop, a.crop), dtype=torch.uint8, generator=g).to(dev)
    target_v2 = target.clone()
    target_v2[:, :8] = 255  # the campaign loss ignores 255 (padding / unlabeled); legacy proxies keep the plain target

    def step_v2() -> float:
        """Exactly the trainer's step (dmgcd.v2.train.Trainer.train_step) without data loading: micro-batches with
        no_sync, FP32 loss_for, no clipping (campaign default clip_grad_norm 0)."""
        import contextlib

        from dmgcd.v2.models import loss_for

        opt.zero_grad(set_to_none=True)
        acc, total = a.batch // micro, 0.0
        for i in range(acc):
            sl = slice(i * micro, (i + 1) * micro)
            ctx = model.no_sync() if (info.enabled and i < acc - 1) else contextlib.nullcontext()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
                    out = model(pre8[sl], post8[sl])
                loss = loss_for(a.model.removeprefix("v2_"), out, target_v2[sl])
                scaler.scale(loss / acc).backward()
            total += float(loss.detach()) / acc
        scaler.unscale_(opt)
        scaler.step(opt)
        scaler.update()
        return total

    def step() -> float:
        if style == "v2":
            return step_v2()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
            out = model(x6) if style == "concat6" else model(pre, post)
        loss = _loss(out, target, a.official_loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return float(loss.detach())

    t_w = time.perf_counter()
    for _ in range(a.warmup):
        step()
    if cuda:
        torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_w
    peak_warm = (torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9) if cuda else (None, None)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    info.barrier()
    t0 = time.perf_counter()
    last = 0.0
    step_times: list[float] = []
    for _ in range(a.iters):
        ts = time.perf_counter()
        last = step()
        if cuda:
            torch.cuda.synchronize()  # per-step timing for the steady-state distribution (adds no work)
        step_times.append(time.perf_counter() - ts)
    if cuda:
        torch.cuda.synchronize()
    info.barrier()
    dt = time.perf_counter() - t0
    st = sorted(step_times)
    per_rank = {"rank": info.rank, "seconds": dt, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
                "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if cuda else None,
                "peak_vram_warmup_alloc_reserved_gb": peak_warm, "warmup_s": warmup_s,
                "step_ms_p50": 1000 * st[len(st) // 2], "step_ms_p90": 1000 * st[min(len(st) - 1, int(0.9 * len(st)))],
                "step_ms_max": 1000 * st[-1],
                "gpu_name": torch.cuda.get_device_name(dev) if cuda else None}
    ranks = all_gather_objects(per_rank, info)
    world = info.world_size
    slowest = max(r["seconds"] for r in ranks)  # type: ignore[index]
    res = {"model": a.model, "crop": a.crop, "batch_per_rank": a.batch, "world_size": world, "ddp": info.enabled,
           "backend": info.backend, "iters": a.iters, "warmup": a.warmup, "parameters": n_params, "trainable_parameters": n_trainable, "device": a.device,
           "loss": ("loss_for (campaign loss)" if style == "v2" else "ce_plus_0.75_lovasz" if a.official_loss else "ce_proxy"),
           "micro_batch_per_rank": micro, "accum_steps": a.batch // micro, "global_batch": world * a.batch,
           "grad_checkpoint": bool(a.grad_checkpoint), "sample_definition": f"one {a.crop}x{a.crop} crop (pre RGB + post SAR + mask)",
           "precision": "fp16_autocast" if cuda else "fp32_cpu_dry_run", "seconds": slowest,
           "samples_per_s": world * a.batch * a.iters / slowest, "samples_per_s_per_rank": a.batch * a.iters / slowest,
           "ms_per_step": 1000 * slowest / a.iters, "last_loss": last, "ranks": ranks,
           "clocks_after": _clocks() if cuda else None, "torch": torch.__version__,
           "cuda_version": torch.version.cuda, "nccl": ".".join(map(str, torch.cuda.nccl.version())) if cuda else None}
    if info.main:
        a.out.mkdir(parents=True, exist_ok=True)
        tag = f"_ddp{world}" if info.enabled else ""
        tag += f"_mb{micro}" if micro != a.batch else ""
        tag += "_gc" if a.grad_checkpoint else ""
        atomic_write_json(a.out / f"microbench_{a.model}_{a.crop}_bs{a.batch}{tag}.json", res)
    return CliResult(status="OK" if cuda else "DRY_RUN_CPU", details=res,
                     summary=[f"{a.model} crop {a.crop} bs {a.batch}x{world}: {res['samples_per_s']:.2f} samples/s ({res['precision']})"])


if __name__ == "__main__":
    raise SystemExit(main())
