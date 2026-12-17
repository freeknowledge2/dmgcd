"""FLOPs of one training step (forward + backward, batch 1) on CPU, input of configs/v2/budget_model.yaml (P01-6).

``python tools/research_v2/count_flops.py --out <dir>``

Uses ``torch.utils.flop_counter.FlopCounterMode`` (counts matmul/conv-type ops; elementwise ops, BN and memory traffic
are not counted, so achieved TFLOPS derived from it are a lower bound on hardware utilisation). Models are built with
random weights (``pretrained: false``). Writes ``flops.json``.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from dmgcd.errors import CliResult, cli_entry
from dmgcd.io_utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[2]


def _flops(model: torch.nn.Module, *inputs: torch.Tensor) -> int:
    model.train()
    with FlopCounterMode(display=False) as fc:
        out = model(*inputs)
        total = out.float().sum() if isinstance(out, torch.Tensor) else sum(v.float().sum() for v in out.values())
        total.backward()
    return int(fc.get_total_flops())


@cli_entry("out", command="count_flops_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Count GFLOP per sample for the official BRIGHT UNet (512, 640) and the 1.x models A_r34 and B (512)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    from dmgcd.models.bright_unet import BrightUNet
    from dmgcd.models.registry import build_model

    res: dict[str, Any] = {}
    unet = BrightUNet(in_channels=6, num_classes=4)
    for s in (512, 640):
        res[f"bright_unet_{s}"] = _flops(unet, torch.randn(1, 6, s, s)) / 1e9
    for name, cfg_file in (("a_r34_512", "train_A.yaml"), ("b_crossattn_512", "train_B_crossattn.yaml")):
        cfg = yaml.safe_load((ROOT / "configs" / cfg_file).read_text(encoding="utf-8"))
        cfg["pretrained"] = False
        m = build_model(types.SimpleNamespace(**cfg), 0.1)
        res[name] = _flops(m, torch.randn(1, 3, 512, 512), torch.randn(1, 1, 512, 512)) / 1e9
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(a.out / "flops.json", {"gflop_fwd_bwd_per_sample": res, "torch": torch.__version__})
    return CliResult(status="OK", details=res, summary=[f"{k}: {v:.1f} GFLOP" for k, v in res.items()])


if __name__ == "__main__":
    raise SystemExit(main())
