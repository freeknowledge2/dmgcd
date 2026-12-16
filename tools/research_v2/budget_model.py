"""GPU budget model of DMGCD 2.0 (Phase 01, P01-6): physical GPU-h, wall-clock, Kaggle quota hours. CPU only.

``python tools/research_v2/budget_model.py [--config configs/v2/budget_model.yaml] [--out reports/v2/budget]``

For every scenario (conservative / realistic / optimistic) and both 2xT4 accounting hypotheses (a 2xT4 session
burns quota at 1x or 2x its wall-clock; UNKNOWN until verified) it computes, per run and per campaign:

* training-only physical GPU-h = samples / throughput / 3600; throughput is the 1.x measurement where one exists,
  otherwise achieved TFLOPS x 1000 / measured GFLOP per sample;
* end-to-end physical GPU-h = training x (1 + eval overhead);
* wall-clock: single-GPU runs are packed two per session (one per T4), DDP runs use both T4 at ``ddp_efficiency``;
* sessions = ceil(wall / max_wall_h); each adds ``session_overhead_h`` (start, install, data mount, prewarm);
* quota h = (wall + overheads + fixed items) x (1 + reserve) x accounting factor.

Outputs ``budget_model.json`` and ``budget_tables.md``. No GPU, no network; all inputs live in the YAML file.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import yaml

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text


def run_cost(run: dict[str, Any], model: dict[str, Any], sc: dict[str, Any]) -> dict[str, float]:
    """Cost of one run under one scenario (hours)."""
    if model.get("measured_img_s"):
        thr = float(model["measured_img_s"]) * float(sc.get("measured_factor", 1.0))   # measured in 1.x on one T4
    else:
        thr = sc["achieved_tflops"] * 1000.0 / model["gflop"]      # samples/s on one T4 from FLOPs
    train_h = run["samples"] / thr / 3600.0
    e2e_h = train_h * (1.0 + sc["eval_overhead_frac"])
    if run.get("gpus", 1) == 2:
        wall = e2e_h / (2 * sc["ddp_efficiency"])
        phys = wall * 2
    else:
        wall = e2e_h / 2.0                                          # packed: two independent runs per session
        phys = e2e_h
    return {"samples_per_s_per_gpu": thr, "train_gpu_h": train_h, "e2e_gpu_h": e2e_h, "physical_gpu_h": phys, "wall_h_share": wall}


def campaign_cost(items: dict[str, Any], models: dict[str, Any], sc: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
    """Aggregate a campaign: per-run rows and totals."""
    rows = []
    wall = 0.0
    phys = 0.0
    train = 0.0
    for run in items.get("runs", []):
        if run["model"] not in models:
            raise DataIntegrityError(f"unknown model {run['model']!r} in run {run['id']}", context={"run": run["id"]})
        c = run_cost(run, models[run["model"]], sc)
        n = int(run.get("n_runs", 1))
        rows.append({"id": run["id"], "n_runs": n, **{k: v * (n if k != "samples_per_s_per_gpu" else 1) for k, v in c.items()},
                     "note": run.get("note", "")})
        wall += c["wall_h_share"] * n
        phys += c["physical_gpu_h"] * n
        train += c["train_gpu_h"] * n
    fixed = sum(float(f["wall_h"]) for f in items.get("fixed", []))
    sessions = max(1, math.ceil((wall + fixed) / session["max_wall_h"])) if (wall + fixed) > 0 else 0
    overhead = sessions * sc["session_overhead_h"]
    base = wall + fixed + overhead
    with_reserve = base * (1.0 + sc["reserve_frac"])
    return {"rows": rows, "train_gpu_h": train, "physical_gpu_h": phys + fixed * session["gpus_per_session"],
            "wall_h": wall + fixed, "sessions": sessions, "session_overhead_h": overhead,
            "quota_h_1x": with_reserve, "quota_h_2x": 2 * with_reserve}


def campaign2_by_seeds(spec: dict[str, Any], models: dict[str, Any], sc: dict[str, Any], session: dict[str, Any]) -> list[dict[str, Any]]:
    """Campaign 2 totals for each seed count."""
    out = []
    for n in spec["seeds"]:
        runs = [{"id": f"{p['id']}_x{p['n_configs']}cfg_{n}seeds", "model": p["model"], "samples": p["samples"],
                 "n_runs": p["n_configs"] * n, "gpus": p.get("gpus", 1)} for p in spec["per_seed"]]
        c = campaign_cost({"runs": runs, "fixed": [{"id": "holdout_eval", "wall_h": 0.5}]}, models, sc, session)
        out.append({"seeds": n, **{k: v for k, v in c.items() if k != "rows"}})
    return out


def build(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute every scenario."""
    if cfg.get("schema") != "dmgcd.budget_model/1":
        raise DataIntegrityError("budget config must have schema dmgcd.budget_model/1", context={})
    res: dict[str, Any] = {"scenarios": {}}
    for name, sc in cfg["scenarios"].items():
        r: dict[str, Any] = {}
        for cname, items in cfg["campaigns"].items():
            if "per_seed" in items:
                r[cname] = campaign2_by_seeds(items, cfg["models"], sc, cfg["session"])
            else:
                r[cname] = campaign_cost(items, cfg["models"], sc, cfg["session"])
        res["scenarios"][name] = r
    res["calibration_check"] = {m: {"predicted_img_s_conservative": cfg["scenarios"]["conservative"]["achieved_tflops"] * 1000 / v["gflop"],
                                    "measured_img_s": v.get("measured_img_s")} for m, v in cfg["models"].items()}
    return res


def _md(res: dict[str, Any]) -> str:
    L = ["# GPU budget model (generated by tools/research_v2/budget_model.py)", ""]
    for name, r in res["scenarios"].items():
        L.append(f"## Scenario: {name}\n")
        L.append("| campaign | train GPU-h | physical GPU-h | wall h | sessions | quota h (2xT4=1x) | quota h (2xT4=2x) |")
        L.append("|---|---|---|---|---|---|---|")
        for cname, c in r.items():
            if isinstance(c, list):
                for row in c:
                    L.append(f"| {cname} ({row['seeds']} seeds) | {row['train_gpu_h']:.1f} | {row['physical_gpu_h']:.1f} | {row['wall_h']:.1f} | "
                             f"{row['sessions']} | {row['quota_h_1x']:.1f} | {row['quota_h_2x']:.1f} |")
            else:
                L.append(f"| {cname} | {c['train_gpu_h']:.1f} | {c['physical_gpu_h']:.1f} | {c['wall_h']:.1f} | {c['sessions']} | "
                         f"{c['quota_h_1x']:.1f} | {c['quota_h_2x']:.1f} |")
        L.append("")
        L.append("| run (campaign1 / b0off_full) | runs | samples/s per T4 | train GPU-h | physical GPU-h |")
        L.append("|---|---|---|---|---|")
        for cname in ("campaign1", "b0off_full_recipe"):
            for row in r[cname]["rows"]:
                L.append(f"| {row['id']} | {row['n_runs']} | {row['samples_per_s_per_gpu']:.2f} | {row['train_gpu_h']:.1f} | {row['physical_gpu_h']:.1f} |")
        L.append("")
    return "\n".join(L) + "\n"


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/v2/budget_model.yaml"))
    ap.add_argument("--out", type=Path, default=Path("reports/v2/budget"))
    return ap.parse_args(argv)


@cli_entry("out", command="budget_model_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Read the config, compute all scenarios, write JSON and Markdown."""
    args = _parse(list(sys.argv[1:] if argv is None else argv))
    if not args.config.is_file():
        raise DataIntegrityError(f"budget config not found: {args.config}", context={"path": str(args.config)})
    res = build(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "budget_model.json", res)
    atomic_write_text(args.out / "budget_tables.md", _md(res))
    return CliResult(status="OK", details={"out": str(args.out)})


if __name__ == "__main__":
    raise SystemExit(main())
