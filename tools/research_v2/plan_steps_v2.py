"""Freeze the campaign-I configs X01–X03 from an approved X00 report (equal-compute regime A3, P02-8).

``python tools/research_v2/plan_steps_v2.py --x00-report <x00/stage_report.json> --x00-summary <x00/x00_summary.json>
--weights-json <k03/weights/weights_fetch.json> --frozen-dir configs/v2/frozen --quota-per-run-h 3.5 --billing-mult <measured> --x00-approved-by "<name>"
--out configs/v2/campaign1/frozen``

For every model m (B-REDUCED, M1, M2) with s_m = median steady-state end-to-end samples/s of the X00 smoke run
(2x T4, real loader, DDP, global batch 16):

* wall hours available per run W = quota_per_run_h / billing_mult;
* fixed overhead per run O = start-up + data-lock verification (X00 session start) + evaluations + checkpoints;
  evaluations use one common cadence for all arms (every C steps, C = N_min / 4 rounded down to a multiple of 50),
  so learning curves share step points (regime B/C comparisons);
* equal training wall time G = W - max_m O_m (the same G for every arm: regime A, equal compute);
* N_m = floor(G * 3600 * s_m / 16).

Writes ``X0?_*.yaml`` (campaign config + max_steps, eval_every_steps, micro_batch, grad_checkpoint, encoder sha256)
and ``campaign1_plan.json`` (all inputs, the formula values and the predicted quota per run). Refuses unless the X00
verdict is PASS and the owner's approval of the X00 report is named. Nothing is trained here.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.platform_utils import project_root

CAMPAIGN = {"bright_unet": "X01_b_reduced.yaml", "dual_r34_unet": "X02_m1.yaml", "damageformer": "X03_m2.yaml"}
GLOBAL_BATCH = 16
STARTUP_H = 0.15  # container start, setup cell, model build, lock verification: ESTIMATED; plan() reports the X00 smoke
# session start times next to it (startup_check) so the owner can compare before approving; it is not adjusted automatically


def plan(x00: dict[str, Any], weights: dict[str, Any], quota_per_run_h: float, billing: float) -> dict[str, Any]:
    """Pure computation of the frozen values (see module docstring)."""
    per = x00["per_model"]
    rows: dict[str, Any] = {}
    for m in CAMPAIGN:
        r = per.get(m) or {}
        sm = (r.get("smoke") or {}).get("samples_per_s_global_steady") or []
        if not sm:
            raise DataIntegrityError(f"X00 has no steady-state smoke throughput for {m}", context={"model": m})
        val = [v for v in (r["smoke"].get("validation_s_fold_A") or []) if v]
        ck = [v for v in (r["smoke"].get("checkpoint_save_s") or []) if v]
        rows[m] = {"samples_per_s": statistics.median(sm), "eval_s": max(val) if val else None,
                   "ckpt_s": statistics.median(ck) if ck else 0.0, "micro_batch": r["micro_batch"], "grad_checkpoint": r["grad_checkpoint"]}
        if rows[m]["eval_s"] is None:
            raise DataIntegrityError(f"X00 has no fold-A validation time for {m}", context={"model": m})
    wall_h = quota_per_run_h / billing
    # first pass without evaluations to fix the common cadence, then the overheads with it
    g0 = wall_h - STARTUP_H
    n0 = {m: g0 * 3600 * v["samples_per_s"] / GLOBAL_BATCH for m, v in rows.items()}
    cadence = max(50, int(min(n0.values()) / 4) // 50 * 50)
    for _ in range(3):  # overheads depend on N through the number of evaluations; converges in 1-2 passes
        over = {m: STARTUP_H + (math.floor(n0[m] / cadence) * v["eval_s"] + (wall_h * 4 + math.floor(n0[m] / cadence)) * v["ckpt_s"]) / 3600
                for m, v in rows.items()}
        g = wall_h - max(over.values())
        if g <= 0:
            raise ConfigMismatchError(f"quota per run {quota_per_run_h} h at billing x{billing} leaves no training time", context=over)
        n0 = {m: g * 3600 * v["samples_per_s"] / GLOBAL_BATCH for m, v in rows.items()}
    steps = {m: int(math.floor(n0[m])) for m in rows}
    out = {"wall_h_per_run": wall_h, "train_h_equal_G": round(g, 4), "eval_every_steps": cadence, "billing_mult": billing,
           "quota_per_run_h": quota_per_run_h, "models": {}}
    for m, v in rows.items():
        out["models"][m] = {**v, "max_steps": steps[m], "n_evals": steps[m] // cadence, "overhead_h": round(over[m], 4),
                            "predicted_quota_h": round((g + over[m]) * billing, 3), "samples_seen": steps[m] * GLOBAL_BATCH,
                            "encoder_weights_sha256": (weights.get(m) or {}).get("sha256")}
    return out


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--x00-report", type=Path, required=True)
    ap.add_argument("--x00-summary", type=Path, required=True)
    ap.add_argument("--weights-json", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, required=True,
                    help="committed frozen folds (configs/v2/frozen): dataset_lock.json and access_policy_frozen.json are sha-pinned")
    ap.add_argument("--quota-per-run-h", type=float, default=3.5)
    ap.add_argument("--billing-mult", type=float, required=True, help="measured quota-h per wall-h of GPU T4 x2 (X00Quota)")
    ap.add_argument("--x00-approved-by", required=True)
    ap.add_argument("--out", type=Path, default=project_root() / "configs" / "v2" / "campaign1" / "frozen")
    return ap.parse_args(argv)


@cli_entry("out", command="plan_steps_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Check the X00 verdict, compute and write the frozen configs."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    rep = json.loads(a.x00_report.read_text(encoding="utf-8"))
    if rep.get("stage") != "X00" or rep.get("verdict") != "PASS":
        raise DataIntegrityError(f"X00 verdict is {rep.get('verdict')!r}; the campaign is planned only from a PASS report", context={})
    x00 = json.loads(a.x00_summary.read_text(encoding="utf-8"))
    weights = {r["model"]: r for r in json.loads(a.weights_json.read_text(encoding="utf-8"))["files"]}
    res = plan(x00, weights, a.quota_per_run_h, a.billing_mult)
    pins = {}
    for key, name in (("dataset_lock_sha256", "dataset_lock.json"), ("access_policy_sha256", "access_policy_frozen.json")):
        f = a.frozen_dir / name
        if not f.is_file():
            raise DataIntegrityError(f"{f} not found: run kaggle_v2.ps1 -Action FreezeCommit after K02 first", context={"path": str(f)})
        pins[key] = sha256_file(f)
    res["pinned_inputs"] = pins
    res["startup_check"] = {"startup_h_assumed": STARTUP_H, "x00_smoke_session_start_wall_s": {
        m: (x00.get("per_model", {}).get(m, {}).get("smoke") or {}).get("session_starts_wall_s") for m in CAMPAIGN}}
    a.out.mkdir(parents=True, exist_ok=True)
    for m, fname in CAMPAIGN.items():
        cfg = yaml.safe_load((project_root() / "configs" / "v2" / "campaign1" / fname).read_text(encoding="utf-8"))
        v = res["models"][m]
        cfg.update(max_steps=v["max_steps"], eval_every_steps=res["eval_every_steps"], micro_batch=v["micro_batch"],
                   grad_checkpoint=bool(v["grad_checkpoint"]), **pins)
        if m != "bright_unet":
            if not v["encoder_weights_sha256"]:
                raise DataIntegrityError(f"no encoder weights sha256 for {m} in {a.weights_json}", context={})
            cfg["encoder_weights_sha256"] = v["encoder_weights_sha256"]
        head = (f"# FROZEN by plan_steps_v2.py from X00 (report sha256 {sha256_file(a.x00_report)[:16]}..., approved by "
                f"{a.x00_approved_by}); equal-compute regime A3: G = {res['train_h_equal_G']} h training on 2x T4.\n")
        atomic_write_text(a.out / fname, head + yaml.safe_dump(cfg, sort_keys=False))
    res.update(x00_report_sha256=sha256_file(a.x00_report), x00_summary_sha256=sha256_file(a.x00_summary), x00_approved_by=a.x00_approved_by)
    atomic_write_json(a.out / "campaign1_plan.json", res)
    return CliResult(status="FROZEN", details=res, summary=[f"{m}: max_steps {v['max_steps']}, predicted {v['predicted_quota_h']} quota-h"
                                                             for m, v in res["models"].items()])


if __name__ == "__main__":
    raise SystemExit(main())
