"""Freeze the campaign-I configs X01–X03 from an approved X00 report (equal-compute regime A3, P02-8).

``python tools/research_v2/plan_steps_v2.py --x00-report <x00/stage_report.json> --x00-summary <x00/x00_summary.json>
--weights-json <k03/weights/weights_fetch.json> --frozen-dir configs/v2/frozen --quota-per-run-h 3.5 --billing-mult <measured> --x00-approved-by "<name>"
--out configs/v2/campaign1/frozen``

The computation is :func:`dmgcd.v2.x00_schema.equal_compute_plan` (shared with the X00 report, which uses the same
function for its preliminary projection): common training time G for every arm (regime A), the same number of
evaluations per arm at the same fractions of G, the full fold-A validation cost scaled from the measured subset with a margin, the final evaluation of
last.pt, checkpoints and start-up included, and G chosen by bisection so that no arm's predicted quota exceeds the
budget. Missing measurements raise; they are never taken as zero.

Writes ``X0?_*.yaml`` (campaign config + max_steps, eval_every_steps, micro_batch, grad_checkpoint, encoder sha256)
and ``campaign1_plan.json`` (all inputs, the formula values and the predicted quota per run). Refuses unless the X00
verdict is PASS and the owner's approval of the X00 report is named. Nothing is trained here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.platform_utils import project_root
from dmgcd.v2.x00_schema import CONTAINER_STARTUP_S, equal_compute_plan

CAMPAIGN = {"bright_unet": "X01_b_reduced.yaml", "dual_r34_unet": "X02_m1.yaml", "damageformer": "X03_m2.yaml"}


def plan(x00: dict[str, Any], weights: dict[str, Any], quota_per_run_h: float, billing: float,
         startup_s: float = CONTAINER_STARTUP_S) -> dict[str, Any]:
    """Frozen values for X01-X03 from the X00 summary (contract and formula: dmgcd.v2.x00_schema)."""
    res = equal_compute_plan(x00, quota_per_run_h, billing, startup_s=startup_s)
    for m, v in res["models"].items():
        v["encoder_weights_sha256"] = (weights.get(m) or {}).get("sha256")
    return res


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--x00-report", type=Path, required=True)
    ap.add_argument("--x00-summary", type=Path, required=True)
    ap.add_argument("--weights-json", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, required=True,
                    help="committed frozen folds (configs/v2/frozen): dataset_lock.json and access_policy_frozen.json are sha-pinned")
    ap.add_argument("--quota-per-run-h", type=float, default=3.5)
    ap.add_argument("--billing-mult", type=float, required=True,
                    help="Kaggle: measured quota-h per wall-h of GPU T4 x2 (X00Quota); Modal (A5): 1")
    ap.add_argument("--startup-s", type=float, default=CONTAINER_STARTUP_S,
                    help="container start outside the script; Modal (A5): measured by X00 (client wall minus in-container elapsed)")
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
    res = plan(x00, weights, a.quota_per_run_h, a.billing_mult, a.startup_s)
    pins = {}
    for key, name in (("dataset_lock_sha256", "dataset_lock.json"), ("access_policy_sha256", "access_policy_frozen.json")):
        f = a.frozen_dir / name
        if not f.is_file():
            raise DataIntegrityError(f"{f} not found: run kaggle_v2.ps1 -Action FreezeCommit after K02 first", context={"path": str(f)})
        pins[key] = sha256_file(f)
    res["pinned_inputs"] = pins
    a.out.mkdir(parents=True, exist_ok=True)
    for m, fname in CAMPAIGN.items():
        cfg = yaml.safe_load((project_root() / "configs" / "v2" / "campaign1" / fname).read_text(encoding="utf-8"))
        v = res["models"][m]
        cfg.update(max_steps=v["max_steps"], eval_every_steps=v["eval_every_steps"], micro_batch=v["micro_batch"],
                   grad_checkpoint=bool(v["grad_checkpoint"]), **pins)
        if m != "bright_unet":
            if not v["encoder_weights_sha256"]:
                raise DataIntegrityError(f"no encoder weights sha256 for {m} in {a.weights_json}", context={})
            cfg["encoder_weights_sha256"] = v["encoder_weights_sha256"]
        head = (f"# FROZEN by plan_steps_v2.py from X00 (report sha256 {sha256_file(a.x00_report)[:16]}..., approved by "
                f"{a.x00_approved_by}); equal-compute regime A3: G = {res['train_h_equal_G']} h training on the X00 hardware.\n")
        atomic_write_text(a.out / fname, head + yaml.safe_dump(cfg, sort_keys=False))
    res.update(x00_report_sha256=sha256_file(a.x00_report), x00_summary_sha256=sha256_file(a.x00_summary), x00_approved_by=a.x00_approved_by)
    atomic_write_json(a.out / "campaign1_plan.json", res)
    return CliResult(status="FROZEN", details=res, summary=[f"{m}: max_steps {v['max_steps']}, predicted {v['predicted_quota_h']} quota-h"
                                                             for m, v in res["models"].items()])


if __name__ == "__main__":
    raise SystemExit(main())
