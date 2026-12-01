"""Stage 5-like result files for a tiny model ``M`` (runs from the ``stage5_runs`` fixture) — inputs of package tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from dmgcd.eval import main as eval_main
from dmgcd.stress import PERTURBATIONS


def make_package_inputs(root: Path, stage5_runs: Path, synth_tiles: Path) -> dict[str, Path]:
    """Copies the runs and writes decision, results table, evaluation (real dmgcd.eval), calibration, stress and gallery tags."""
    runs = root / "runs"
    for name in ("M_s0", "M_s1"):
        shutil.copytree(stage5_runs / name, runs / name)
    decision = root / "results" / "decision.json"
    decision.parent.mkdir(parents=True)
    decision.write_text(json.dumps({"decision": "M", "b_accepted": False, "complete": True,
                                    "reasons": ["(1) synthetic -> NO", "(2) synthetic -> NO", "(3) synthetic -> NO"]}), encoding="utf-8")
    results = root / "results" / "results_table.csv"
    pd.DataFrame([{"model": "M", "checkpoint": "best", "split": "ood_test", "metric": "score", "n": 2, "mean": 0.1, "sd": 0.01}]).to_csv(results, index=False)
    ev = root / "eval"
    assert eval_main(["--all-seeds", str(runs), "--model", "M", "--splits", "val_iid,test_iid,ood_test", "--device", "cpu",
                      "--num-workers", "0", "--out", str(ev)]) == 0
    cal = root / "calibration"
    for name in ("M_s0", "M_s1"):
        (cal / name).mkdir(parents=True)
        t = {"T_dmg": 1.3, "T_loc": 1.1, "run": name, "fit_split": "val_iid"}
        (cal / name / "temperature.json").write_text(json.dumps(t), encoding="utf-8")
        hm = {"ECE": 0.05, "MCE": 0.1, "Brier": 0.2, "NLL": 0.5, "n": 100}
        metrics = {s: {h: {"before": hm, "after": {**hm, "ECE": 0.03}} for h in ("dmg", "loc")} for s in ("val_iid", "test_iid", "ood_test")}
        (cal / name / "calibration.json").write_text(json.dumps({"temperature": t, "metrics": metrics}), encoding="utf-8")
    rows = []
    for seed in (0, 1):
        for split in ("test_iid", "ood_test"):
            for fam, levels in PERTURBATIONS.items():
                for lv in levels:
                    rows.append({"run": f"M_s{seed}", "model": "M", "seed": seed, "checkpoint": "best", "split": split, "family": fam,
                                 "level": lv, "n_tiles": 10, "score": 0.30 - 0.001 * (lv if fam == "shift_px" else 0) + 0.01 * seed,
                                 "F1_loc": 0.8, "F1_dmg": 0.1, "F1_r3_building": 0.9})
    stress = root / "stress" / "stress.csv"
    stress.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(stress, index=False)
    gal = root / "gallery"
    (gal / "M_s0" / "ood_test").mkdir(parents=True)
    pd.DataFrame([{"event": "delta-quake", "n_tiles": 3, "border_effect": 1, "small_components": 0, "overconfident": 2,
                   "damaged_destroyed_confusion": 0, "low_contrast_pre": 0}]).to_csv(gal / "M_s0" / "ood_test" / "tag_summary.csv", index=False)
    return {"runs": runs, "decision": decision, "results": results, "eval": ev, "calibration": cal, "stress": stress, "gallery": gal,
            "data_config": synth_tiles.parent / "data_bright_test.yaml"}


def package_args(inp: dict[str, Path], out: Path, *extra: str) -> list[str]:
    return ["--decision", str(inp["decision"]), "--runs-root", str(inp["runs"]), "--out", str(out), "--results-table", str(inp["results"]),
            "--eval-dir", str(inp["eval"]), "--calibration-dir", str(inp["calibration"]), "--stress", str(inp["stress"]),
            "--gallery-dir", str(inp["gallery"]), "--data-config", str(inp["data_config"]), "--tile", "32", "--code-commit", "abc1234", *extra]
