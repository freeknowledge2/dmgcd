"""dmgcd.eval on tiny CPU runs: per-tile sums, CIs, TTA, temperature, freshness, all-seeds summary, guards."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dmgcd.aggregate import scores_from_confusions
from dmgcd.checkpoint import load_checkpoint, save_checkpoint
from dmgcd.data.tables import read_parquet
from dmgcd.eval import cluster_bootstrap_ci, main, per_tile_stats, score_f1dmg_from_confusions
from dmgcd.evaluate_run import COUNT_COLUMNS
from dmgcd.evaluate_run import main as evaluate_run_main
from dmgcd.inference import TTA_TRANSFORMS, apply_tta, pixel_confidence, predict_from_probs
from dmgcd.metrics import metrics_from_confusion

FILES = ("metrics_global.json", "metrics_per_event.csv", "metrics_per_type.csv", "component_confusion.csv", "per_tile.parquet", "confusion.png")


def _eval(out: Path, *extra: str) -> int:
    return main(["--splits", "test_iid,ood_test", "--device", "cpu", "--num-workers", "0", "--out", str(out), *extra])


def _global(out: Path, label: str, split: str) -> dict:
    return json.loads((out / label / split / "metrics_global.json").read_text(encoding="utf-8"))


def test_outputs_match_evaluate_run(stage5_runs: Path, tmp_path: Path) -> None:
    run = tmp_path / "M_s0"
    shutil.copytree(stage5_runs / "M_s0", run)
    out = tmp_path / "eval"
    assert _eval(out, "--run-dir", str(run)) == 0
    assert evaluate_run_main(["--run-dir", str(run), "--splits", "test_iid,ood_test", "--device", "cpu", "--num-workers", "0"]) == 0
    ref = json.loads((run / "eval_summary.json").read_text(encoding="utf-8"))
    for split in ("test_iid", "ood_test"):
        d = out / "M_s0" / split
        assert all((d / f).is_file() for f in FILES)
        g = _global(out, "M_s0", split)
        assert g["global"]["strict"]["confusion"] == ref[split]["global"]["confusion"]  # same model, same prediction rule
        tiles = read_parquet(d / "per_tile.parquet")
        assert len(tiles) == ref[split]["n_tiles"] and tiles["tile_id"].is_unique
        assert tiles[COUNT_COLUMNS].to_numpy().sum() == tiles["n_valid"].sum()
        ci = g["global"]["ci"]
        assert ci["n_boot"] == 1000 and ci["score_ci_low"] <= g["global"]["strict"]["score"] <= ci["score_ci_high"]
        ev = pd.read_csv(d / "metrics_per_event.csv")
        assert set(ev["event"]) == set(ref[split]["per_event"]) and {"score_ci_low", "F1_r3_building", "component_F1_building"} <= set(ev.columns)
        assert set(pd.read_csv(d / "metrics_per_type.csv")["event_type"]) == set(tiles["event_type"])
        assert set(g["per_class"]) == {"intact", "damaged", "destroyed"}
        assert set(pd.read_csv(d / "component_confusion.csv")["location"]) == {"all", "border", "interior"}


def test_freshness_tta_temperature_and_last(stage5_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "eval"
    run = str(stage5_runs / "M_s0")
    assert _eval(out, "--run-dir", run) == 0
    rep = json.loads((out / "report_eval.json").read_text(encoding="utf-8"))
    assert not rep["details"]["runs"]["M_s0"]["results"]["ood_test"]["reused"]
    assert _eval(out, "--run-dir", run) == 0
    rep = json.loads((out / "report_eval.json").read_text(encoding="utf-8"))
    assert rep["details"]["runs"]["M_s0"]["results"]["ood_test"]["reused"]
    base = _global(out, "M_s0", "ood_test")
    temp = tmp_path / "temperature.json"
    temp.write_text(json.dumps({"T_dmg": 2.0, "T_loc": 3.0}), encoding="utf-8")
    assert _eval(out, "--run-dir", run, "--temperature", str(temp)) == 0
    cal = _global(out, "M_s0", "ood_test")
    assert cal["global"]["strict"]["confusion"] == base["global"]["strict"]["confusion"]  # tau 0.5: class map unchanged
    assert cal["global"]["mean_conf_bldg"] != base["global"]["mean_conf_bldg"]
    assert _eval(out, "--run-dir", run, "--tta") == 0
    assert _global(out, "M_s0", "ood_test")["key"]["tta"] is True
    assert _eval(out, "--run-dir", run, "--checkpoint", "last") == 0
    assert (out / "M_s0_last" / "ood_test" / "metrics_global.json").is_file()


def test_all_seeds_summary(stage5_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "eval"
    assert _eval(out, "--all-seeds", str(stage5_runs), "--model", "M") == 0
    tab = pd.read_csv(out / "M" / "summary_seeds.csv")
    row = tab[(tab["split"] == "ood_test") & (tab["metric"] == "score")].iloc[0]
    s0 = _global(out, "M_s0", "ood_test")["global"]["strict"]["score"]
    s1 = _global(out, "M_s1", "ood_test")["global"]["strict"]["score"]
    assert row["n"] == 2 and row["mean"] == pytest.approx((s0 + s1) / 2) and row["sd"] == pytest.approx(np.std([s0, s1], ddof=1))


def test_guards(stage5_runs: Path, tmp_path: Path) -> None:
    run = tmp_path / "M_s0"
    shutil.copytree(stage5_runs / "M_s0", run)
    out = tmp_path / "eval"
    assert main(["--run-dir", str(run), "--splits", "ood_ext", "--device", "cpu", "--out", str(out)]) == 4
    assert main(["--run-dir", str(run), "--splits", "train", "--device", "cpu", "--out", str(out)]) == 1
    assert main(["--all-seeds", str(stage5_runs), "--device", "cpu", "--out", str(out)]) == 6
    assert main(["--all-seeds", str(stage5_runs), "--model", "nope", "--device", "cpu", "--out", str(out)]) == 6
    ck = load_checkpoint(run / "best.pt")
    ck["best_split"] = "ood_test"
    save_checkpoint(run / "best.pt", ck)
    assert _eval(out, "--run-dir", str(run)) == 6


def test_vectorised_scores_and_bootstrap() -> None:
    rng = np.random.default_rng(0)
    conf = rng.integers(0, 50, size=(40, 16))
    conf[3, [2, 6, 10, 14, 8, 9, 11]] = 0  # class 2 absent on one row
    score, f1 = score_f1dmg_from_confusions(conf)
    for i in range(len(conf)):
        m = metrics_from_confusion(torch.as_tensor(conf[i].reshape(4, 4)))
        assert score[i] == pytest.approx(m["score"], abs=1e-9) and f1[i] == pytest.approx(m["F1_dmg"], abs=1e-9)
    assert np.allclose(score, scores_from_confusions(conf))
    df = pd.DataFrame(conf, columns=COUNT_COLUMNS)
    df["raw_id"] = [f"r{i // 4}" for i in range(len(df))]
    a = cluster_bootstrap_ci(df)
    assert a == cluster_bootstrap_ci(df) and a["n_clusters"] == 10 and a["score_ci_low"] < a["score_ci_high"]
    assert math.isnan(cluster_bootstrap_ci(df.assign(raw_id="x"))["score_ci_low"])


def test_per_tile_stats_and_tta_helpers() -> None:
    gt = torch.zeros(1, 32, 32, dtype=torch.int64)
    gt[0, 4:12, 4:12] = 2
    gt[0, 0, :] = 255
    q = torch.zeros(1, 32, 32)
    q[0, 4:12, 4:14] = 0.9
    s = torch.zeros(1, 3, 32, 32)
    s[:, 2] = 1.0  # destroyed everywhere
    pred = predict_from_probs(q, s)
    row = per_tile_stats(pred, gt, q, s)[0]
    assert row["n_gt_bldg"] == 64 and row["dd_conf"] == 64 and row["dmg_fp"] == 16 and row["loc_fn"] == 0
    assert row["err_border"] <= row["err_total"] == 80
    _, ent = pixel_confidence(q, s)
    assert row["mean_conf"] == pytest.approx(0.9) and float(ent.min()) >= 0
    x = torch.arange(24.0).view(1, 2, 3, 4)
    for t in TTA_TRANSFORMS:
        assert torch.equal(apply_tta(apply_tta(x, t), t), x)
