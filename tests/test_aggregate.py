"""aggregate: mean ± SD (ddof=1), OOD gap, per-event table, deterministic cluster bootstrap, decision rule."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmgcd.aggregate import aggregate, cluster_bootstrap_diff, decide, describe, fmt_mean_sd, main, scores_from_confusions
from dmgcd.data.tables import atomic_write_parquet
from dmgcd.errors import DataIntegrityError
from dmgcd.evaluate_run import COUNT_COLUMNS, summarise_tiles
from dmgcd.metrics import metrics_from_confusion

SPLITS = ("val_iid", "test_iid", "ood_test")


# ------------------------------------------------------------------------------------------ synthetic runs
def synth_tiles(quality: float, seed: int, n_raw: int = 40, tiles_per_raw: int = 2) -> pd.DataFrame:
    """Per-tile confusions of a model that predicts the GT class of a pixel with probability ``quality``."""
    gt_rng = np.random.default_rng(1234)  # the GT is the same for every model / seed
    rng = np.random.default_rng(seed)
    rows = []
    for split in SPLITS:
        for r in range(n_raw):
            for t in range(tiles_per_raw):
                gt = gt_rng.multinomial(400, [0.7, 0.15, 0.1, 0.05])
                conf = np.zeros((4, 4), dtype=np.int64)
                for g, n in enumerate(gt):
                    correct = rng.binomial(n, quality)
                    conf[g, g] += correct
                    wrong = rng.multinomial(n - correct, [1 / 3] * 3)
                    others = [k for k in range(4) if k != g]
                    for k, w in zip(others, wrong):
                        conf[g, k] += w
                event = f"ev{r % 4}" if split == "ood_test" else f"iid{r % 3}"
                rows.append({"tile_id": f"{split}_{r}_{t}", "raw_id": f"{split}_{r}", "event": event, "event_type": "quake",
                             "split": split, **dict(zip(COUNT_COLUMNS, conf.reshape(-1)))})
    return pd.DataFrame(rows)


def write_run(root: Path, name: str, tiles: pd.DataFrame, last: pd.DataFrame | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for tag, df in (("best", tiles), ("last", last)):
        if df is None:
            continue
        summary = {s: summarise_tiles(df[df["split"] == s]) for s in SPLITS}
        (d / ("eval_summary.json" if tag == "best" else "eval_summary_last.json")).write_text(json.dumps(summary), encoding="utf-8")
        atomic_write_parquet(df, d / ("per_tile_counts.parquet" if tag == "best" else "per_tile_counts_last.parquet"))
    return d


def _summary_with_scores(scores: dict[str, float]) -> dict:
    return {s: {"global": {"score": v, "F1_loc": v, "F1_dmg": v, "mIoU_dmg": v, "F1_intact": v, "F1_damaged": v, "F1_destroyed": v},
                "per_event": {"evA": {"score": v, "F1_loc": v, "F1_dmg": v}}, "n_tiles": 1, "n_raw": 1} for s, v in scores.items()}


# ------------------------------------------------------------------------------------------ statistics
def test_describe_ddof1_and_formatting() -> None:
    d = describe([0.5, 0.6, 0.7])
    assert d["n"] == 3 and d["mean"] == pytest.approx(0.6) and d["sd"] == pytest.approx(0.1)
    assert d["min"] == 0.5 and d["max"] == 0.7 and d["iqr"] == pytest.approx(d["q75"] - d["q25"])
    assert fmt_mean_sd(d) == "0.6000 ± 0.1000"
    one = describe([0.42])
    assert one["sd"] is None and fmt_mean_sd(one) == "0.4200 (n=1, bez SD)"
    assert describe([math.nan])["n"] == 0 and fmt_mean_sd(describe([])) == "-"


def test_vectorised_score_equals_metrics_module() -> None:
    rng = np.random.default_rng(0)
    mats = [rng.integers(0, 50, (4, 4)) for _ in range(200)]
    mats += [np.zeros((4, 4), int), np.diag([10, 0, 0, 0]), np.array([[5, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])]
    m = np.zeros((4, 4), int)
    m[1, 0] = 7  # missed buildings only
    mats.append(m)
    got = scores_from_confusions(np.stack(mats))
    want = [metrics_from_confusion(x)["score"] for x in mats]
    assert np.allclose(got, want, atol=1e-12)


def test_bootstrap_deterministic_identical_and_better() -> None:
    a = synth_tiles(0.6, seed=0)
    a = a[a["split"] == "ood_test"]
    r1 = cluster_bootstrap_diff(a, a.copy(), n_boot=300, seed=0)
    assert r1["diff"] == 0.0 and r1["ci_low"] == 0.0 and r1["ci_high"] == 0.0 and r1["frac_positive"] == 0.0 and r1["p_boot"] == 1.0
    b = synth_tiles(0.9, seed=1)
    b = b[b["split"] == "ood_test"]
    x = cluster_bootstrap_diff(a, b, n_boot=300, seed=0)
    y = cluster_bootstrap_diff(a, b, n_boot=300, seed=0)
    z = cluster_bootstrap_diff(a, b, n_boot=300, seed=1)
    assert x == y and x["ci_low"] != z["ci_low"]
    assert x["ci_low"] > 0 and x["frac_positive"] == 1.0 and x["n_clusters"] == 40
    assert x["ci_low"] <= x["median"] <= x["ci_high"]
    assert x["p_boot"] == pytest.approx(0.0, abs=1e-9)
    worse = cluster_bootstrap_diff(b, a, n_boot=300, seed=0)  # roles swapped -> mirrored interval
    assert worse["ci_high"] < 0 and worse["diff"] == pytest.approx(-x["diff"])
    with pytest.raises(DataIntegrityError) as ei:
        cluster_bootstrap_diff(a, b[b["raw_id"] != "ood_test_0"], n_boot=10)
    assert ei.value.exit_code == 3


# ------------------------------------------------------------------------------------------ decision rule
def _boot(lows: list[float]) -> dict[int, dict]:
    return {s: {"ci_low": v} for s, v in enumerate(lows)}


def test_decision_rule_boundaries() -> None:
    a_ood = {0: 0.50, 1: 0.52, 2: 0.54}  # SD 0.02
    b_ood = {0: 0.60, 1: 0.62, 2: 0.64}  # SD 0.02, mean diff 0.10
    iid = {0: 0.70, 1: 0.70, 2: 0.70}
    ok = decide(a_ood, b_ood, iid, iid, _boot([0.01, 0.02, -0.01]))
    assert ok["decision"] == "B" and ok["b_accepted"] and ok["complete"] and all(ok["conditions"].values())
    assert ok["numbers"]["threshold"] == pytest.approx(0.02) and ok["numbers"]["mean_ood_diff"] == pytest.approx(0.10)
    assert decide(a_ood, b_ood, iid, iid, _boot([0.01, -0.01, -0.02]))["decision"] == "A"  # 1 of 3 pairs
    # gain must STRICTLY exceed max(SD_A, SD_B): B = A + 0.02 with SD 0.02 is rejected, + 0.021 accepted
    assert not decide(a_ood, {s: v + 0.02 for s, v in a_ood.items()}, iid, iid, _boot([1, 1, 1]))["conditions"]["ood_gain_exceeds_sd"]
    assert decide(a_ood, {s: v + 0.021 for s, v in a_ood.items()}, iid, iid, _boot([1, 1, 1]))["conditions"]["ood_gain_exceeds_sd"]
    # IID tolerance 0.01
    assert decide(a_ood, b_ood, iid, {s: v - 0.0099 for s, v in iid.items()}, _boot([1, 1, 1]))["decision"] == "B"
    worse_iid = decide(a_ood, b_ood, iid, {s: v - 0.0101 for s, v in iid.items()}, _boot([1, 1, 1]))
    assert worse_iid["decision"] == "A" and not worse_iid["conditions"]["iid_not_worse"]
    assert any("test_iid" in r for r in worse_iid["reasons"])
    one = decide({0: 0.5}, {0: 0.9}, {0: 0.7}, {0: 0.7}, _boot([0.3]))
    assert one["decision"] == "A" and not one["complete"] and "needs >= 2 seeds" in one["reasons"][0]


# ------------------------------------------------------------------------------------------ end to end
@pytest.fixture()
def runs(tmp_path: Path) -> Path:
    root = tmp_path / "runs"
    for s in range(3):
        write_run(root, f"A_r34_s{s}", synth_tiles(0.60 + 0.01 * s, seed=10 + s), last=synth_tiles(0.58 + 0.01 * s, seed=20 + s))
        write_run(root, f"B_s{s}", synth_tiles(0.85 + 0.01 * s, seed=30 + s))
    write_run(root, "A_noshift_s0", synth_tiles(0.59, seed=40))
    (root / "matrix_state.json").write_text("{}", encoding="utf-8")  # non-run entries are ignored
    return root


def test_aggregate_end_to_end_b_clearly_better(runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "results"
    res = aggregate(runs, out, n_boot=200)
    for f in ("results_table.md", "results_table.csv", "ood_per_event.csv", "decision.json", "iid_vs_ood.png", "aggregate.json"):
        assert (out / f).is_file(), f
    table = pd.read_csv(out / "results_table.csv")
    row = table[(table.model == "A_r34") & (table.checkpoint == "best") & (table.split == "ood_test") & (table.metric == "score")].iloc[0]
    per_seed = [json.loads((runs / f"A_r34_s{s}" / "eval_summary.json").read_text(encoding="utf-8"))["ood_test"]["global"]["score"] for s in range(3)]
    assert row["n"] == 3 and row["mean"] == pytest.approx(np.mean(per_seed)) and row["sd"] == pytest.approx(np.std(per_seed, ddof=1))
    assert set(table.checkpoint) == {"best", "last"} and not ((table.model == "B") & (table.checkpoint == "last")).any()
    abl = table[(table.model == "A_noshift") & (table.metric == "score")]
    assert (abl["n"] == 1).all() and abl["mean_sd"].str.contains("n=1, bez SD").all()
    gap = res["ood_gap"]["A_r34"]["best"]
    assert gap["n"] == 3 and gap["mean"] == pytest.approx(np.mean(list(gap["per_seed"].values())))
    events = pd.read_csv(out / "ood_per_event.csv")
    assert set(events.event) == {"ev0", "ev1", "ev2", "ev3"} and set(events.model) == {"A_r34", "B", "A_noshift"}
    dec = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    assert dec["decision"] == "B" and dec["complete"] and len(dec["numbers"]["pairs_positive"]) == 3
    pairs = res["a_vs_b"]["pairs"]
    assert all(p["bootstrap"]["ci_low"] > 0 and p["bootstrap"]["n_boot"] == 200 for p in pairs.values())
    assert res["ablation"]["note"].startswith("n=1")
    md = (out / "results_table.md").read_text(encoding="utf-8")
    assert "Decision: **B**" in md and "A_noshift (n=1)" in md and "orientacyjnie" in md
    assert aggregate(runs, tmp_path / "again", n_boot=200, plot=False)["a_vs_b"] == res["a_vs_b"]  # deterministic


def test_identical_variants_keep_a(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    for s in range(3):
        t = synth_tiles(0.7, seed=s)
        write_run(root, f"A_r34_s{s}", t)
        write_run(root, f"B_s{s}", t.copy())
    res = aggregate(root, tmp_path / "out", n_boot=100, plot=False)
    dec = res["decision"]
    assert dec["decision"] == "A_r34" and not dec["b_accepted"] and dec["numbers"]["mean_ood_diff"] == 0.0 and dec["numbers"]["pairs_positive"] == []
    assert all(p["bootstrap"]["ci_low"] == 0.0 == p["bootstrap"]["ci_high"] for p in res["a_vs_b"]["pairs"].values())


def test_known_means_and_sd_from_summaries_only(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    for s, (iid, ood) in enumerate(((0.7, 0.5), (0.8, 0.6), (0.9, 0.7))):
        (root / f"A_r34_s{s}").mkdir(parents=True)
        (root / f"A_r34_s{s}" / "eval_summary.json").write_text(json.dumps(_summary_with_scores({"val_iid": iid, "test_iid": iid, "ood_test": ood})), encoding="utf-8")
    res = aggregate(root, tmp_path / "out", plot=False)
    st = res["stats"]["A_r34"]["best"]
    assert st["test_iid"]["score"]["mean"] == pytest.approx(0.8) and st["test_iid"]["score"]["sd"] == pytest.approx(0.1)
    assert st["ood_test"]["F1_destroyed"]["mean"] == pytest.approx(0.6)
    assert res["ood_gap"]["A_r34"]["best"]["mean"] == pytest.approx(0.2) and res["ood_gap"]["A_r34"]["best"]["sd"] == pytest.approx(0.0, abs=1e-12)
    assert res["decision"] is None and not (tmp_path / "out" / "decision.json").exists()


def test_cli(runs: Path, tmp_path: Path) -> None:
    assert main(["--runs-root", str(runs), "--out", str(tmp_path / "r"), "--n-boot", "50", "--no-plot"]) == 0
    rep = json.loads((tmp_path / "r" / "report_aggregate.json").read_text(encoding="utf-8"))
    assert rep["details"]["decision"]["decision"] == "B"
    assert main(["--runs-root", str(tmp_path / "empty"), "--out", str(tmp_path / "r2")]) == 6


def test_research_metrics_recomputed_from_stored_confusion(tmp_path: Path) -> None:
    """Older eval_summary files hold the confusion only: F1_any_damage / mIoU_official come from it (research protocol)."""
    from dmgcd.aggregate import _metric
    from dmgcd.research_metrics import research_metrics

    c = [[1000, 10, 0, 5], [20, 500, 30, 10], [5, 40, 60, 20], [2, 10, 8, 80]]
    summary = {"ood_test": {"global": {"score": 0.5, "confusion": c}}}
    ref = research_metrics(np.asarray(c))
    for m in ("F1_any_damage", "F1_damaged_aux", "mIoU_official", "IoU_damaged"):
        assert _metric(summary, "ood_test", m) == pytest.approx(ref[m])
    assert _metric(summary, "ood_test", "score") == 0.5
    assert _metric({"ood_test": {"global": {"score": 0.5}}}, "ood_test", "F1_any_damage") is None
    no_dmg = [[100, 0, 0, 0], [0, 50, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert _metric({"ood_test": {"global": {"confusion": no_dmg}}}, "ood_test", "F1_damaged_aux") is None
