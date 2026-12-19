"""dmgcd.gates: decisions of G1 / G2 / G3 (thresholds of RESEARCH_PROTOCOL.md), loaders of both
per-tile layouts and the CLI end to end on synthetic per-tile confusion files (no torch)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmgcd.errors import DataIntegrityError, ResumeError
from dmgcd.gates import G1, G2, G3, decide_g1, decide_g2, decide_g3, g0_baseline, load_tiles, main
from dmgcd.research_metrics import COUNT_COLUMNS

PROTOCOL = Path(__file__).resolve().parents[1] / "RESEARCH_PROTOCOL.md"
OOD = ("bata", "marshall", "noto")
IID = ("turkey", "libya")


def _d(diff: float, lo: float, hi: float, per_event: dict[str, float] | None = None) -> dict[str, object]:
    return {"diff": diff, "ci_low": lo, "ci_high": hi, "frac_positive": 0.5, "events": ["e1"], "per_event_diff": per_event or {}}


# ------------------------------------------------------------------------------------------ decisions
def test_thresholds_match_protocol_text() -> None:
    assert (G1.metric, G1.min_delta, G1.decision_split, G1.splits) == ("F1_any_damage", 0.02, "ood_test", ("test_iid", "ood_test"))
    assert (G2.pass_iou_damaged, G2.pass_miou, G2.repair_iou_damaged, G2.split) == (0.30, 0.60, 0.25, "test_iid")
    assert (G3.metric, G3.min_delta, G3.min_events_improved, G3.split) == ("F1_any_damage", 0.05, 2, "ood_test")
    text = PROTOCOL.read_text(encoding="utf-8")
    for token in ("Δ ≥ 0,02", "IoU_damaged ≥ 0,30", "mIoU ≥ 0,60", "IoU_damaged < 0,25", "≥ 0,05", "STOP_I2", "last.pt"):
        assert token in text, token


@pytest.mark.parametrize(("iid", "ood", "expected"), [
    (_d(0.03, 0.01, 0.05), _d(0.00, -0.02, 0.02), "PASS"),           # one split passes is enough
    (_d(0.00, -0.02, 0.02), _d(0.05, 0.02, 0.08), "PASS"),
    (_d(0.01, -0.01, 0.03), _d(0.01, -0.01, 0.03), "STOP_I2"),       # small and CI covers 0 everywhere
    (_d(-0.05, -0.08, -0.02), _d(-0.04, -0.07, -0.01), "STOP_I2"),   # SAR significantly harmful
    (_d(0.01, 0.005, 0.02), _d(0.01, -0.01, 0.03), "INCONCLUSIVE"),  # CI > 0 but Δ < 0.02
    (_d(0.00, -0.02, 0.02), _d(0.03, -0.01, 0.07), "INCONCLUSIVE"),  # Δ_ood ≥ 0.02 but CI covers 0
])
def test_decide_g1(iid: dict, ood: dict, expected: str) -> None:
    dec = decide_g1({"test_iid": iid, "ood_test": ood})
    assert dec["decision"] == expected and dec["gate"] == "G1" and dec["thresholds"]["min_delta"] == 0.02
    with pytest.raises(DataIntegrityError):
        decide_g1({"test_iid": iid})


BAD_DELTAS = [
    _d(math.nan, math.nan, math.nan), _d(0.03, math.nan, 0.05), _d(0.03, 0.01, math.inf), _d(-math.inf, -0.02, 0.02),
    _d(1.2, 0.01, 0.05), _d(0.03, -1.5, 0.05), _d(0.03, 0.05, 0.01), {**_d(0.03, 0.01, 0.05), "diff": None},
    {**_d(0.03, 0.01, 0.05), "diff": True}, {"diff": 0.03, "ci_high": 0.05},
]


@pytest.mark.parametrize("bad", BAD_DELTAS)
@pytest.mark.parametrize("split", ["test_iid", "ood_test"])
def test_decide_g1_rejects_undefined_or_impossible_input(bad: dict, split: str) -> None:
    """Until 2026-12-19 an undefined OOD result was recorded as STOP_I2. Missing data is not a negative result."""
    other = {"test_iid": "ood_test", "ood_test": "test_iid"}[split]
    for good in (_d(0.03, 0.01, 0.05), _d(0.00, -0.02, 0.02)):
        with pytest.raises(DataIntegrityError):
            decide_g1({split: bad, other: good})


def test_decide_g1_accepts_negative_differences_and_the_published_values() -> None:
    assert decide_g1({"test_iid": _d(-1.0, -1.0, -1.0), "ood_test": _d(-0.5, -0.9, 0.0)})["decision"] == "STOP_I2"
    assert decide_g1({"test_iid": _d(0.141154, 0.095, 0.177), "ood_test": _d(0.008457, -0.068, 0.070)})["decision"] == "PASS"
    assert decide_g1({"test_iid": _d(0.02, 1e-9, 0.04), "ood_test": _d(0.0, -0.1, 0.1)})["decision"] == "PASS"
    assert decide_g1({"test_iid": _d(0.02, 0.0, 0.04), "ood_test": _d(0.0, -0.1, 0.1)})["decision"] == "STOP_I2"


@pytest.mark.parametrize(("iou_d", "miou", "round_", "expected"), [
    (0.31, 0.61, 0, "PASS"), (0.30, 0.60, 1, "PASS"),
    (0.31, 0.59, 0, "BORDERLINE"), (0.27, 0.70, 0, "BORDERLINE"), (0.27, 0.70, 1, "PASS_WITH_CAVEAT"),
    (0.24, 0.70, 0, "REPAIR"), (0.24, 0.70, 1, "STOP_I3"),
])
def test_decide_g2(iou_d: float, miou: float, round_: int, expected: str) -> None:
    dec = decide_g2({"IoU_damaged": iou_d, "mIoU_official": miou}, round_)
    assert dec["decision"] == expected and dec["round"] == round_


@pytest.mark.parametrize(("iou_d", "miou"), [(math.nan, 0.62), (0.35, math.nan), (math.inf, 0.62), (0.35, -math.inf), (-0.01, 0.62),
                                             (0.35, 1.01), (None, 0.62), ("0.35", 0.62), (True, 0.62)])
@pytest.mark.parametrize("round_", [0, 1])
def test_decide_g2_rejects_undefined_or_impossible_metrics(iou_d: object, miou: object, round_: int) -> None:
    """NaN failed both comparisons and fell through to PASS_WITH_CAVEAT, which allows G3."""
    with pytest.raises(DataIntegrityError):
        decide_g2({"IoU_damaged": iou_d, "mIoU_official": miou}, round_)


def test_decide_g2_missing_metric_bad_round_and_boundaries() -> None:
    with pytest.raises(DataIntegrityError):
        decide_g2({"IoU_damaged": 0.35}, 0)
    for round_ in (-1, 0.5, True, None):
        with pytest.raises(DataIntegrityError):
            decide_g2({"IoU_damaged": 0.35, "mIoU_official": 0.62}, round_)
    assert decide_g2({"IoU_damaged": 0.25, "mIoU_official": 0.62}, 1)["decision"] == "PASS_WITH_CAVEAT"
    assert decide_g2({"IoU_damaged": 0.0, "mIoU_official": 1.0}, 1)["decision"] == "STOP_I3"
    for iou_d, miou, round_, expected in ((0.204355, 0.615225, 0, "REPAIR"), (0.208925, 0.620428, 1, "STOP_I3")):  # published runs
        assert decide_g2({"IoU_damaged": iou_d, "mIoU_official": miou}, round_)["decision"] == expected


def test_decide_g3() -> None:
    ev = {"bata": 0.06, "marshall": 0.07, "noto": -0.01}
    assert decide_g3(_d(0.05, 0.01, 0.09, ev))["decision"] == "PASS"
    assert decide_g3(_d(0.049, 0.01, 0.09, ev))["decision"] == "STOP_I4"                    # Δ too small
    assert decide_g3(_d(0.08, -0.01, 0.15, ev))["decision"] == "STOP_I4"                    # CI covers 0
    assert decide_g3(_d(0.08, 0.02, 0.15, {"bata": 0.3, "marshall": -0.01, "noto": 0.0}))["decision"] == "STOP_I4"  # 1 of 3 events
    for bad in BAD_DELTAS:
        with pytest.raises(DataIntegrityError):
            decide_g3({**bad, "per_event_diff": ev})
    for per_event in ({**ev, "noto": math.nan}, {**ev, "noto": -2.0}):
        with pytest.raises(DataIntegrityError):
            decide_g3(_d(0.08, 0.02, 0.15, per_event))
    with pytest.raises(DataIntegrityError):
        decide_g3({"diff": 0.08, "ci_low": 0.02, "ci_high": 0.15})


# ------------------------------------------------------------------------------------------ synthetic runs
def _conf(rng: np.random.Generator, hit: float) -> np.ndarray:
    c = np.zeros((4, 4), dtype=np.int64)
    c[0, 0] = 200_000
    c[1, 1], c[1, 2] = 30_000, 1_000
    dmg = 20_000
    h = int(dmg * float(np.clip(hit + rng.normal(0, 0.03), 0, 1)))
    c[3, 3], c[3, 1] = h, dmg - h
    c[2, 2], c[2, 1] = h // 4, (dmg - h) // 4
    return c


def _run(root: Path, name: str, hit: float, seed: int, layout: str = "counts") -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for split, events in (("test_iid", IID), ("ood_test", OOD), ("val_iid", IID)):
        for e in events:
            for i in range(10):
                c = _conf(rng, hit)
                rows.append({"tile_id": f"{e}_{i}_t", "raw_id": f"{e}_{i:08d}", "event": e, "split": split,
                             **dict(zip(COUNT_COLUMNS, c.reshape(16).tolist()))})
    df = pd.DataFrame(rows)
    run = root / name
    run.mkdir(parents=True)
    if layout == "counts":
        df.to_parquet(run / "per_tile_counts_last.parquet", index=False)
        df.to_parquet(run / "per_tile_counts.parquet", index=False)
    else:  # dmgcd.eval layout: <run>_last/<split>/per_tile.parquet
        for split, sub in df.groupby("split"):
            d = root / f"{name}_last" / split
            d.mkdir(parents=True)
            sub.drop(columns="split").to_parquet(d / "per_tile.parquet", index=False)
    return run


def test_load_tiles_both_layouts_and_errors(tmp_path: Path) -> None:
    a = _run(tmp_path, "A_r34_s0", 0.6, 0)
    b = _run(tmp_path, "E_s0", 0.6, 0, layout="eval")
    ta, tb = load_tiles(a, "last", "ood_test"), load_tiles(b, "last", "ood_test")
    assert len(ta) == len(tb) == 30 and set(ta["event"]) == set(OOD)
    assert np.array_equal(ta[COUNT_COLUMNS].to_numpy(), tb[COUNT_COLUMNS].to_numpy())
    with pytest.raises(ResumeError):
        load_tiles(b, "best", "ood_test")
    with pytest.raises(DataIntegrityError):
        load_tiles(a, "last", "train")
    with pytest.raises(ValueError):
        load_tiles(a, "final", "ood_test")


def test_g0_baseline_tables(tmp_path: Path) -> None:
    runs = {"A_r34": [_run(tmp_path, "A_r34_s0", 0.6, 0), _run(tmp_path, "A_r34_s1", 0.6, 1)],
            "B": [_run(tmp_path, "B_s0", 0.3, 2)]}
    res = g0_baseline(runs, ["test_iid", "ood_test"], ["last", "best"], n_boot=100)
    assert not res["missing"]
    pe = res["per_event"]
    assert set(pe[pe.split == "ood_test"]["event"]) == set(OOD)
    mac = res["macro"]
    row = mac[(mac.model == "A_r34") & (mac.split == "ood_test") & (mac.checkpoint == "last") & (mac.metric == "F1_any_damage")]
    assert len(row) == 1 and row.n_runs.item() == 2
    assert res["comparisons"] and all(c["diff"] > 0 for c in res["comparisons"] if c["metric"] == "F1_any_damage")


def _cli(*argv: str) -> int:
    return main(list(argv))


def test_cli_g0_g1_pass_and_stop(tmp_path: Path) -> None:
    sar = [_run(tmp_path, f"A_r34_s{s}", 0.7, s) for s in (0, 1)]
    opt = [_run(tmp_path, f"A_optical_only_s{s}", 0.4, 10 + s) for s in (0, 1)]
    same = [_run(tmp_path, f"A_same_s{s}", 0.7, s + 100) for s in (0, 1)]
    out = tmp_path / "g0"
    assert _cli("g0", "--runs-root", str(tmp_path), "--models", "A_r34,A_optical_only", "--n-boot", "100", "--out", str(out)) == 0
    for f in ("g0_per_event.csv", "g0_macro.csv", "g0_pooled.csv", "g0_baseline.json", "g0_report.md"):
        assert (out / f).is_file(), f
    j = lambda xs: ",".join(map(str, xs))  # noqa: E731
    assert _cli("g1", "--sar", j(sar), "--optical", j(opt), "--n-boot", "200", "--out", str(tmp_path / "g1")) == 0
    dec = json.loads((tmp_path / "g1" / "decision.json").read_text(encoding="utf-8"))
    assert dec["decision"] == "PASS" and dec["checkpoint"] == "last" and (tmp_path / "g1" / "g1_report.md").is_file()
    assert _cli("g1", "--sar", j(sar), "--optical", j(same), "--n-boot", "200", "--out", str(tmp_path / "g1b")) == 0
    dec = json.loads((tmp_path / "g1b" / "decision.json").read_text(encoding="utf-8"))
    assert dec["decision"] in ("STOP_I2", "INCONCLUSIVE")
    assert abs(dec["bootstrap"]["ood_test"]["F1_any_damage"]["diff"]) < 0.02


def test_cli_g2_g3_and_missing_files(tmp_path: Path) -> None:
    run = _run(tmp_path, "A_official_s0", 0.6, 0)
    assert _cli("g2", "--run", str(run), "--out", str(tmp_path / "g2")) == 0
    dec = json.loads((tmp_path / "g2" / "decision.json").read_text(encoding="utf-8"))
    assert dec["decision"] in {"PASS", "REPAIR", "BORDERLINE"} and "IoU_damaged" in dec["metrics"]
    cand = [_run(tmp_path, f"C_s{s}", 0.9, 20 + s) for s in (0, 1)]
    base = [_run(tmp_path, f"A_s{s}", 0.5, 30 + s) for s in (0, 1)]
    j = lambda xs: ",".join(map(str, xs))  # noqa: E731
    assert _cli("g3", "--candidate", j(cand), "--baseline", j(base), "--n-boot", "200", "--out", str(tmp_path / "g3")) == 0
    assert json.loads((tmp_path / "g3" / "decision.json").read_text(encoding="utf-8"))["decision"] == "PASS"
    (tmp_path / "empty_s0").mkdir()
    assert _cli("g1", "--sar", str(tmp_path / "empty_s0"), "--optical", str(cand[0]), "--out", str(tmp_path / "g1x")) == 6
