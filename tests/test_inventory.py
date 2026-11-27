"""Inventory on synthetic BRIGHT-like archives (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bright_synth import SIZE, gtiff_member_bytes, make_synth_bright
from dmgcd.data.bright_source import BrightDataConfig, load_bright_config
from dmgcd.data.geo import event_metric_epsg, utm_epsg_for_lonlat
from dmgcd.data.inventory import main as inventory_main
from dmgcd.data.inventory import parse_listing, run_inventory
from dmgcd.errors import ConfigMismatchError, DataIntegrityError


def test_full_inventory(tmp_path: Path) -> None:
    sb = make_synth_bright(
        tmp_path,
        mutate=lambda kind, rid, item: item.update(skip=(kind == "post" and rid == "alpha-quake_00000003")),
    )
    cfg = load_bright_config(sb.config_path)
    report = run_inventory(cfg, sb.meta_dir, workers=2)
    df = pd.read_parquet(sb.meta_dir / "manifest_raw.parquet")
    assert report["n_triplets"] == len(df) == len(sb.raw_ids) - 1
    excl = pd.read_csv(sb.meta_dir / "excluded.csv")
    assert excl["raw_id"].tolist() == ["alpha-quake_00000003"]
    assert excl["reason"].tolist() == ["incomplete_triplet"] and excl["present"].tolist() == ["pre,target"]
    px = df[[f"px_{v}" for v in range(4)]].sum(axis=1)
    assert (px == SIZE * SIZE).all()
    assert (df["n_components"] >= 1).all()
    beta = df[df["event"] == "beta-quake"]
    assert (beta["crs_epsg"] == 4326).all()
    assert beta["metric_epsg"].nunique() == 1 and int(beta["metric_epsg"].iloc[0]) == utm_epsg_for_lonlat(10.0, 45.0)
    assert 0.5 < float(beta["gsd_m"].median()) < 1.5
    alpha = df[df["event"] == "alpha-quake"]
    assert (alpha["metric_epsg"] == 32633).all() and np.allclose(alpha["gsd_m"], 1.0)
    assert set(df.loc[df["restricted"], "event"]) == {"zeta-war"}
    hist = pd.read_csv(sb.meta_dir / "class_hist_event.csv")
    assert set(hist["event"]) == set(df["event"])
    assert json.loads((sb.meta_dir / "inventory_report.json").read_text())["n_excluded"] == 1


def test_cli_writes_report(tmp_path: Path) -> None:
    sb = make_synth_bright(tmp_path)
    code = inventory_main(["--config", str(sb.config_path), "--out", str(sb.meta_dir), "--workers", "1"])
    assert code == 0
    rep = json.loads((sb.meta_dir / "report.json").read_text())
    assert rep["status"] == "OK" and rep["details"]["n_triplets"] == len(sb.raw_ids)


def test_regex_failure_lists_examples(tmp_path: Path) -> None:
    bad = gtiff_member_bytes(np.zeros((1, 8, 8), np.uint8))
    sb = make_synth_bright(tmp_path, extra_members={"target": [("target/Bad_Name.tif", bad)]})
    code = inventory_main(["--config", str(sb.config_path), "--out", str(sb.meta_dir), "--workers", "1"])
    assert code == 3
    rep = json.loads((sb.meta_dir / "report.json").read_text())
    assert "Bad_Name.tif" in rep["message"] and rep["error_type"] == "DataIntegrityError"


def test_unknown_event_is_fatal(tmp_path: Path) -> None:
    cfg = BrightDataConfig(hf_repo="x", event_types={"a-quake": "earthquake"}, ood_test_events=[])
    with pytest.raises(DataIntegrityError, match="not in event_types"):
        parse_listing("pre", ["pre-event/new-event_00000001_pre_disaster.tif"], cfg)
    with pytest.raises(DataIntegrityError, match="kind"):
        parse_listing("pre", ["pre-event/a-quake_00000001_post_disaster.tif"], cfg)
    with pytest.raises(DataIntegrityError, match="duplicate"):
        parse_listing("pre", ["x/a-quake_00000001_pre_disaster.tif", "y/a-quake_00000001_pre_disaster.tif"], cfg)


def test_mask_values_outside_classes(tmp_path: Path) -> None:
    def mutate(kind: str, rid: str, item: dict) -> None:
        if kind == "target" and rid == "gamma-fire_00000002":
            item["arr"] = item["arr"].copy()
            item["arr"][0, 0, 0] = 7

    sb = make_synth_bright(tmp_path, mutate=mutate)
    with pytest.raises(DataIntegrityError, match="gamma-fire_00000002_building_damage.tif: \\[7\\]"):
        run_inventory(load_bright_config(sb.config_path), sb.meta_dir, workers=1)


def test_config_validation(tmp_path: Path) -> None:
    sb = make_synth_bright(tmp_path)
    data = yaml.safe_load(sb.config_path.read_text())
    data["iid_ratios"] = {"train": 0.5, "val_iid": 0.2, "test_iid": 0.2}
    data["ood_test_events"] = ["nope"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigMismatchError) as ei:
        load_bright_config(p)
    assert "iid_ratios" in ei.value.message and "nope" in ei.value.message
    data = yaml.safe_load(sb.config_path.read_text())
    data["unknown_key"] = 1
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigMismatchError, match="unknown config key"):
        load_bright_config(p)


def test_repo_configs_load(repo_root: Path) -> None:
    full = load_bright_config(repo_root / "configs" / "data_bright.yaml")
    local = load_bright_config(repo_root / "configs" / "data_bright_local.yaml")
    assert len(full.event_types) == 14 and full.limit_events is None
    assert local.max_pairs_per_event == 20 and local.event_types == full.event_types
    assert local.hf_revision == full.hf_revision != "main"


def test_inventory_compares_with_expected_facts(tmp_path: Path, repo_root: Path) -> None:
    from dmgcd.data.bright_preflight import BrightExpectations
    from dmgcd.data.inventory import default_expectations

    sb = make_synth_bright(tmp_path)
    cfg = load_bright_config(sb.config_path)
    per_event = {"alpha-quake": 16, "beta-quake": 9, "gamma-fire": 9, "delta-quake": 4, "eps-fire": 4, "zeta-war": 4}
    good = BrightExpectations(repo_id=cfg.hf_repo, n_events=6, n_triplets=46, events=sorted(per_event), per_event_triplets=per_event)
    report = run_inventory(cfg, sb.meta_dir, workers=1, expectations=good)
    assert report["expectations"]["mismatches"] == [] and report["status"] == "OK"
    assert report["mask_shapes"] == {f"{SIZE}x{SIZE}": 46} and report["mask_dtypes"] == {"uint8": 46}
    bad = BrightExpectations(
        repo_id=cfg.hf_repo, n_events=6, n_triplets=47, events=sorted(per_event), per_event_triplets={**per_event, "alpha-quake": 17}
    )
    with pytest.raises(DataIntegrityError) as ei:
        run_inventory(cfg, sb.meta_dir, workers=1, expectations=bad)
    assert ei.value.status == "MISMATCH" and "n_triplets: found 46, expected 47" in ei.value.message
    assert json.loads((sb.meta_dir / "inventory_report.json").read_text())["status"] == "MISMATCH"
    assert default_expectations(cfg) is None  # synthetic repo != expectations repo
    real = default_expectations(load_bright_config(repo_root / "configs" / "data_bright.yaml"))
    assert real is not None and real.n_triplets == 4246 and real.n_events == 14


def test_event_metric_epsg_rules() -> None:
    assert event_metric_epsg([32633, 32633], [(15.0, 45.0)]) == 32633
    assert event_metric_epsg([4326], [(136.9, 37.4)]) == 32653
    assert event_metric_epsg([3857], [(-156.6, 20.9)]) == 32604
    assert event_metric_epsg([32636, 32637], [(35.0, 48.0), (37.0, 48.0)]) == 32637
    assert utm_epsg_for_lonlat(-70.0, -33.0) == 32719
