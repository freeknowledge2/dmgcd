"""verify_tiles and check_splits --out on synthetic tiles, in the zip and the Kaggle-extracted layout."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bright_synth import EventSpec, kaggle_extract, make_synth_bright, run_pipeline
from dmgcd.data.check_splits import main as check_splits_main
from dmgcd.data.shards import ShardReader
from dmgcd.data.verify_tiles import main as verify_main
from dmgcd.data.verify_tiles import verify_tiles

EVENTS = {
    "alpha-quake": EventSpec("earthquake", 4, 3, origin=(500000.0, 5000000.0)),
    "gamma-fire": EventSpec("wildfire", 3, 3, origin=(600000.0, 5100000.0)),
    "delta-quake": EventSpec("earthquake", 2, 1, origin=(700000.0, 5200000.0)),
    "eps-fire": EventSpec("wildfire", 1, 2, origin=(710000.0, 5200000.0)),
}


@pytest.fixture
def tiled(tmp_path: Path):
    sb = make_synth_bright(tmp_path, EVENTS, config_overrides={"shard_target_gb": 0.00005})
    run_pipeline(sb)
    (sb.tiles_dir / "meta").mkdir(exist_ok=True)
    for f in sb.meta_dir.iterdir():  # Kaggle layout: meta/ inside the tiles directory
        (sb.tiles_dir / "meta" / f.name).write_bytes(f.read_bytes())
    return sb


def test_verify_passes_on_zip_layout(tiled, tmp_path: Path) -> None:
    res = verify_tiles(tiled.tiles_dir, decode_sample=0)
    assert res["status"] == "PASS", res["problems"]
    assert res["shards"]["layouts"] == {"zip": res["shards"]["n_shards"]} and res["shards"]["n_shards"] > 4
    assert res["decoded_tiles"] == res["n_tiles"]
    assert all(r["status"] == "PASS" for r in res["leak_checks"]) and len(res["leak_checks"]) == 9
    assert set(res["sha256"]) >= {"manifest_tiles.parquet", "stats.json", "meta/splits.parquet"}


def test_verify_passes_on_kaggle_extracted_layout(tiled, tmp_path: Path) -> None:
    n = kaggle_extract(tiled.tiles_dir)
    assert n > 4 and not list(tiled.tiles_dir.rglob("*.zip"))
    out = tmp_path / "report"
    assert verify_main(["--tiles", str(tiled.tiles_dir), "--out", str(out), "--decode-sample", "0"]) == 0
    res = json.loads((out / "verify_tiles.json").read_text())
    assert res["status"] == "PASS" and res["shards"]["layouts"] == {"dir": n}
    tiles = pd.read_parquet(tiled.tiles_dir / "manifest_tiles.parquet")
    r = tiles.iloc[0]
    assert ShardReader(tiled.tiles_dir).read(r.shard_mask, r.member_mask)[:4] == b"\x89PNG"


def test_verify_detects_tampering_and_missing_members(tiled, tmp_path: Path) -> None:
    kaggle_extract(tiled.tiles_dir)
    tiles = pd.read_parquet(tiled.tiles_dir / "manifest_tiles.parquet")
    victim, gone = tiles.iloc[3], tiles.iloc[7]
    src = tiles.iloc[4]
    reader = ShardReader(tiled.tiles_dir)
    other_post = reader.read(src.shard_post, src.member_post)
    (tiled.tiles_dir / Path(victim.shard_post).with_suffix("") / victim.member_post).write_bytes(other_post)
    (tiled.tiles_dir / Path(gone.shard_mask).with_suffix("") / gone.member_mask).unlink()
    res = verify_tiles(tiled.tiles_dir, decode_sample=0)
    text = " | ".join(res["problems"])
    assert res["status"] == "FAIL"
    assert f"{victim.tile_id}: decoded post array md5" in text
    assert "missing from their shard" in text and gone.member_mask in text
    out = tmp_path / "r"
    assert verify_main(["--tiles", str(tiled.tiles_dir), "--out", str(out), "--decode-sample", "0"]) == 3


def test_verify_report_checks(tiled) -> None:
    rep_path = tiled.tiles_dir / "tiling_report.json"
    rep = json.loads(rep_path.read_text())
    rep["status"], rep["pairs_excluded"], rep["size_gb"] = "PARTIAL", 2, 20.0
    rep_path.write_text(json.dumps(rep))
    problems = " | ".join(verify_tiles(tiled.tiles_dir, decode_sample=5)["problems"])
    assert "PARTIAL" in problems and "excluded" in problems and "budget" in problems
    missing_dir = tiled.tiles_dir / "nope"
    assert verify_tiles(missing_dir, decode_sample=1)["problems"][0].startswith("missing files")
    assert not missing_dir.exists()  # verification never writes into --tiles


def test_reference_record_is_consistent(repo_root: Path) -> None:
    """configs/datasets/bright-tiles-512-v1.yaml: the Stage 2 input reference is complete and self-consistent."""
    import yaml

    from dmgcd.data.verify_tiles import REFERENCE_FILES

    ref = yaml.safe_load((repo_root / "configs" / "datasets" / "bright-tiles-512-v1.yaml").read_text(encoding="utf-8"))
    assert set(ref["sha256"]) == set(REFERENCE_FILES)
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in ref["sha256"].values())
    t = ref["tiling"]
    assert t["status"] == "COMPLETED" and t["pairs_excluded"] == 0 and t["size_gib"] <= 15
    assert sum(t["tiles_per_split"].values()) == 11908
    assert ref["kaggle_mount"].startswith("/kaggle/input/datasets/") and ref["shard_layout"] == "dir"
    assert len(ref["stats"]["optical_mean"]) == 3 and len(ref["stats"]["sar_std"]) == 1


def test_check_splits_report_goes_to_out_not_into_tiles(tiled, tmp_path: Path) -> None:
    """On Kaggle the tiles live in read-only /kaggle/input: the report must go to --out."""
    out = tmp_path / "leak_report"
    for p in tiled.tiles_dir.iterdir():
        if p.is_file() and p.name.startswith("report"):
            p.unlink()
    code = check_splits_main(["--meta", str(tiled.tiles_dir / "meta"), "--tiles", str(tiled.tiles_dir), "--out", str(out)])
    assert code == 0
    assert json.loads((out / "report_check_splits.json").read_text())["status"] == "PASS"
    assert not (tiled.tiles_dir / "report_check_splits.json").exists()
