"""Gate G2 end to end on the synthetic tiles (CPU): official-style relabelled manifest -> train (20 it, cpu-debug)
-> evaluate_run last.pt on the official val/test splits -> python -m dmgcd.gates g2. Mirrors cells 2 and 5-7 of
tools/kaggle/make_nb_g2.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dmgcd.data.official_split import official_manifest
from dmgcd.evaluate_run import main as eval_main
from dmgcd.gates import main as gates_main
from dmgcd.train import main as train_main
from train_helpers import train_args, write_train_config


def _lists(manifest: pd.DataFrame) -> dict[str, list[str]]:
    """Official-like 70/10/20 lists per event over the raw ids with public tiles (restricted ood_ext stays out)."""
    out: dict[str, list[str]] = {"train": [], "val_iid": [], "test_iid": []}
    for _, raws in manifest[~manifest["split"].isin(["discard", "ood_ext"])].groupby("event")["raw_id"]:
        ids = sorted(set(raws.astype(str)))
        n = len(ids)
        n_test = max(1, round(0.2 * n)) if n >= 3 else 0
        n_val = max(1, round(0.1 * n)) if n >= 3 else 0
        out["test_iid"] += ids[:n_test]
        out["val_iid"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    return out


def test_g2_round0_on_relabelled_manifest(synth_tiles: Path, tmp_path: Path) -> None:
    src = pd.read_parquet(synth_tiles / "manifest_tiles.parquet")
    df, cov = official_manifest(src, _lists(src), min_coverage=0.9)
    assert set(df["split"]) <= {"train", "val_iid", "test_iid", "discard"} and "ood_test" not in set(df["split"])
    assert (df["split"] == "test_iid").any() and (df["split"] == "val_iid").any()
    manifest = tmp_path / "official" / "manifest_tiles_official.parquet"
    manifest.parent.mkdir()
    df.to_parquet(manifest, index=False)
    cfg = write_train_config(tmp_path / "cfg", synth_tiles, manifest=str(manifest), max_iters=20, eval_every=10)
    run = tmp_path / "runs" / "A_official_s0"
    assert train_main(train_args(cfg, run)) == 0
    derived = json.loads((run / "derived.json").read_text(encoding="utf-8"))
    assert derived["train_splits"] == ["train"]
    assert eval_main(["--run-dir", str(run), "--checkpoints", "last", "--splits", "val_iid,test_iid", "--device", "cpu", "--num-workers", "0"]) == 0
    tiles = pd.read_parquet(run / "per_tile_counts_last.parquet")
    test_ids = set(df.loc[df["split"] == "test_iid", "tile_id"])
    assert set(tiles.loc[tiles["split"] == "test_iid", "tile_id"]) == test_ids
    out = tmp_path / "g2"
    assert gates_main(["g2", "--run", str(run), "--round", "0", "--checkpoint", "last", "--out", str(out)]) == 0
    dec = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    assert dec["decision"] in {"PASS", "REPAIR", "BORDERLINE"} and {"IoU_damaged", "mIoU_official"} <= set(dec["metrics"])
