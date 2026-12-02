"""Supplementary tiles (tiling --raw-ids of the dmgcd buffer discards) merged with the main tiles root (G2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bright_synth import EventSpec, make_synth_bright, run_pipeline
from dmgcd.data.bright_source import load_bright_config
from dmgcd.data.codecs import decode_gray
from dmgcd.data.merge_tiles import main as merge_main
from dmgcd.data.merge_tiles import merge_tile_roots
from dmgcd.data.official_split import official_manifest
from dmgcd.data.shards import ShardReader
from dmgcd.data.tiling import TilingRun
from dmgcd.data.tiling import main as tiling_main
from dmgcd.errors import DataIntegrityError
from dmgcd.evaluate_run import main as eval_main
from dmgcd.train import main as train_main
from train_helpers import train_args, write_train_config

EVENTS = {
    "alpha-quake": EventSpec("earthquake", 4, 3, origin=(500000.0, 5000000.0)),
    "gamma-fire": EventSpec("wildfire", 3, 3, origin=(600000.0, 5100000.0)),
    "delta-quake": EventSpec("earthquake", 2, 1, origin=(700000.0, 5200000.0)),
}


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Main tiles (discard skipped) and a supplementary set of the discard images via ``--raw-ids``."""
    tmp = tmp_path_factory.mktemp("merge")
    sb = make_synth_bright(tmp, EVENTS)
    run_pipeline(sb, tiling=False)
    splits = pd.read_parquet(sb.meta_dir / "splits.parquet")
    # emulate the 60 m buffer: two val_iid images of alpha-quake become discard
    buffered = sorted(splits.loc[(splits["event"] == "alpha-quake") & (splits["split"] == "val_iid"), "raw_id"])[:2]
    assert len(buffered) == 2
    splits.loc[splits["raw_id"].isin(buffered), "split"] = "discard"
    splits.to_parquet(sb.meta_dir / "splits.parquet", index=False)
    cfg = load_bright_config(sb.config_path)
    main_root = tmp / "tiles"
    TilingRun(cfg, sb.meta_dir, main_root).run()
    (main_root / "meta").mkdir()
    for f in sb.meta_dir.iterdir():
        (main_root / "meta" / f.name).write_bytes(f.read_bytes())
    ids_file = tmp / "buffer_ids.txt"
    ids_file.write_text("\n".join(buffered) + "\n", encoding="utf-8")
    extra = tmp / "tiles_buffer"
    assert tiling_main(["--config", str(sb.config_path), "--meta", str(sb.meta_dir), "--out", str(extra), "--raw-ids", str(ids_file)]) == 0
    return {"tmp": tmp, "main": main_root, "extra": extra, "buffered": buffered, "sb": sb, "cfg": cfg, "splits": splits}


def test_raw_ids_tile_exactly_the_discard_images(roots: dict) -> None:
    main_m = pd.read_parquet(roots["main"] / "manifest_tiles.parquet")
    extra_m = pd.read_parquet(roots["extra"] / "manifest_tiles.parquet")
    assert not set(roots["buffered"]) & set(main_m["raw_id"])
    assert set(extra_m["raw_id"]) == set(roots["buffered"]) and set(extra_m["split"]) == {"discard"}
    assert {Path(s).parts[0] for s in extra_m["shard_pre"]} == {"discard"}
    assert list(extra_m.columns) == list(main_m.columns)
    rep = json.loads((roots["extra"] / "tiling_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "COMPLETED" and rep["pairs_total"] == 2 and rep["pairs_done"] == 2
    assert rep["pairs_excluded"] == 0 and rep["grid_mismatch_frac"] == 0.0 and rep["tiles_per_split"]["discard"] == len(extra_m)


def test_raw_ids_tiles_identical_to_a_regular_run(roots: dict, tmp_path: Path) -> None:
    """The same image tiled through --raw-ids and through the regular selection gives the same arrays."""
    one = pd.read_parquet(roots["main"] / "manifest_tiles.parquet").sort_values("raw_id")["raw_id"].iloc[0]
    out = tmp_path / "one"
    TilingRun(roots["cfg"], roots["sb"].meta_dir, out, raw_ids=[one]).run()
    a = pd.read_parquet(out / "manifest_tiles.parquet").sort_values("tile_id").reset_index(drop=True)
    b = pd.read_parquet(roots["main"] / "manifest_tiles.parquet")
    b = b[b["raw_id"] == one].sort_values("tile_id").reset_index(drop=True)
    for col in ("tile_id", "split", "md5_pre_array", "md5_post_array", "px_0", "px_1", "px_2", "px_3"):
        assert a[col].tolist() == b[col].tolist()


def test_raw_ids_unknown_and_duplicate(roots: dict, tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError):
        TilingRun(roots["cfg"], roots["sb"].meta_dir, tmp_path / "x", raw_ids=["nope_00000000"])
    f = tmp_path / "dup.txt"
    f.write_text("a_1\na_1\n", encoding="utf-8")
    sb = roots["sb"]
    assert tiling_main(["--config", str(sb.config_path), "--meta", str(sb.meta_dir), "--out", str(tmp_path / "y"), "--raw-ids", str(f)]) == 3


def test_merge_and_official_coverage(roots: dict, tmp_path: Path) -> None:
    out = tmp_path / "tiles_official"
    assert merge_main(["--main", str(roots["main"]), "--extra", str(roots["extra"]), "--out", str(out)]) == 0
    merged = pd.read_parquet(out / "manifest_tiles.parquet")
    main_m = pd.read_parquet(roots["main"] / "manifest_tiles.parquet")
    extra_m = pd.read_parquet(roots["extra"] / "manifest_tiles.parquet")
    assert len(merged) == len(main_m) + len(extra_m) and merged["tile_id"].is_unique
    assert merged.iloc[: len(main_m)]["tile_id"].tolist() == main_m["tile_id"].tolist()
    assert json.loads((out / "stats.json").read_text()) == json.loads((roots["main"] / "stats.json").read_text())
    assert (out / "meta" / "splits.parquet").read_bytes() == (roots["main"] / "meta" / "splits.parquet").read_bytes()
    reader = ShardReader(out)
    for r in merged.groupby("split").head(1).itertuples(index=False):
        assert decode_gray(reader.read(r.shard_mask, r.member_mask)).shape == (32, 32)
    reader.close_all()
    rep = json.loads((out / "merge_report.json").read_text(encoding="utf-8"))
    assert rep["n_tiles"] == len(merged) and len(rep["sources"]) == 2
    # official lists over every non-restricted image: the main set alone misses the buffer images, the merge does not
    ids = sorted(set(roots["splits"].loc[roots["splits"]["split"] != "ood_ext", "raw_id"]))
    lists = {"train": ids[::3] + ids[1::3], "val_iid": [], "test_iid": ids[2::3]}
    lists["val_iid"] = [lists["train"].pop()]
    for b in roots["buffered"]:
        if b not in lists["test_iid"]:
            lists["test_iid"].append(b)
            for k in ("train", "val_iid"):
                if b in lists[k]:
                    lists[k].remove(b)
    with pytest.raises(DataIntegrityError):
        official_manifest(main_m, lists, min_coverage=1.0)
    df, cov = official_manifest(merged, lists, min_coverage=1.0)
    assert all(v["coverage"] == 1.0 for v in cov["per_split"].values())
    assert set(df.loc[df["raw_id"].isin(roots["buffered"]), "split"]) == {"test_iid"}
    assert np.all(df.loc[df["raw_id"].isin(roots["buffered"]), "split_dmgcd"] == "discard")
    # train + evaluate through the merged (symlinked) root, as the G2 notebook does
    manifest = tmp_path / "official" / "manifest_tiles_official.parquet"
    manifest.parent.mkdir()
    df.to_parquet(manifest, index=False)
    cfg = write_train_config(tmp_path / "cfg", out, manifest=str(manifest), max_iters=10, eval_every=10)
    run = tmp_path / "runs" / "A_official_s0"
    assert train_main(train_args(cfg, run)) == 0
    assert eval_main(["--run-dir", str(run), "--checkpoints", "last", "--splits", "test_iid", "--device", "cpu", "--num-workers", "0"]) == 0
    tiles = pd.read_parquet(run / "per_tile_counts_last.parquet")
    assert set(df.loc[df["raw_id"].isin(roots["buffered"]), "tile_id"]) <= set(tiles["tile_id"])


def test_merge_rejects_collisions_and_dirty_out(roots: dict, tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError):
        merge_tile_roots(roots["main"], [roots["main"]], tmp_path / "self")
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "x").write_text("x")
    with pytest.raises(DataIntegrityError):
        merge_tile_roots(roots["main"], [roots["extra"]], dirty)
