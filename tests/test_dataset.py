"""BrightTileDataset: contract shapes/dtypes, split guards, integrity errors, geometry consistency."""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from bright_synth import kaggle_extract
from dmgcd.data.augmentations import CpuGeomCfg
from dmgcd.data.dataset import BrightTileDataset, decode_tile, geom_augment
from dmgcd.data.shards import ShardReader
from dmgcd.errors import DataIntegrityError, LicenseTrackError


def _ds(tiles: Path, splits: list[str], **kw: object) -> BrightTileDataset:
    kw.setdefault("cpu_geom_aug", False)
    kw.setdefault("return_meta", True)
    kw.setdefault("tile_size", 32)
    return BrightTileDataset(tiles, tiles / "manifest_tiles.parquet", splits, **kw)  # type: ignore[arg-type]


def test_item_contract_and_content(synth_tiles: Path) -> None:
    ds = _ds(synth_tiles, ["train", "val_iid"])
    item = ds[3]
    assert item["pre"].dtype == torch.uint8 and tuple(item["pre"].shape) == (3, 32, 32)
    assert item["post"].dtype == torch.uint8 and tuple(item["post"].shape) == (1, 32, 32)
    assert item["mask"].dtype == torch.int64 and tuple(item["mask"].shape) == (32, 32)
    meta = item["meta"]
    assert set(meta) == {"tile_id", "raw_id", "event", "event_type", "split", "index"} and meta["index"] == 3
    row = ds.frame.iloc[3]
    reader = ShardReader(synth_tiles)
    pre_ref = cv2.imdecode(np.frombuffer(reader.read(row.shard_pre, row.member_pre), np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(item["pre"].numpy(), pre_ref[:, :, ::-1].transpose(2, 0, 1))  # RGB order
    assert set(ds.frame["split"]) == {"train", "val_iid"}
    assert abs(sum(ds.class_pixel_fractions().values()) - 1.0) < 1e-9


def test_split_guards(synth_tiles: Path) -> None:
    with pytest.raises(ValueError, match="allow_ood"):
        _ds(synth_tiles, ["ood_test"])
    assert len(_ds(synth_tiles, ["ood_test"], allow_ood=True)) > 0
    restricted = synth_tiles / "restricted" / "manifest_tiles_restricted.parquet"
    with pytest.raises(LicenseTrackError) as ei:
        BrightTileDataset(synth_tiles, restricted, ["ood_ext"], cpu_geom_aug=False, return_meta=False, tile_size=32)
    assert ei.value.exit_code == 4
    ext = BrightTileDataset(synth_tiles, restricted, ["ood_ext"], cpu_geom_aug=False, return_meta=False, tile_size=32, allow_restricted=True)
    assert tuple(ext[0]["pre"].shape) == (3, 32, 32)
    with pytest.raises(ValueError, match="discard"):
        _ds(synth_tiles, ["train", "discard"])
    with pytest.raises(ValueError, match="subset"):
        _ds(synth_tiles, ["holdout"])


@pytest.mark.parametrize("bad", [4, 7, 128, 254])
def test_decode_tile_fast_mask_check(bad: int) -> None:
    pre = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    post = cv2.imencode(".png", np.zeros((8, 8), np.uint8))[1].tobytes()
    ok = np.array([[0, 1, 2, 3, 255, 0, 0, 0]] * 8, np.uint8)
    decode_tile(pre, post, cv2.imencode(".png", ok)[1].tobytes(), "t", 8)
    ok[3, 3] = bad
    with pytest.raises(DataIntegrityError, match=rf"mask values \[{bad}\]"):
        decode_tile(pre, post, cv2.imencode(".png", ok)[1].tobytes(), "t", 8)


def test_bad_mask_value_and_missing_member(synth_tiles: Path, tmp_path: Path) -> None:
    tiles = tmp_path / "tiles"
    shutil.copytree(synth_tiles, tiles)
    kaggle_extract(tiles)
    ds = _ds(tiles, ["train"])
    row = ds.frame.iloc[2]
    mask_file = tiles / Path(row.shard_mask).with_suffix("") / row.member_mask
    m = cv2.imdecode(np.frombuffer(mask_file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    m[0, 0] = 7
    mask_file.write_bytes(cv2.imencode(".png", m)[1].tobytes())
    with pytest.raises(DataIntegrityError, match=r"mask values \[7\]") as ei:
        ds[2]
    assert ei.value.context["tile_id"] == row.tile_id
    gone = ds.frame.iloc[5]
    (tiles / Path(gone.shard_post).with_suffix("") / gone.member_post).unlink()
    with pytest.raises(DataIntegrityError, match="not found") as ei2:
        ds[5]
    assert ei2.value.context["member"] == gone.member_post and ei2.value.context["shard"] == gone.shard_post
    assert tuple(ds[0]["pre"].shape) == (3, 32, 32)  # the Kaggle-extracted layout reads fine


def test_wrong_tile_size_is_reported(synth_tiles: Path) -> None:
    ds = _ds(synth_tiles, ["train"], tile_size=512)
    with pytest.raises(DataIntegrityError, match="expected \\(512,512,3\\)"):
        ds[0]
    with pytest.raises(DataIntegrityError, match="cannot decode"):
        decode_tile(b"nope", b"nope", b"nope", "t0", 32)


def test_picklable_without_handles(synth_tiles: Path) -> None:
    ds = _ds(synth_tiles, ["train"])
    first = ds[0]
    assert ds._reader is not None
    clone = pickle.loads(pickle.dumps(ds))
    assert clone._reader is None
    assert torch.equal(clone[0]["pre"], first["pre"])


def test_geometry_keeps_pre_post_mask_aligned() -> None:
    rng = np.random.default_rng(0)
    cfg = CpuGeomCfg()
    seen = set()
    for _ in range(50):
        y, x = rng.integers(0, 16, size=2)
        pre = np.zeros((3, 16, 16), np.uint8)
        post = np.zeros((1, 16, 16), np.uint8)
        mask = np.zeros((16, 16), np.uint8)
        pre[:, y, x], post[0, y, x], mask[y, x] = 200, 150, 3
        p2, q2, m2 = geom_augment(pre, post, mask, np.random.Generator(np.random.PCG64(int(rng.integers(1 << 30)))), cfg)
        loc = [np.unravel_index(int(a.argmax()), a.shape) for a in (p2[0], q2[0], m2)]
        assert loc[0] == loc[1] == loc[2]
        assert p2.flags["C_CONTIGUOUS"] and m2.flags["C_CONTIGUOUS"]
        seen.add(loc[0] != (y, x))
    assert seen == {True, False}  # both identity and real transforms occurred


def test_cpu_geometry_is_deterministic_per_epoch(synth_tiles: Path) -> None:
    ds = _ds(synth_tiles, ["train"], cpu_geom_aug=True, seed=5)
    a, b = ds[4], ds[4]
    assert torch.equal(a["pre"], b["pre"]) and torch.equal(a["mask"], b["mask"])
    outs = set()
    for epoch in range(12):
        ds.set_epoch(epoch)
        outs.add(ds[4]["pre"].numpy().tobytes())
    assert len(outs) > 1


def test_max_items_subset_is_seeded(synth_tiles: Path) -> None:
    a = _ds(synth_tiles, ["train"], max_items=7, seed=1)
    b = _ds(synth_tiles, ["train"], max_items=7, seed=1)
    c = _ds(synth_tiles, ["train"], max_items=7, seed=2)
    assert len(a) == 7 and list(a.frame["tile_id"]) == list(b.frame["tile_id"])
    assert list(a.frame["tile_id"]) != list(c.frame["tile_id"])
    full = pd.read_parquet(synth_tiles / "manifest_tiles.parquet")
    assert set(a.frame["tile_id"]) <= set(full.loc[full["split"] == "train", "tile_id"])
