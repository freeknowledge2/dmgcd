"""Tiling on synthetic archives: content, shards, resume, grid mismatch, codec fallback, restricted split."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dmgcd.data.tiling as tiling_mod
from bright_synth import SIZE, EventSpec, make_synth_bright, run_pipeline
from dmgcd.data.bright_source import Raster, decode_geotiff, load_bright_config
from dmgcd.data.codecs import decode_gray, decode_optical
from dmgcd.data.shards import ShardReader
from dmgcd.data.tiling import PostMatcher, TilingRun, WelfordStats, corner_shift_px, grids_match, pad_to_multiple
from dmgcd.data.tiling import main as tiling_main
from dmgcd.errors import DataIntegrityError, DiskBudgetError, ResumeError

EVENTS = {
    "alpha-quake": EventSpec("earthquake", 4, 3, origin=(500000.0, 5000000.0)),
    "gamma-fire": EventSpec("wildfire", 3, 3, origin=(600000.0, 5100000.0)),
    "delta-quake": EventSpec("earthquake", 2, 1, origin=(700000.0, 5200000.0)),
    "eps-fire": EventSpec("wildfire", 1, 2, origin=(710000.0, 5200000.0)),
    "zeta-war": EventSpec("conflict", 2, 1, origin=(720000.0, 5200000.0)),
}


def _prepare(tmp_path: Path, **kw: object):
    sb = make_synth_bright(tmp_path, EVENTS, **kw)  # type: ignore[arg-type]
    run_pipeline(sb, tiling=False)
    return sb, load_bright_config(sb.config_path)


def test_tiles_match_source_pixels(tmp_path: Path) -> None:
    sb, cfg = _prepare(tmp_path, config_overrides={"shard_target_gb": 0.00002})
    report = TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    assert report["status"] == "COMPLETED" and report["codec"] == "png"
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    splits = pd.read_parquet(sb.meta_dir / "splits.parquet")
    expected_raw = splits[splits["split"].isin(tiling_mod.TILED_SPLITS)]["raw_id"]
    assert set(tiles["raw_id"]) == set(expected_raw)
    assert (tiles.groupby("raw_id").size() == (SIZE // 32) ** 2).all()
    assert len(list((sb.tiles_dir / "train").glob("tiles_*.zip"))) > 1  # rotation with the tiny shard target
    # pixels: compare one tile with the source GeoTIFFs
    row = tiles.sort_values("tile_id").iloc[5]
    pre_zip = zipfile.ZipFile(sb.zip_dir / "pre-event.zip")
    tgt_zip = zipfile.ZipFile(sb.work_dir / "target.zip")
    ev, idx = row.raw_id.rsplit("_", 1)
    pre_src = decode_geotiff(pre_zip.read(f"pre-event/{ev}_{idx}_pre_disaster.tif"), "pre").array
    tgt_src = decode_geotiff(tgt_zip.read(f"target/{ev}_{idx}_building_damage.tif"), "tgt").array[0]
    reader = ShardReader(sb.tiles_dir)
    y0, x0 = row.row * 32, row.col * 32
    pre_t = decode_optical(reader.read(row.shard_pre, row.member_pre))
    mask_t = decode_gray(reader.read(row.shard_mask, row.member_mask))
    assert np.array_equal(pre_t, pre_src[:, y0 : y0 + 32, x0 : x0 + 32])
    assert np.array_equal(mask_t, tgt_src[y0 : y0 + 32, x0 : x0 + 32])
    assert row.px_0 + row.px_1 + row.px_2 + row.px_3 + row.px_255 == 32 * 32
    reader.close_all()
    pre_zip.close()
    tgt_zip.close()
    stats = json.loads((sb.tiles_dir / "stats.json").read_text())
    assert stats["n_tiles"] == int((tiles["split"] == "train").sum())
    assert len(stats["optical"]["mean"]) == 3 and len(stats["sar"]["mean"]) == 1
    assert all(0 < s < 255 for s in stats["optical"]["std"])


def test_tile_geometry_and_metric_bounds(tmp_path: Path) -> None:
    sb, cfg = _prepare(tmp_path)
    TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    manifest = pd.read_parquet(sb.meta_dir / "manifest_raw.parquet").set_index("raw_id")
    t = tiles[tiles["raw_id"] == "alpha-quake_00000001"].sort_values("tile_id")
    raw = manifest.loc["alpha-quake_00000001"]
    r1c1 = t[(t["row"] == 1) & (t["col"] == 1)].iloc[0]
    assert r1c1.transform_c == pytest.approx(raw.transform_c + 32 * raw.transform_a)
    assert r1c1.transform_f == pytest.approx(raw.transform_f + 32 * raw.transform_e)
    assert r1c1.tb_maxx - r1c1.tb_minx == pytest.approx(32.0)
    assert (t["metric_epsg"] == 32633).all()


def test_resume_after_time_budget(tmp_path: Path) -> None:
    sb, cfg = _prepare(tmp_path)
    first = TilingRun(cfg, sb.meta_dir, sb.tiles_dir, time_budget_h=0.0).run()
    assert first["status"] == "PARTIAL" and first["stop_reason"] == "time_budget_reached"
    assert not (sb.tiles_dir / "stats.json").exists()
    with pytest.raises(ResumeError):
        TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    (sb.tiles_dir / "train" / "tiles_9999.zip.tmp").parent.mkdir(parents=True, exist_ok=True)
    (sb.tiles_dir / "train" / "tiles_9999.zip.tmp").write_bytes(b"junk")
    final = TilingRun(cfg, sb.meta_dir, sb.tiles_dir, resume=True).run()
    assert final["status"] == "COMPLETED"
    assert not list(sb.tiles_dir.rglob("*.tmp"))
    resumed = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet").sort_values("tile_id").reset_index(drop=True)
    fresh_dir = tmp_path / "fresh"
    TilingRun(cfg, sb.meta_dir, fresh_dir).run()
    fresh = pd.read_parquet(fresh_dir / "manifest_tiles.parquet").sort_values("tile_id").reset_index(drop=True)
    assert resumed["tile_id"].tolist() == fresh["tile_id"].tolist()
    assert resumed["md5_pre_array"].tolist() == fresh["md5_pre_array"].tolist()
    reader = ShardReader(sb.tiles_dir)
    for r in resumed.itertuples(index=False):
        assert reader.read(r.shard_mask, r.member_mask)
    reader.close_all()


def test_cli_exit_codes(tmp_path: Path) -> None:
    sb, _ = _prepare(tmp_path)
    args = ["--config", str(sb.config_path), "--meta", str(sb.meta_dir), "--out", str(sb.tiles_dir)]
    assert tiling_main(args) == 0
    rep = json.loads((sb.tiles_dir / "report.json").read_text())
    assert rep["status"] == "COMPLETED"
    assert tiling_main(args) == 6  # outputs exist without --resume
    assert tiling_main(args + ["--resume"]) == 0


def test_grid_mismatch_is_excluded_and_fatal_above_1pct(tmp_path: Path) -> None:
    def mutate(kind: str, rid: str, item: dict) -> None:
        if kind == "post" and rid == "alpha-quake_00000002":
            t = list(item["transform"])
            t[2] += 3.0
            item["transform"] = tuple(t)

    sb, cfg = _prepare(tmp_path, mutate=mutate)
    with pytest.raises(DataIntegrityError, match="grid_mismatch"):
        TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    excl = pd.read_csv(sb.tiles_dir / "excluded.csv")
    assert excl["raw_id"].tolist() == ["alpha-quake_00000002"] and excl["reason"].tolist() == ["grid_mismatch"]
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    assert "alpha-quake_00000002" not in set(tiles["raw_id"])


def _raster(t: tuple[float, ...], epsg: int = 32633, h: int = 1024, w: int = 1024) -> Raster:
    return Raster(np.zeros((1, 1, 1), np.uint8), t, epsg, None, 1, "uint8", h, w, (0, 0, 1, 1))  # type: ignore[arg-type]


def test_grids_match_corner_shift() -> None:
    base = (0.3, 0.0, 600000.0, 0.0, -0.3, 3000000.0)
    r = _raster
    assert grids_match(r(base), r(base), r(base)) is None
    # origin offsets: 0.02 px passes, 0.2 px and 1 px fail
    assert grids_match(r(base), r((0.3, 0.0, 600000.006, 0.0, -0.3, 3000000.0)), r(base)) is None
    msg = grids_match(r(base), r((0.3, 0.0, 600000.06, 0.0, -0.3, 3000000.0)), r(base)) or ""
    assert "corner shift post" in msg and "0.2000 px" in msg
    assert "corner shift pre" in (grids_match(r((0.3, 0.0, 600000.0, 0.0, -0.3, 3000000.3)), r(base), r(base)) or "")
    # pixel-size drift accumulates over the image: 1.5e-4 relative over 1024 px = 0.15 px at the far corner
    drift = (0.3 * (1 + 1.5e-4), 0.0, 600000.0, 0.0, -0.3, 3000000.0)
    assert grids_match(r(base), r(drift), r(base)) is not None
    assert corner_shift_px(r(drift), r(base)) == pytest.approx(1024 * 1.5e-4, rel=1e-6)
    assert "crs" in (grids_match(r(base, 32634), r(base), r(base)) or "")
    assert "shape" in (grids_match(r(base, h=1000), r(base), r(base)) or "")
    assert corner_shift_px(r(base), r((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))) == float("inf")


def test_hawaii_post_pixel_size_rounding_is_accepted() -> None:
    """Regression with the exact transforms of hawaii-wildfire_00000015 (BRIGHT, EPSG:3857)."""
    target = (0.37685996965592494, 0.0, -17440313.358379304, 0.0, -0.3768671526668186, 2378812.859168927)
    post = (0.37686827154079405, 0.0, -17440313.358379304, 0.0, -0.3768682660537119, 2378812.8591689267)
    t, p = _raster(target, 3857), _raster(post, 3857)
    shift = corner_shift_px(p, t)
    assert 0.015 < shift < 0.03  # ~0.0226 px = 8.5 mm over 1024 px
    assert grids_match(t, p, t) is None


def test_codec_fallback_then_budget_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sb, cfg = _prepare(tmp_path, config_overrides={"disk_budget_gb": 1e-6})
    monkeypatch.setattr(tiling_mod, "ESTIMATE_AFTER_PAIRS", 2)
    with pytest.raises(DiskBudgetError):
        TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    state = json.loads((sb.tiles_dir / "tiling_state.json").read_text())
    assert state["codec"] == "jpeg95" and state["fallback"]["from"] == "png"
    assert [a["codec"] for a in state["attempts"]] == ["png", "jpeg95"]


def test_codec_fallback_completes_when_jpeg_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tiling_mod, "ESTIMATE_AFTER_PAIRS", 2)
    sb, cfg = _prepare(tmp_path)
    png = TilingRun(cfg, sb.meta_dir, tmp_path / "png").run()["estimates"][0]["estimate_gb"]
    cfg.optical_codec = "jpeg95"
    jpg = TilingRun(cfg, sb.meta_dir, tmp_path / "jpg").run()["estimates"][0]["estimate_gb"]
    assert jpg < png
    cfg.optical_codec = "png"
    cfg.disk_budget_gb = (png + jpg) / 2
    report = TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    assert report["status"] == "COMPLETED" and report["codec"] == "jpeg95"
    assert report["codec_fallback"]["estimate_gb_png"] == pytest.approx(png)
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    assert set(tiles["codec"]) == {"jpeg95"} and tiles["member_pre"].str.endswith(".jpg").all()


def test_include_restricted_goes_to_separate_shards(tmp_path: Path) -> None:
    sb, cfg = _prepare(tmp_path, config_overrides={"include_restricted": True})
    TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    main = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    restricted = pd.read_parquet(sb.tiles_dir / "restricted" / "manifest_tiles_restricted.parquet")
    assert "ood_ext" not in set(main["split"])
    assert set(restricted["split"]) == {"ood_ext"} and set(restricted["event"]) == {"zeta-war"}
    assert restricted["shard_pre"].str.startswith("restricted/ood_ext/").all()


def test_limit_events_and_max_pairs(tmp_path: Path) -> None:
    sb, cfg = _prepare(tmp_path, config_overrides={"limit_events": ["alpha-quake", "delta-quake"], "max_pairs_per_event": 3})
    report = TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    assert set(tiles["event"]) <= {"alpha-quake", "delta-quake"}
    assert tiles.groupby("event")["raw_id"].nunique().max() <= 3
    assert report["pairs_total"] == 5


def test_pad_and_low_valid_tiles(tmp_path: Path) -> None:
    arr = np.arange(2 * 5 * 7).reshape(2, 5, 7)
    p = pad_to_multiple(arr, 4, mode="reflect")
    assert p.shape == (2, 8, 8) and np.array_equal(p[:, :5, :7], arr)
    m = pad_to_multiple(np.zeros((5, 7), np.uint8), 4, mode="constant", value=255)
    assert (m[5:, :] == 255).all() and (m[:, 7:] == 255).all()

    sb, cfg = _prepare(tmp_path, config_overrides={"tile_size": 48, "tile_stride": 48, "min_valid_fraction": 0.5})
    TilingRun(cfg, sb.meta_dir, sb.tiles_dir).run()
    tiles = pd.read_parquet(sb.tiles_dir / "manifest_tiles.parquet")
    # 64 px padded to 96 -> 2x2 tiles of 48; tiles in the padded column/row have valid fraction 16/48 -> dropped
    per_raw = tiles.groupby("raw_id").size()
    assert (per_raw == 1).all()
    assert (tiles["row"] == 0).all() and (tiles["col"] == 0).all()
    assert (tiles["valid_fraction"] == 1.0).all()


def test_post_matcher_buffer_and_direct_reads() -> None:
    reads: list[str] = []

    def read(n: str) -> bytes:
        reads.append(n)
        return n.encode()

    order = [f"p{i}" for i in range(10)]
    pm = PostMatcher(read, order, capacity=3)
    assert pm.get("p1") == b"p1" and pm.get("p0") == b"p0"
    assert pm.get("p9") == b"p9"  # beyond the buffer -> direct read
    assert pm.direct_reads == 1
    for n in ("p2", "p3", "p4", "p5", "p6", "p7", "p8"):
        assert pm.get(n) == n.encode()
    assert reads.count("p9") == 1 and sorted(set(reads)) == sorted(order)


def test_welford_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, (3, 5000)).astype(np.float64)
    w = WelfordStats(3)
    for chunk in np.array_split(data, 7, axis=1):
        w.update(chunk)
    res = w.result()
    assert np.allclose(res["mean"], data.mean(axis=1)) and np.allclose(res["std"], data.std(axis=1))
    assert res["n_pixels"] == 5000
