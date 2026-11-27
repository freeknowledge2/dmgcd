"""Splits (groups, assignment, buffer, pinned validation) and the nine zero-leak assertions."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest

from bright_synth import EventSpec, make_synth_bright, run_pipeline
from dmgcd.data.bright_source import BrightDataConfig
from dmgcd.data.check_splits import (
    LeakCheckInputs,
    assert_buffer,
    assert_groups_disjoint,
    assert_manifest_hash_and_mask_values,
    assert_no_duplicate_content,
    assert_no_tile_overlap,
    assert_ood_ext_isolated,
    assert_ood_test_isolated,
    assert_raw_ids_disjoint,
    assert_tile_split_matches_raw,
    load_inputs,
    run_all_checks,
)
from dmgcd.data.splits import apply_buffer, assign_groups, iid_groups, validate_pinned_events
from dmgcd.data.tables import atomic_write_parquet
from dmgcd.errors import ConfigMismatchError, DataLeakError
from dmgcd.io_utils import sha256_file

# --------------------------------------------------------------------------- synthetic tables


def _img(raw_id: str, event: str, x0: float, y0: float = 0.0, size: float = 100.0, n_comp: int = 5) -> dict:
    return {"raw_id": raw_id, "event": event, "bm_minx": x0, "bm_miny": y0, "bm_maxx": x0 + size, "bm_maxy": y0 + size, "n_components": n_comp}


def _tables(tmp_path: Path) -> LeakCheckInputs:
    manifest = pd.DataFrame(
        [
            _img("e1_1", "e1", 0), _img("e1_2", "e1", 300), _img("e1_3", "e1", 600), _img("e1_4", "e1", 120),
            _img("ood_1", "ood", 0), _img("ext_1", "ext", 0),
        ]
    )
    splits = pd.DataFrame(
        {
            "raw_id": ["e1_1", "e1_2", "e1_3", "e1_4", "ood_1", "ext_1"],
            "event": ["e1", "e1", "e1", "e1", "ood", "ext"],
            "group_id": ["e1:g0", "e1:g1", "e1:g2", "e1:g1", "ood:ood", "ext:ood"],
            "split": ["train", "val_iid", "test_iid", "discard", "ood_test", "ood_ext"],
        }
    )
    rows = []
    for i, r in enumerate(manifest.itertuples(index=False)):
        sp = splits.loc[splits["raw_id"] == r.raw_id, "split"].iloc[0]
        if sp in ("discard", "ood_ext"):
            continue
        rows.append(
            {
                "tile_id": f"{r.raw_id}_r0_c0", "raw_id": r.raw_id, "event": r.event, "split": sp, "metric_epsg": 32633,
                "tb_minx": r.bm_minx, "tb_miny": r.bm_miny, "tb_maxx": r.bm_maxx, "tb_maxy": r.bm_maxy,
                "md5_pre_array": f"pre{i:030d}", "md5_post_array": f"post{i:029d}",
                "pre_is_constant": False, "post_is_constant": False, "mask_values": "0,1,2",
            }
        )
    tiles = pd.DataFrame(rows)
    mpath = atomic_write_parquet(manifest, tmp_path / "manifest_raw.parquet")
    doc = {"manifest_raw_sha256": sha256_file(mpath), "split_config": {"buffer_m": 60.0, "class_values": [0, 1, 2, 3]}}
    return LeakCheckInputs(manifest, mpath, splits, doc, tiles)


def test_valid_tables_pass_all_nine(tmp_path: Path) -> None:
    results = run_all_checks(_tables(tmp_path))
    assert [r["status"] for r in results] == ["PASS"] * 9


def _v1(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.splits = pd.concat([inp.splits, pd.DataFrame([{"raw_id": "e1_1", "event": "e1", "group_id": "e1:g9", "split": "test_iid"}])])
    return lambda: assert_raw_ids_disjoint(inp.splits)


def _v2(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.splits.loc[inp.splits["raw_id"] == "e1_2", "group_id"] = "e1:g0"
    return lambda: assert_groups_disjoint(inp.splits)


def _v3(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.splits = pd.concat([inp.splits, pd.DataFrame([{"raw_id": "ood_2", "event": "ood", "group_id": "ood:x", "split": "train"}])])
    return lambda: assert_ood_test_isolated(inp.splits)


def _v4(inp: LeakCheckInputs) -> Callable[[], None]:
    extra = inp.tiles.iloc[[0]].copy()
    extra["tile_id"], extra["raw_id"], extra["event"], extra["split"] = "ext_1_r0_c0", "ext_1", "ext", "ood_ext"
    inp.tiles = pd.concat([inp.tiles, extra], ignore_index=True)
    return lambda: assert_ood_ext_isolated(inp.splits, inp.tiles)


def _v5(inp: LeakCheckInputs) -> Callable[[], None]:
    m = inp.tiles["raw_id"] == "e1_2"
    inp.tiles.loc[m, ["tb_minx", "tb_maxx"]] = [50.0, 150.0]
    return lambda: assert_no_tile_overlap(inp.tiles)


def _v6(inp: LeakCheckInputs) -> Callable[[], None]:
    m = inp.manifest["raw_id"] == "e1_2"
    inp.manifest.loc[m, ["bm_minx", "bm_maxx"]] = [130.0, 230.0]
    return lambda: assert_buffer(inp.splits, inp.manifest, 60.0)


def _v7(inp: LeakCheckInputs) -> Callable[[], None]:
    src = inp.tiles.loc[inp.tiles["raw_id"] == "e1_1", "md5_post_array"].iloc[0]
    inp.tiles.loc[inp.tiles["raw_id"] == "ood_1", "md5_post_array"] = src
    return lambda: assert_no_duplicate_content(inp.tiles)


def _v8(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.tiles.loc[inp.tiles["raw_id"] == "e1_3", "split"] = "val_iid"
    return lambda: assert_tile_split_matches_raw(inp.tiles, inp.splits)


def _v9_hash(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.splits_doc["manifest_raw_sha256"] = "0" * 64
    return lambda: assert_manifest_hash_and_mask_values(inp.manifest_path, inp.splits_doc, inp.tiles, {0, 1, 2, 3, 255})


def _v9_mask(inp: LeakCheckInputs) -> Callable[[], None]:
    inp.tiles.loc[0, "mask_values"] = "0,7"
    return lambda: assert_manifest_hash_and_mask_values(inp.manifest_path, inp.splits_doc, inp.tiles, {0, 1, 2, 3, 255})


@pytest.mark.parametrize(
    "number,violate",
    [(1, _v1), (2, _v2), (3, _v3), (4, _v4), (5, _v5), (6, _v6), (7, _v7), (8, _v8), (9, _v9_hash), (9, _v9_mask)],
)
def test_each_assertion_has_teeth(tmp_path: Path, number: int, violate: Callable[[LeakCheckInputs], Callable[[], None]]) -> None:
    inp = _tables(tmp_path)
    check = violate(inp)
    with pytest.raises(DataLeakError) as ei:
        check()
    assert ei.value.context["assertion"] == number
    assert ei.value.exit_code == 3
    with pytest.raises(DataLeakError) as ei_all:
        run_all_checks(inp)
    statuses = {r["assertion"]: r["status"] for r in ei_all.value.context["results"]}
    assert statuses[number] == "FAIL"


def test_constant_arrays_are_not_duplicates(tmp_path: Path) -> None:
    inp = _tables(tmp_path)
    inp.tiles["md5_pre_array"] = "same"
    inp.tiles["pre_is_constant"] = True
    assert_no_duplicate_content(inp.tiles)


def test_examples_are_capped_at_20(tmp_path: Path) -> None:
    splits = pd.DataFrame({"raw_id": [f"r{i}" for i in range(30)] * 2, "event": "e", "group_id": "g", "split": ["train"] * 30 + ["val_iid"] * 30})
    with pytest.raises(DataLeakError) as ei:
        assert_raw_ids_disjoint(splits)
    assert ei.value.context["n_violations"] == 30 and len(ei.value.context["examples"]) == 20


# --------------------------------------------------------------------------- split construction


def _cfg(**kw: object) -> BrightDataConfig:
    base = dict(
        hf_repo="x",
        event_types={"a": "earthquake", "b": "earthquake", "c": "wildfire", "o1": "earthquake", "o2": "wildfire", "r": "conflict"},
        ood_test_events=["o1", "o2"],
        restricted_events=["r"],
    )
    base.update(kw)
    return BrightDataConfig(**base)  # type: ignore[arg-type]


def _manifest(comp: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame([{"raw_id": f"{e}_1", "event": e, "n_components": n} for e, n in comp.items()])


def test_pinned_validation_ok_and_failures() -> None:
    ok = _manifest({"a": 40, "b": 30, "c": 10, "o1": 8, "o2": 7, "r": 100})
    table = validate_pinned_events(ok, _cfg())
    assert table[-1]["share_of_rcore"] == pytest.approx(15 / 95)
    with pytest.raises(ConfigMismatchError, match="share"):
        validate_pinned_events(_manifest({"a": 10, "b": 10, "c": 10, "o1": 30, "o2": 30, "r": 1}), _cfg())
    no_peer = _manifest({"a": 40, "b": 30, "o1": 8, "o2": 7, "r": 100})
    with pytest.raises(ConfigMismatchError, match="no same-type event") as ei:
        validate_pinned_events(no_peer, _cfg(ood_building_share=(0.0, 1.0)))
    assert any(r.get("event") == "o2" for r in ei.value.context["table"])
    with pytest.raises(ConfigMismatchError, match="absent"):
        validate_pinned_events(_manifest({"a": 1, "c": 1, "o1": 1, "r": 1}), _cfg(ood_building_share=(0.0, 1.0)))


def _event_df(boxes: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    rows = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        rows.append({"raw_id": f"e_{i:03d}", "event": "e", "bm_minx": x0, "bm_miny": y0, "bm_maxx": x1, "bm_maxy": y1,
                     "cx_m": (x0 + x1) / 2, "cy_m": (y0 + y1) / 2})
    return pd.DataFrame(rows)


def test_groups_merge_overlap_not_touch() -> None:
    # blocks of 100 m; image 0 in block 0, image 1 overlaps it by 33 % but sits in block 1,
    # image 2 (block 2) only touches image 1 (shared edge); image 4 overlaps image 3 by 0.5 % (< 1 %).
    df = _event_df([(0, 0, 90, 90), (60, 0, 150, 90), (150, 0, 260, 90), (1000, 0, 1100, 100), (1099.5, 0, 1199.5, 100)])
    g = iid_groups(df, 100.0, 0.01)
    assert g[0] == g[1]
    assert g[2] != g[1]
    assert g[3] != g[4]
    assert all(x.startswith("e:g") for x in g)


def test_assignment_and_small_event() -> None:
    groups = pd.DataFrame({"group_id": [f"g{i}" for i in range(10)], "n_components": [50, 40, 30, 20, 10, 10, 5, 5, 0, 0], "n_images": [1] * 10})
    out, warns = assign_groups(groups, {"train": 0.7, "val_iid": 0.15, "test_iid": 0.15}, 0, "e")
    assert set(out.values()) == {"train", "val_iid", "test_iid"} and not warns
    comp = {s: groups.loc[groups["group_id"].map(out) == s, "n_components"].sum() for s in ("train", "val_iid", "test_iid")}
    assert comp["train"] > comp["val_iid"] and comp["train"] > comp["test_iid"]
    assert out == assign_groups(groups, {"train": 0.7, "val_iid": 0.15, "test_iid": 0.15}, 0, "e")[0]  # deterministic
    small, warns = assign_groups(groups.head(2), {"train": 0.7, "val_iid": 0.15, "test_iid": 0.15}, 0, "e")
    assert set(small.values()) == {"train"} and "only 2 group" in warns[0]


def test_buffer_discards_close_images() -> None:
    df = _event_df([(0, 0, 100, 100), (130, 0, 230, 100), (300, 0, 400, 100)])
    df["split"] = ["train", "val_iid", "test_iid"]
    split, dist = apply_buffer(df, 60.0)
    assert split.tolist() == ["train", "discard", "test_iid"]
    assert dist.iloc[1] == pytest.approx(30.0) and dist.iloc[2] == pytest.approx(200.0) and np.isnan(dist.iloc[0])


# --------------------------------------------------------------------------- end-to-end


def test_pipeline_on_synthetic_data_passes_all_checks(tmp_path: Path) -> None:
    events = {
        "alpha-quake": EventSpec("earthquake", 5, 4, origin=(500000.0, 5000000.0), gap=10.0),
        "gamma-fire": EventSpec("wildfire", 4, 3, origin=(600000.0, 5100000.0), gap=2.0),
        "delta-quake": EventSpec("earthquake", 2, 2, origin=(700000.0, 5200000.0)),
        "eps-fire": EventSpec("wildfire", 2, 2, origin=(710000.0, 5200000.0)),
        "zeta-war": EventSpec("conflict", 2, 2, origin=(720000.0, 5200000.0)),
    }
    sb = make_synth_bright(tmp_path, events)
    run_pipeline(sb)
    inp = load_inputs(sb.meta_dir, sb.tiles_dir)
    assert set(inp.tiles["split"]) >= {"train", "ood_test"}
    assert "ood_ext" not in set(inp.tiles["split"])
    assert (inp.splits["split"] == "discard").any()  # gamma-fire images are 2 m apart < 5 m buffer
    results = run_all_checks(inp)
    assert all(r["status"] == "PASS" for r in results)


def test_web_mercator_event_with_hawaii_like_post_grid(tmp_path: Path) -> None:
    """An EPSG:3857 event whose post rasters carry hawaii's pixel-size rounding: no exclusion, 9/9 PASS."""
    import json

    gsd = 0.37685996965592494
    events = {
        "hawk-fire": EventSpec("wildfire", 6, 4, epsg=3857, origin=(-17440313.358379304, 2378812.859168927), gsd=gsd, gap=40.0),
        "alpha-quake": EventSpec("earthquake", 4, 3, origin=(500000.0, 5000000.0)),
        "delta-quake": EventSpec("earthquake", 2, 1, origin=(700000.0, 5200000.0)),
        "eps-fire": EventSpec("wildfire", 1, 2, origin=(710000.0, 5200000.0)),
    }

    def mutate(kind: str, rid: str, item: dict) -> None:
        if kind == "post" and rid.startswith("hawk-fire"):
            a, b, c, d, e, f = item["transform"]
            item["transform"] = (0.37686827154079405, b, c, d, -0.3768682660537119, f)

    sb = make_synth_bright(tmp_path, events, mutate=mutate)
    run_pipeline(sb)
    report = json.loads((sb.tiles_dir / "tiling_report.json").read_text())
    assert report["status"] == "COMPLETED" and report["pairs_excluded"] == 0
    hawk_shift = report["max_corner_shift_px"]["per_event"]["hawk-fire"]
    assert 0.0 < hawk_shift["grid_shift_post_px"] < 0.01 and hawk_shift["grid_shift_pre_px"] == 0.0
    inp = load_inputs(sb.meta_dir, sb.tiles_dir)
    hawk = inp.tiles[inp.tiles["event"] == "hawk-fire"]
    assert set(hawk["crs_epsg"]) == {3857} and set(hawk["metric_epsg"]) == {32604}
    assert {"train", "val_iid", "test_iid"} <= set(hawk["split"])  # spatial assertions 5/6 really exercised
    assert all(r["status"] == "PASS" for r in run_all_checks(inp))


@pytest.mark.kaggle
def test_real_manifest_from_env() -> None:
    meta = os.environ.get("DMGCD_TILES_META")
    if not meta:
        pytest.skip("DMGCD_TILES_META not set")
    meta_dir = Path(meta)
    results = run_all_checks(load_inputs(meta_dir, meta_dir.parent))
    assert len(results) == 9 and all(r["status"] == "PASS" for r in results)
