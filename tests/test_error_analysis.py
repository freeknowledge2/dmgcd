"""Error gallery: rankings (200 px rule, FP exempt), tags, outputs (index.html without external resources)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from dmgcd.error_analysis import RANKINGS, rank_tiles, tile_tags
from dmgcd.error_analysis import main as gallery_main
from dmgcd.eval import main as eval_main


def _row(tid: str, **kw: float) -> dict:
    base = {"tile_id": tid, "n_gt_bldg": 500, "dmg_fn": 0, "dmg_fp": 0, "loc_fn": 0, "err_bldg": 0, "mean_conf": 0.5,
            "err_total": 10, "err_border": 0, "comp_median_area": 100.0, "dd_conf": 0}
    base.update(kw)
    return base


def test_rankings_skip_small_tiles_except_fp() -> None:
    df = pd.DataFrame([
        _row("a", dmg_fn=50, loc_fn=5),
        _row("b", dmg_fn=80, n_gt_bldg=100, dmg_fp=900),   # small: only in the FP ranking
        _row("c", dmg_fn=60, err_bldg=400, mean_conf=0.9),  # confidently wrong (80 %)
        _row("d", err_bldg=300, mean_conf=0.95),            # 60 % wrong
        _row("e", err_bldg=100, mean_conf=0.99),            # 20 % wrong: not listed
    ])
    r = rank_tiles(df, 2)
    assert list(r["dmg_fn"]["tile_id"]) == ["c", "a"]
    assert list(r["dmg_fp"]["tile_id"]) == ["b"]
    assert list(r["loc_fn"]["tile_id"]) == ["a"]
    assert list(r["confident_wrong"]["tile_id"]) == ["c", "d"]


def test_tags() -> None:
    row = pd.Series(_row("x", err_total=10, err_border=6, comp_median_area=40.0, err_bldg=400, mean_conf=0.9, dd_conf=30, dmg_fn=10, dmg_fp=5))
    assert tile_tags(row, True) == ["border_effect", "small_components", "overconfident", "damaged_destroyed_confusion", "low_contrast_pre"]
    clean = pd.Series(_row("y", comp_median_area=math.nan, mean_conf=math.nan))
    assert tile_tags(clean, False) == []


def test_gallery_end_to_end(stage5_runs: Path, tmp_path: Path) -> None:
    ev = tmp_path / "eval"
    run = stage5_runs / "M_s0"
    assert eval_main(["--run-dir", str(run), "--splits", "ood_test", "--device", "cpu", "--num-workers", "0", "--out", str(ev)]) == 0
    out = tmp_path / "gallery"
    assert gallery_main(["--run-dir", str(run), "--split", "ood_test", "--eval-dir", str(ev / "M_s0"), "--top-k", "3",
                         "--min-bldg-px", "1", "--device", "cpu", "--out", str(out)]) == 0
    meta = pd.read_csv(out / "metadata.csv")
    assert set(meta["ranking"]) <= set(RANKINGS) and len(meta) > 0
    assert all((out / p).is_file() for p in meta["png"])
    assert meta["crs_epsg"].notna().all() and (meta["maxx"] > meta["minx"]).all()
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "<img" in page and "http://" not in page and "https://" not in page
    tags = pd.read_csv(out / "tag_summary.csv")
    assert tags["n_tiles"].sum() == meta["tile_id"].nunique()
    # a missing evaluation is exit 6
    assert gallery_main(["--run-dir", str(run), "--split", "test_iid", "--eval-dir", str(ev / "M_s0"), "--device", "cpu",
                         "--out", str(tmp_path / "g2")]) == 6
