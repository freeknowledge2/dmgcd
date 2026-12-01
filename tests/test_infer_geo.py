"""Inference geometry: post in EPSG:4326 lands on the pre grid; nodata -> 255; coverage < 10 % -> exit 3;
fixed normalisation parameters reproduce a call's own stretch; GSD in metres; GeoJSON components."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")

from dmgcd.data.preprocess import normalize_optical, normalize_sar
from dmgcd.errors import DataIntegrityError
from dmgcd.inference import Temperature
from dmgcd.infer import InferenceConfig, gsd_metres, run_inference
from infer_helpers import NORM, ToyModel, reproject_to_4326, toy_forward, write_pair


def _run(pre, post, out, **kw):
    cfg = InferenceConfig(tile=128, overlap=32, batch=4, **kw)
    return run_inference(pre, post, toy_forward(ToyModel().eval()), out, norm=NORM, temperature=Temperature(), tau=0.5,
                         track="R-noncommercial", gsd_range=(0.5, 1.5), cfg=cfg)


def test_post_in_4326_is_warped_onto_pre_grid_and_nodata_is_255(tmp_path: Path) -> None:
    import rasterio

    pre, post = write_pair(tmp_path / "pair", 300, 420, pre_nodata_box=(0, 40, 0, 60))
    post4326 = reproject_to_4326(post, tmp_path / "post_4326.tif")
    s = _run(pre, post4326, tmp_path / "out", write_probs=True, vectorize=True)
    with rasterio.open(pre) as p, rasterio.open(tmp_path / "out" / "damage_class.tif") as d:
        assert d.crs == p.crs and d.transform == p.transform and (d.width, d.height) == (p.width, p.height)
        cls = d.read(1)
    assert (cls[:40, :60] == 255).all()
    assert set(np.unique(cls)) <= {0, 1, 2, 3, 255}
    assert s["coverage"] > 0.9 and s["grid"]["width"] == 420 and not s["warnings"]
    for name in ("building", "intact", "damaged", "destroyed"):
        assert (tmp_path / "out" / f"prob_{name}.tif").is_file()
    gj = json.loads((tmp_path / "out" / "components.geojson").read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == s["n_components"]
    if gj["features"]:
        f = gj["features"][0]
        lon, lat = f["geometry"]["coordinates"][0][0]
        assert -180 <= lon <= 180 and -90 <= lat <= 90 and f["properties"]["area_m2"] > 0
        assert f["properties"]["class"] in ("intact", "damaged", "destroyed")


def test_low_coverage_is_data_error_and_partial_coverage_warns(tmp_path: Path) -> None:
    pre, post = write_pair(tmp_path / "pair", 300, 420)
    tiny = reproject_to_4326(post, tmp_path / "tiny.tif", crop=(0.2, 0.2))
    with pytest.raises(DataIntegrityError) as ei:
        _run(pre, tiny, tmp_path / "out1")
    assert ei.value.exit_code == 3 and ei.value.context["coverage"] < 0.10
    half = reproject_to_4326(post, tmp_path / "half.tif", crop=(1.0, 0.6))
    s = _run(pre, half, tmp_path / "out2")
    assert any("covers only" in w for w in s["warnings"])


def test_gsd_warning_and_resample(tmp_path: Path) -> None:
    pre, post = write_pair(tmp_path / "pair", 200, 240, gsd=3.0)
    s = _run(pre, post, tmp_path / "out")
    assert any("poza rozkładem treningowym" in w for w in s["warnings"]) and s["gsd_m"] == pytest.approx(3.0)
    r = _run(pre, post, tmp_path / "out_rs", resample_to_gsd=1.5)
    assert r["gsd_m"] == pytest.approx(1.5) and r["grid"]["width"] == 480


def test_gsd_metres_geographic_and_fixed_norm_params() -> None:
    from rasterio.transform import from_origin

    g = gsd_metres("EPSG:4326", from_origin(14.0, 50.0, 1e-5, 1e-5), 100, 100)
    assert 0.7 < g < 1.2
    assert gsd_metres("EPSG:32633", from_origin(5e5, 5e6, 0.5, 0.5), 10, 10) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    opt = rng.normal(500, 100, (3, 40, 50)).astype(np.float32)
    sar = rng.random((1, 40, 50)).astype(np.float32) + 0.01
    a, pa = normalize_optical(opt)
    b, pb = normalize_sar(sar)
    a2, _ = normalize_optical(opt, None, pa)
    b2, _ = normalize_sar(sar, None, pb)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)
    a3, pa3 = normalize_optical(opt[:, :10, :10], None, pa)   # a window with the scene's parameters
    assert np.array_equal(a3, a[:, :10, :10]) and pa3["channels"][0]["lo"] == pa["channels"][0]["lo"]
