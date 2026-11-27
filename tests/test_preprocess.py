"""normalize_optical / normalize_sar / optical_quality."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from dmgcd.data.preprocess import normalize_optical, normalize_sar, optical_quality, stretch_to_uint8


def test_optical_uint8_rgb_is_bit_identical() -> None:
    arr = np.random.default_rng(0).integers(0, 256, (3, 40, 50), dtype=np.uint8)
    out, params = normalize_optical(arr)
    assert params["mode"] == "identity"
    assert out.dtype == np.uint8 and out.shape == arr.shape
    assert out.tobytes() == arr.tobytes()


def test_optical_more_than_three_channels_warns(caplog: pytest.LogCaptureFixture) -> None:
    arr = np.random.default_rng(1).integers(0, 256, (4, 8, 8), dtype=np.uint8)
    with caplog.at_level(logging.WARNING):
        out, _ = normalize_optical(arr)
    assert np.array_equal(out, arr[:3])
    assert any("4 channels" in r.message for r in caplog.records)


def test_optical_uint16_stretch_uses_valid_pixels() -> None:
    rng = np.random.default_rng(2)
    arr = rng.integers(1000, 3000, (3, 64, 64)).astype(np.uint16)
    arr[:, :4, :4] = 0
    out, params = normalize_optical(arr, nodata=0)
    assert params["mode"] == "stretch"
    assert out.dtype == np.uint8 and out.shape == (3, 64, 64)
    assert (out[:, :4, :4] == 0).all()
    for ch in params["channels"]:
        assert 1000 <= ch["lo"] < ch["hi"] <= 3000
        assert ch["n_valid"] == 64 * 64 - 16
    valid = out[:, 4:, 4:]
    assert valid.min() == 0 and valid.max() == 255


def test_optical_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        normalize_optical(np.zeros((8, 8), np.uint8))
    with pytest.raises(ValueError):
        normalize_optical(np.zeros((2, 8, 8), np.uint8))


def test_sar_uint8_identity_and_2d_input() -> None:
    arr = np.random.default_rng(3).integers(0, 256, (16, 16), dtype=np.uint8)
    out, params = normalize_sar(arr)
    assert params["mode"] == "identity" and out.shape == (1, 16, 16)
    assert np.array_equal(out[0], arr)


def test_sar_linear_converted_to_db() -> None:
    rng = np.random.default_rng(4)
    lin = rng.uniform(1e-4, 1.0, (1, 32, 32)).astype(np.float32)
    out, params = normalize_sar(lin)
    assert params["mode"] == "linear_to_db"
    assert -40.0 < params["lo"] < params["hi"] <= 0.0
    assert out.dtype == np.uint8 and out.shape == (1, 32, 32)
    order_in = np.argsort(lin.ravel())
    assert np.all(np.diff(out.ravel()[order_in].astype(int)) >= 0)  # monotone mapping


def test_sar_already_db_and_nodata() -> None:
    db = np.random.default_rng(5).uniform(-25.0, 5.0, (1, 20, 20)).astype(np.float32)
    db[0, 0, 0] = -9999.0
    db[0, 0, 1] = np.nan
    out, params = normalize_sar(db, nodata=-9999.0)
    assert params["mode"] == "db"
    assert out[0, 0, 0] == 0 and out[0, 0, 1] == 0
    assert params["n_valid"] == 398


def test_sar_rejects_multiband() -> None:
    with pytest.raises(ValueError):
        normalize_sar(np.zeros((2, 4, 4), np.float32))


def test_stretch_constant_band() -> None:
    band = np.full((5, 5), 7.0)
    out, s = stretch_to_uint8(band, np.ones((5, 5), bool))
    assert s["lo"] == s["hi"] == 7.0 and (out == 0).all()
    out, s = stretch_to_uint8(band, np.zeros((5, 5), bool))
    assert s["n_valid"] == 0 and (out == 0).all()


def test_optical_quality_flags() -> None:
    flat = np.full((3, 10, 10), 100, np.uint8)
    q = optical_quality(flat)
    assert q["std"] == 0.0 and q["flag_low_contrast"] and not q["flag_zero_frac"]
    zeros = np.zeros((3, 10, 10), np.uint8)
    zeros[:, :2] = 255
    q = optical_quality(zeros)
    assert q["zero_fraction"] == pytest.approx(0.8) and q["flag_zero_frac"]
    busy = np.random.default_rng(6).integers(0, 256, (3, 10, 10), dtype=np.uint8)
    q = optical_quality(busy)
    assert not q["flag_low_contrast"] and not q["flag_zero_frac"]
