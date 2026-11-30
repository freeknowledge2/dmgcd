"""Codec check: PNG -> NOT_APPLICABLE, mixed codecs -> 3, synthetic image vs its JPEG q95 with a dummy model,
tiles rebuilt from the archives equal the stored tiles, full CLI path on a 'jpeg95'-labelled copy."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dmgcd.codec_check import DELTA_MAX, compare_codecs, main, manifest_codec, reference_tiles, sample_raw_ids
from dmgcd.data.bright_source import BrightSource, load_bright_config
from dmgcd.data.codecs import decode_optical, encode_optical
from dmgcd.data.dataset import BrightTileDataset
from dmgcd.data.tables import atomic_write_parquet, read_parquet
from dmgcd.data.tiling import select_jobs
from dmgcd.errors import DataIntegrityError
from dmgcd.train import main as train_main
from train_helpers import train_args, write_train_config


def _image(seed: int, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(3, size // 8, size // 8), dtype=np.uint8)
    return np.repeat(np.repeat(base, 8, axis=1), 8, axis=2) + rng.integers(0, 3, size=(3, size, size), dtype=np.uint8)


def _pairs(n: int = 6):
    for i in range(n):
        pre = _image(i)
        jpg = decode_optical(encode_optical(pre, "jpeg95"))
        post = np.full((1, 64, 64), 100, np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[8:40, 8:40] = 1 + i % 3
        yield f"raw{i // 2}", "ev", f"t{i}", (pre, post, mask), (jpg, post, mask)


def _dummy(sensitivity: float):
    """Building where the red channel is above 100; damage class follows green. ``sensitivity`` scales how
    strongly tiny pixel changes move the decision (0 -> codec-blind)."""
    def predict(pre: torch.Tensor, post: torch.Tensor):
        x = pre.float() / 255.0
        noise = sensitivity * torch.sin(pre.float() * 12.9898).mean(dim=1)
        q = torch.sigmoid((x[:, 0] - 0.4) * 20 + noise)
        s = torch.softmax(torch.stack([x[:, 1], 1 - x[:, 1], x[:, 2] + noise], dim=1) * 5, dim=1)
        return q, s
    return predict


def test_synthetic_pair_delta_and_status() -> None:
    blind = compare_codecs(_dummy(0.0), _pairs(), n_boot=200)
    assert blind["n_tiles"] == 6 and blind["n_raw"] == 3
    assert abs(blind["delta"]["score"]) <= DELTA_MAX and blind["status"] == "PASS"
    assert blind["mean_abs_diff_q_bldg"] >= 0 and blind["delta_score_ci"][0] <= blind["delta_score_ci"][1]
    sensitive = compare_codecs(_dummy(50.0), _pairs(), n_boot=200)
    assert sensitive["status"] == ("PASS" if abs(sensitive["delta"]["score"]) <= DELTA_MAX else "FAIL")
    assert sensitive["mean_abs_diff_q_bldg"] > blind["mean_abs_diff_q_bldg"]


def test_mask_mismatch_and_manifest_codec() -> None:
    def bad():
        for raw, ev, tid, png, jpg in _pairs(1):
            yield raw, ev, tid, png, (jpg[0], jpg[1], np.zeros_like(jpg[2]))
    with pytest.raises(DataIntegrityError):
        compare_codecs(_dummy(0.0), bad())
    assert manifest_codec(pd.DataFrame({"codec": ["png", "png"]})) == "png"
    with pytest.raises(DataIntegrityError):
        manifest_codec(pd.DataFrame({"codec": ["png", "jpeg95"]}))


def test_rebuilt_tiles_equal_stored_png_tiles(synth_tiles: Path) -> None:
    root = synth_tiles.parent
    cfg = load_bright_config(root / "data_bright_test.yaml")
    man = read_parquet(synth_tiles / "manifest_tiles.parquet")
    raws = sample_raw_ids(man, 3)
    assert raws == sample_raw_ids(man, 3) and len(raws) == min(3, man.loc[man["split"] == "val_iid", "raw_id"].nunique())
    jobs = [j for j in select_jobs(read_parquet(root / "meta" / "manifest_raw.parquet"), read_parquet(root / "meta" / "splits.parquet"), cfg)
            if j.raw_id in set(raws)]
    ds = BrightTileDataset(synth_tiles, synth_tiles / "manifest_tiles.parquet", ["val_iid"], cpu_geom_aug=False, return_meta=False, tile_size=32)
    index = {t: i for i, t in enumerate(ds.frame["tile_id"])}
    n = 0
    with BrightSource(cfg) as src:
        for job in jobs:
            for tid, (pre, post, mask) in reference_tiles(cfg, src, job).items():
                item = ds[index[tid]]
                assert np.array_equal(pre, item["pre"].numpy()) and np.array_equal(post, item["post"].numpy())
                assert np.array_equal(mask.astype(np.int64), item["mask"].numpy())
                n += 1
    assert n > 0


def test_cli_png_not_applicable_mixed_and_jpeg_path(synth_tiles: Path, stage5_runs: Path, tmp_path: Path) -> None:
    root = synth_tiles.parent
    cfg = root / "data_bright_test.yaml"
    out = tmp_path / "cc"
    assert main(["--run-dir", str(stage5_runs / "M_s0"), "--config", str(cfg), "--device", "cpu", "--out", str(out)]) == 0
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["status"] == "NOT_APPLICABLE"
    # a tile copy labelled jpeg95 (pixels are still the lossless ones -> delta 0 -> PASS) and a run trained on it
    tiles = tmp_path / "tiles"
    shutil.copytree(synth_tiles, tiles)
    man = read_parquet(tiles / "manifest_tiles.parquet")
    atomic_write_parquet(man.assign(codec="jpeg95"), tiles / "manifest_tiles.parquet")
    run = tmp_path / "run"
    assert train_main(train_args(write_train_config(tmp_path / "cfg", tiles, max_iters=4, eval_every=2, warmup_iters=1), run)) == 0
    out2 = tmp_path / "cc2"
    assert main(["--run-dir", str(run), "--config", str(cfg), "--meta-dir", str(root / "meta"), "--n-pairs", "3",
                 "--device", "cpu", "--out", str(out2)]) == 0
    rep = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "PASS" and rep["details"]["delta"]["score"] == 0.0 and rep["details"]["n_raw"] >= 1
    # mixed codecs -> exit 3
    atomic_write_parquet(man.assign(codec=["png"] + ["jpeg95"] * (len(man) - 1)), tiles / "manifest_tiles.parquet")
    run2 = tmp_path / "run2"
    assert train_main(train_args(write_train_config(tmp_path / "cfg2", tiles, max_iters=2, eval_every=2, warmup_iters=1), run2)) == 0
    assert main(["--run-dir", str(run2), "--config", str(cfg), "--device", "cpu", "--out", str(tmp_path / "cc3")]) == 3
