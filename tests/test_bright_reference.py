"""Experiment E1 (protocol 1.1): vendored BRIGHT UNet, input format, per-tile confusion, Zenodo file picking (no network),
``bright_reference eval`` end to end on synthetic tiles (CPU) and the ``gates e1`` decision."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dmgcd.bright_reference import confusion_per_tile, fetch, main as ref_main, pick_unet_file, pick_unet_member
from dmgcd.errors import DataIntegrityError
from dmgcd.gates import E1, PROTOCOL_VERSION_E1, decide_e1, main as gates_main, pooled_paired_bootstrap
from dmgcd.models.bright_unet import BRIGHT_MEAN, BRIGHT_STD, BrightUNet, bright_input, load_bright_unet
from dmgcd.research_metrics import COUNT_COLUMNS

PROTOCOL = Path(__file__).resolve().parents[1] / "RESEARCH_PROTOCOL.md"


# ------------------------------------------------------------------------------------------ model
def test_unet_parameter_names_match_official_layout() -> None:
    sd = BrightUNet().state_dict()
    for key in ("encoder1.block.0.weight", "encoder5.block.4.running_var", "upconv4.weight", "decoder1.block.3.weight", "final_conv.bias"):
        assert key in sd, key
    assert sd["encoder1.block.0.weight"].shape == (64, 6, 3, 3) and sd["final_conv.weight"].shape == (4, 64, 1, 1)
    assert BrightUNet()(torch.zeros(1, 6, 32, 32)).shape == (1, 4, 32, 32)


def test_load_strips_module_prefix_and_nested_dict(tmp_path: Path) -> None:
    ref = BrightUNet()
    torch.save({"state_dict": {f"module.{k}": v for k, v in ref.state_dict().items()}}, tmp_path / "w.pth")
    m = load_bright_unet(tmp_path / "w.pth")
    assert not m.training
    for k, v in ref.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), k


def test_load_rejects_foreign_weights(tmp_path: Path) -> None:
    torch.save({"conv.weight": torch.zeros(3, 3)}, tmp_path / "bad.pth")
    with pytest.raises(DataIntegrityError):
        load_bright_unet(tmp_path / "bad.pth")
    with pytest.raises(FileNotFoundError):
        load_bright_unet(tmp_path / "missing.pth")


def test_bright_input_matches_official_normalisation() -> None:
    pre = torch.randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8)
    post = torch.randint(0, 256, (2, 1, 16, 16), dtype=torch.uint8)
    x = bright_input(pre, post)
    assert x.shape == (2, 6, 16, 16) and x.dtype == torch.float32
    # official imutils.normalize_img on HWC float arrays, SAR stacked to 3 channels
    pre_np = pre[0].permute(1, 2, 0).numpy().astype(np.float32)
    post_np = np.repeat(post[0].permute(1, 2, 0).numpy().astype(np.float32), 3, axis=2)
    exp = [(pre_np[..., i] - BRIGHT_MEAN[i]) / BRIGHT_STD[i] for i in range(3)] + [(post_np[..., i] - BRIGHT_MEAN[i]) / BRIGHT_STD[i] for i in range(3)]
    np.testing.assert_allclose(x[0].numpy(), np.stack(exp), rtol=1e-6, atol=1e-5)
    with pytest.raises(DataIntegrityError):
        bright_input(pre.float(), post)
    with pytest.raises(DataIntegrityError):
        bright_input(pre, post.expand(-1, 3, -1, -1))


def test_confusion_per_tile_ignores_255_and_rejects_bad_values() -> None:
    mask = torch.tensor([[[0, 1], [2, 255]], [[3, 3], [1, 0]]])
    pred = torch.tensor([[[0, 2], [2, 1]], [[3, 1], [1, 0]]])
    c = confusion_per_tile(pred, mask).reshape(2, 4, 4)
    assert c[0].sum() == 3 and c[0, 0, 0] == 1 and c[0, 1, 2] == 1 and c[0, 2, 2] == 1
    assert c[1].sum() == 4 and c[1, 3, 3] == 1 and c[1, 3, 1] == 1
    with pytest.raises(DataIntegrityError):
        confusion_per_tile(pred, torch.full_like(mask, 7))


# ------------------------------------------------------------------------------------------ Zenodo picking
FILES = [{"key": "UNet_standard_ML.pth"}, {"key": "SiamAttnUNet_standard_ML.pth"}, {"key": "DeepLabV3Plus.pth"}, {"key": "ChangeMamba.pth"}]


def test_pick_unet_file() -> None:
    assert pick_unet_file(FILES)["key"] == "UNet_standard_ML.pth"
    assert pick_unet_file([{"key": "all_models.zip"}, {"key": "README.md"}])["key"] == "all_models.zip"
    assert pick_unet_file(FILES, "DeepLabV3Plus.pth")["key"] == "DeepLabV3Plus.pth"
    with pytest.raises(DataIntegrityError):
        pick_unet_file([{"key": "unet_a.pth"}, {"key": "unet_b.pth"}])
    with pytest.raises(DataIntegrityError):
        pick_unet_file(FILES, "nope.pth")


def test_pick_unet_member() -> None:
    names = ["w/standard_ML/UNet/best_model.pth", "w/cross_event/UNet/best_model.pth", "w/standard_ML/SiamAttnUNet/best_model.pth", "w/readme.txt"]
    assert pick_unet_member(names) == "w/standard_ML/UNet/best_model.pth"
    with pytest.raises(DataIntegrityError):
        pick_unet_member(["a/UNet/x.pth", "b/UNet/y.pth"])
    assert pick_unet_member(["a/UNet/x.pth", "b/UNet/y.pth"], "b/UNet/y.pth") == "b/UNet/y.pth"


def test_fetch_extracts_from_zip_without_network(tmp_path: Path) -> None:
    weights = tmp_path / "src.pth"
    torch.save(BrightUNet().state_dict(), weights)
    archive = tmp_path / "models.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(weights, "models/standard_ML/UNet/best_model.pth")
        z.writestr("models/standard_ML/SiamCRNN/best_model.pth", b"x")
    rec = {"doi": "10.5281/zenodo.15349462", "metadata": {"title": "t", "license": {"id": "cc-by-4.0"}},
           "files": [{"key": "models.zip", "size": archive.stat().st_size, "checksum": "md5:abc", "links": {"self": "https://example.invalid/models.zip"}}]}
    seen: dict[str, object] = {}

    def fake_download(url: str, dest: Path, md5: str | None, size: int | None) -> Path:
        seen.update(url=url, md5=md5)
        dest.write_bytes(archive.read_bytes())
        return dest

    out = tmp_path / "out"
    out.mkdir()
    src = fetch(out, tmp_path / "dl", get_json=lambda url: rec, download=fake_download)
    assert seen == {"url": "https://example.invalid/models.zip", "md5": "abc"}
    assert src["member"] == "models/standard_ML/UNet/best_model.pth" and src["license"] == "cc-by-4.0"
    load_bright_unet(Path(src["weights"]))
    assert json.loads((out / "weights_source.json").read_text())["sha256"] == src["sha256"]


# ------------------------------------------------------------------------------------------ eval end to end
def test_eval_cli_on_synthetic_tiles(synth_tiles: Path, tmp_path: Path) -> None:
    torch.manual_seed(0)
    torch.save(BrightUNet().state_dict(), tmp_path / "w.pth")
    base = ["eval", "--weights", str(tmp_path / "w.pth"), "--tiles-root", str(synth_tiles), "--manifest", str(synth_tiles / "manifest_tiles.parquet"),
            "--tile-size", "32", "--num-workers", "0", "--batch-size", "4"]
    assert ref_main([*base, "--out", str(tmp_path / "denied")]) == 4          # restricted weights without the flag
    out = tmp_path / "ref"
    assert ref_main([*base, "--out", str(out), "--allow-restricted-eval"]) == 0
    df = pd.read_parquet(out / "per_tile.parquet")
    manifest = pd.read_parquet(synth_tiles / "manifest_tiles.parquet")
    test = manifest[manifest["split"] == "test_iid"]
    assert sorted(df["tile_id"]) == sorted(test["tile_id"])
    valid = (test[["px_0", "px_1", "px_2", "px_3"]].sum(axis=1)).sum()
    assert int(df[COUNT_COLUMNS].to_numpy().sum()) == int(valid)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["per_event"]) == set(test["event"]) and "IoU_damaged" in metrics["pooled"]
    prov = json.loads((out / "provenance.json").read_text())
    assert "bright_official_weights" in prov["resolved"] and prov["commercial_ok"] is False

    # gates e1 on the reference alone and paired with itself (Δ = 0)
    assert gates_main(["e1", "--reference", str(out / "per_tile.parquet"), "--out", str(tmp_path / "e1")]) == 0
    dec = json.loads((tmp_path / "e1" / "decision.json").read_text())
    assert dec["gate"] == "E1" and dec["decision"] in ("INVALID", "COMPOSITION", "PIPELINE_GAP", "MIXED")
    boot = pooled_paired_bootstrap(df, df.copy(), "IoU_damaged", n_boot=50)
    assert boot["diff"] == 0.0 and boot["n_scenes"] == df["raw_id"].nunique()


# ------------------------------------------------------------------------------------------ decision
def test_e1_thresholds_match_protocol_text() -> None:
    assert (E1.metric, E1.composition_below, E1.pipeline_gap_from, E1.min_f1_loc_valid, E1.split) == ("IoU_damaged", 0.30, 0.35, 0.80, "test_iid")
    text = PROTOCOL.read_text(encoding="utf-8")
    for token in ("1.1 (2026-12-15)", "F1_loc < 0,80", "IoU_damaged < 0,30", "IoU_damaged ≥ 0,35", "COMPOSITION", "PIPELINE_GAP", "MIXED", "INVALID"):
        assert token in text, token
    assert PROTOCOL_VERSION_E1 == "1.1 (2026-12-15)"


@pytest.mark.parametrize(("iou_d", "f1_loc", "delta", "expected"), [
    (0.40, 0.70, None, "INVALID"),
    (0.25, 0.88, None, "COMPOSITION"),
    (0.299, 0.88, {"diff": 0.09, "ci_low": 0.05, "ci_high": 0.12}, "COMPOSITION"),
    (0.36, 0.88, None, "PIPELINE_GAP"),
    (0.36, 0.88, {"diff": 0.15, "ci_low": 0.10, "ci_high": 0.20}, "PIPELINE_GAP"),
    (0.36, 0.88, {"diff": 0.15, "ci_low": -0.01, "ci_high": 0.20}, "MIXED"),
    (0.32, 0.88, None, "MIXED"),
])
def test_decide_e1(iou_d: float, f1_loc: float, delta: dict | None, expected: str) -> None:
    dec = decide_e1({"IoU_damaged": iou_d, "F1_loc": f1_loc}, delta)
    assert dec["decision"] == expected and dec["protocol"] == PROTOCOL_VERSION_E1
    text = " ".join(dec["reasons"])
    assert "not attainable" not in text and "the gap is in" not in text and "contribute" not in text
    assert expected == "INVALID" or "does not identify the cause" in text


@pytest.mark.parametrize(("iou_d", "f1_loc", "delta"), [
    (float("nan"), 0.88, None), (0.36, float("nan"), None), (1.2, 0.88, None), (0.36, -0.1, None),
    (0.36, 0.88, {"diff": 0.15, "ci_low": float("nan"), "ci_high": 0.20}), (0.36, 0.88, {"diff": 0.15}),
])
def test_decide_e1_rejects_undefined_or_impossible_input(iou_d: float, f1_loc: float, delta: dict | None) -> None:
    with pytest.raises(DataIntegrityError):
        decide_e1({"IoU_damaged": iou_d, "F1_loc": f1_loc}, delta)
    with pytest.raises(DataIntegrityError):
        decide_e1({"IoU_damaged": 0.36})


def test_pooled_paired_bootstrap_detects_gap_and_rejects_mismatch() -> None:
    rng = np.random.default_rng(0)
    rows_a, rows_b = [], []
    for e in ("e1", "e2"):
        for r in range(6):
            for t in range(2):
                base = rng.integers(50, 100, 16).astype(np.int64)
                good = base.copy().reshape(4, 4)
                good[2, 2] += 400                      # reference: many correct damaged pixels
                bad = base.copy().reshape(4, 4)
                bad[2, 1] += 400                       # ours: the same pixels predicted as intact
                meta = {"tile_id": f"{e}_{r}_{t}", "raw_id": f"{e}_{r}", "event": e}
                rows_a.append({**meta, **dict(zip(COUNT_COLUMNS, good.ravel()))})
                rows_b.append({**meta, **dict(zip(COUNT_COLUMNS, bad.ravel()))})
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    res = pooled_paired_bootstrap(a, b, "IoU_damaged", n_boot=200)
    assert res["diff"] > 0.3 and res["ci_low"] > 0 and res["frac_positive"] == 1.0
    assert (res["n_boot"], res["n_boot_valid"], res["n_boot_undefined"]) == (200, 200, 0)
    with pytest.raises(DataIntegrityError):
        pooled_paired_bootstrap(a, b.iloc[1:], "IoU_damaged", n_boot=10)
