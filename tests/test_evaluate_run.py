"""evaluate_run on a tiny CPU run (synthetic 32 px tiles): metrics vs sklearn, per-tile/per-event outputs,
best/last, freshness, guards (best_split, ood_ext, manifest)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import confusion_matrix, f1_score

from dmgcd.checkpoint import load_checkpoint, save_checkpoint
from dmgcd.data.augmentations import GpuPairAugment, load_aug_config
from dmgcd.data.dataset import BrightTileDataset
from dmgcd.data.tables import read_parquet
from dmgcd.evaluate_run import COUNT_COLUMNS, _train_config, eval_is_fresh, main, named_metrics, summarise_tiles, tile_confusions
from dmgcd.metrics import DamageMetrics
from dmgcd.models.registry import build_model
from dmgcd.train import main as train_main
from train_helpers import train_args, write_train_config

SPLITS = "val_iid,test_iid,ood_test"


def _eval(run_dir: Path, *extra: str) -> int:
    return main(["--run-dir", str(run_dir), "--splits", SPLITS, "--device", "cpu", "--num-workers", "0", *extra])


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, synth_tiles: Path) -> Path:
    """A finished 20-iteration CPU run with best.pt (selected on val_iid) and last.pt."""
    d = tmp_path_factory.mktemp("evalrun")
    cfg = write_train_config(d, synth_tiles, max_iters=20, eval_every=10)
    run = d / "run"
    assert train_main(train_args(cfg, run)) == 0
    assert (run / "best.pt").is_file() and (run / "last.pt").is_file()
    return run


@pytest.fixture()
def run_copy(trained: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "run"
    shutil.copytree(trained, dst)
    return dst


def test_tile_confusions_matches_naive_loop() -> None:
    g = torch.Generator().manual_seed(0)
    pred = torch.randint(0, 4, (3, 8, 8), generator=g)
    gt = torch.randint(0, 4, (3, 8, 8), generator=g)
    gt[0, 0, :4] = 255
    got = tile_confusions(pred, gt)
    for b in range(3):
        valid = gt[b] != 255
        want = confusion_matrix(gt[b][valid].numpy(), pred[b][valid].numpy(), labels=[0, 1, 2, 3])
        assert np.array_equal(got[b].numpy(), want)


def test_evaluate_best_and_last_outputs(run_copy: Path, synth_tiles: Path) -> None:
    assert _eval(run_copy, "--checkpoints", "best,last") == 0
    manifest = read_parquet(synth_tiles / "manifest_tiles.parquet")
    for tag, summ_name, tiles_name in (("best", "eval_summary.json", "per_tile_counts.parquet"),
                                       ("last", "eval_summary_last.json", "per_tile_counts_last.parquet")):
        summary = json.loads((run_copy / summ_name).read_text(encoding="utf-8"))
        tiles = read_parquet(run_copy / tiles_name)
        assert set(summary) == {"val_iid", "test_iid", "ood_test"}
        assert {"tile_id", "raw_id", "event", "event_type", "split", *COUNT_COLUMNS, "score", "F1_loc", "F1_dmg"} <= set(tiles.columns)
        for split, s in summary.items():
            part = tiles[tiles["split"] == split]
            want = manifest[manifest["split"] == split]
            assert s["n_tiles"] == len(part) == len(want), (tag, split)
            assert s["n_raw"] == want["raw_id"].nunique()
            conf = part[COUNT_COLUMNS].to_numpy().sum(axis=0).reshape(4, 4)
            assert s["global"]["confusion"] == conf.tolist()
            assert sum(e["n_tiles"] for e in s["per_event"].values()) == len(part)
            per_event_sum = sum(np.asarray(e["confusion"]) for e in s["per_event"].values())
            assert np.array_equal(per_event_sum, conf)
            assert {"F1_intact", "F1_damaged", "F1_destroyed", "score", "F1_loc", "F1_dmg", "mIoU_dmg"} <= set(s["global"])
        assert set(summary["ood_test"]["per_event"]) == set(manifest.loc[manifest["split"] == "ood_test", "event"])
    state = json.loads((run_copy / "eval_state.json").read_text(encoding="utf-8"))
    assert state["best"]["key"]["step"] != state["last"]["key"]["step"] or state["best"]["key"]["checkpoint_sha256"] != state["last"]["key"]["checkpoint_sha256"]
    assert json.loads((run_copy / "report_train.json").read_text(encoding="utf-8"))["command"] == "train"  # train's own report kept


def test_metrics_agree_with_sklearn(run_copy: Path, synth_tiles: Path) -> None:
    """Independent re-computation (own model build + plain dataset iteration + sklearn) of val_iid."""
    assert _eval(run_copy, "--checkpoints", "best") == 0
    summary = json.loads((run_copy / "eval_summary.json").read_text(encoding="utf-8"))["val_iid"]["global"]
    ck = load_checkpoint(run_copy / "best.pt")
    cfg = _train_config(ck, None)
    model = build_model(cfg, bldg_prior=0.2)
    model.load_state_dict(ck["model"])
    model.eval()
    aug = GpuPairAugment(load_aug_config(cfg.path(cfg.aug)), json.loads(cfg.stats_path().read_text(encoding="utf-8")),
                         use_imagenet_norm=cfg.pretrained, seed=0, device="cpu")
    ds = BrightTileDataset(synth_tiles, synth_tiles / "manifest_tiles.parquet", ["val_iid"], cpu_geom_aug=False, return_meta=False, tile_size=32)
    gts, preds = [], []
    dm = DamageMetrics()
    with torch.inference_mode():
        for i in range(len(ds)):
            item = ds[i]
            batch = aug({k: v[None] for k, v in item.items()}, train=False)
            out = model(batch["pre"], batch["post"])
            pred = dm.predict(out)[0]
            valid = item["mask"] != 255
            gts.append(item["mask"][valid].numpy())
            preds.append(pred[valid].numpy())
    gt, pr = np.concatenate(gts), np.concatenate(preds)
    assert summary["confusion"] == confusion_matrix(gt, pr, labels=[0, 1, 2, 3]).tolist()
    assert summary["F1_loc"] == pytest.approx(f1_score(gt > 0, pr > 0), abs=1e-12)
    bld = gt > 0
    for k, name in ((1, "intact"), (2, "damaged"), (3, "destroyed")):
        if (gt == k).any() or (pr[bld] == k).any():
            want = f1_score(gt[bld] == k, pr[bld] == k, zero_division=0.0)
            assert summary[f"F1_{name}"] == pytest.approx(want, abs=1e-12)


def test_deterministic_and_fresh_results_are_reused(run_copy: Path) -> None:
    assert _eval(run_copy, "--checkpoints", "best,last") == 0
    first = read_parquet(run_copy / "per_tile_counts.parquet")
    assert eval_is_fresh(run_copy, "best", SPLITS.split(",")) and eval_is_fresh(run_copy, "last", SPLITS.split(","))
    assert _eval(run_copy, "--checkpoints", "best,last") == 0
    rep = json.loads((run_copy / "report_evaluate_run.json").read_text(encoding="utf-8"))
    assert all(c["evaluated"] == [] and c["reused"] == SPLITS.split(",") for c in rep["details"]["checkpoints"])
    assert _eval(run_copy, "--checkpoints", "best", "--force") == 0
    again = read_parquet(run_copy / "per_tile_counts.parquet")
    key = ["split", "tile_id"]
    pd.testing.assert_frame_equal(first.sort_values(key).reset_index(drop=True), again.sort_values(key).reset_index(drop=True))
    # a changed last.pt (e.g. training continued) invalidates only the "last" results
    ck = load_checkpoint(run_copy / "last.pt")
    ck["step"] = int(ck["step"]) + 1
    save_checkpoint(run_copy / "last.pt", ck)
    assert eval_is_fresh(run_copy, "best", SPLITS.split(",")) and not eval_is_fresh(run_copy, "last", SPLITS.split(","))
    assert _eval(run_copy, "--checkpoints", "best,last") == 0
    rep = json.loads((run_copy / "report_evaluate_run.json").read_text(encoding="utf-8"))
    by = {c["checkpoint"]: c for c in rep["details"]["checkpoints"]}
    assert by["best"]["evaluated"] == [] and by["last"]["evaluated"] == SPLITS.split(",")


def test_new_split_is_added_without_recomputing_others(run_copy: Path) -> None:
    assert main(["--run-dir", str(run_copy), "--splits", "val_iid", "--device", "cpu", "--num-workers", "0"]) == 0
    assert main(["--run-dir", str(run_copy), "--splits", "val_iid,ood_test", "--device", "cpu", "--num-workers", "0"]) == 0
    rep = json.loads((run_copy / "report_evaluate_run.json").read_text(encoding="utf-8"))
    c = rep["details"]["checkpoints"][0]
    assert c["evaluated"] == ["ood_test"] and c["reused"] == ["val_iid"]
    tiles = read_parquet(run_copy / "per_tile_counts.parquet")
    assert set(tiles["split"]) == {"val_iid", "ood_test"}


def test_best_split_must_be_val_iid(run_copy: Path) -> None:
    ck = load_checkpoint(run_copy / "best.pt")
    ck["best_split"] = "train"
    save_checkpoint(run_copy / "best.pt", ck)
    assert _eval(run_copy) == 6
    rep = json.loads((run_copy / "report.json").read_text(encoding="utf-8"))
    assert rep["error_type"] == "ResumeError" and "val_iid" in rep["message"]


def test_ood_ext_needs_flag_and_bad_args(run_copy: Path) -> None:
    assert main(["--run-dir", str(run_copy), "--splits", "ood_ext", "--device", "cpu"]) == 4
    assert main(["--run-dir", str(run_copy), "--splits", "train", "--device", "cpu"]) == 1
    assert main(["--run-dir", str(run_copy), "--checkpoints", "worst", "--device", "cpu"]) == 1
    assert main(["--run-dir", str(run_copy.parent / "nope"), "--device", "cpu"]) == 6


def test_manifest_changed_since_training_is_exit_6(run_copy: Path) -> None:
    derived = json.loads((run_copy / "derived.json").read_text(encoding="utf-8"))
    derived["manifest_sha256"] = "0" * 64
    (run_copy / "derived.json").write_text(json.dumps(derived), encoding="utf-8")
    assert _eval(run_copy) == 6


def test_summarise_tiles_and_named_metrics() -> None:
    rows = []
    for i, (event, raw) in enumerate((("e1", "r1"), ("e1", "r1"), ("e1", "r2"), ("e2", "r3"))):
        c = np.zeros(16, dtype=np.int64)
        c[0], c[5], c[10], c[15], c[6] = 10 + i, 5, 3, 2, 1
        rows.append({"tile_id": f"t{i}", "raw_id": raw, "event": event, "event_type": "quake", "split": "ood_test", **dict(zip(COUNT_COLUMNS, c))})
    df = pd.DataFrame(rows)
    s = summarise_tiles(df)
    assert s["n_tiles"] == 4 and s["n_raw"] == 3 and set(s["per_event"]) == {"e1", "e2"}
    assert s["per_event"]["e1"]["n_tiles"] == 3 and s["per_event"]["e1"]["n_raw"] == 2
    m = named_metrics(df[COUNT_COLUMNS].to_numpy().sum(axis=0))
    assert m == s["global"] and m["F1_intact"] == m["F1_c"][0]


def test_crossattn_unet_trains_resumes_and_evaluates_end_to_end(tmp_path: Path, synth_tiles: Path) -> None:
    """Model B through the unchanged Stage 3 loop (CPU, ConvNeXt-Atto, 32 px): train -> interrupted -> resumed ->
    completed -> evaluate_run on IID and OOD splits."""
    cfg = write_train_config(tmp_path, synth_tiles, model="crossattn_unet", encoder="convnext_atto", max_iters=8, eval_every=4, warmup_iters=2)
    run = tmp_path / "runB"
    assert train_main(train_args(cfg, run, "--stop-after", "5")) == 0
    assert json.loads((run / "run_state.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    assert train_main(train_args(cfg, run, "--resume", "auto")) == 0
    final = json.loads((run / "final_report.json").read_text(encoding="utf-8"))
    assert final["status"] == "completed" and final["step"] == 8 and final["best_split"] == "val_iid"
    assert load_checkpoint(run / "best.pt")["config"]["model"] == "crossattn_unet"
    assert _eval(run, "--checkpoints", "best,last") == 0
    summary = json.loads((run / "eval_summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"val_iid", "test_iid", "ood_test"} and all(0.0 <= s["global"]["score"] <= 1.0 for s in summary.values())
