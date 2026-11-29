"""Stage 4 configs: loading, inheritance, license gates, hashes — and compatibility with Kaggle version #6."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dmgcd.checkpoint import SEMANTIC_EXCLUDE
from dmgcd.config import config_hash, load_config_dict, load_yaml_config
from dmgcd.data.augmentations import load_aug_config
from dmgcd.errors import ConfigMismatchError, LicenseTrackError
from dmgcd.licenses import validate_track
from dmgcd.models.registry import build_model
from dmgcd.run_matrix import MODEL_B_MARKER, load_matrix
from dmgcd.train import TrainConfig, _check_pretrained_sources, _parse_args, _resolved, load_train_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
DATA = Path(__file__).resolve().parent / "data"
STAGE4 = ("train_B_crossattn.yaml", "train_B_changemamba.yaml", "train_A_noshift.yaml")


@pytest.mark.parametrize("name", [*STAGE4, "train_A.yaml"])
def test_train_configs_load_and_pass_license_gates(name: str) -> None:
    cfg = load_yaml_config(CONFIGS / name, TrainConfig)
    assert cfg.track == "research"
    validate_track(cfg.track, list(cfg.sources), purpose="train")
    _check_pretrained_sources(cfg)  # gate 1b: pretrained weights are among the sources
    with pytest.raises(LicenseTrackError) as ei:
        validate_track("commercial", list(cfg.sources), purpose="train")
    assert ei.value.exit_code == 4


def test_aug_noshift_loads_and_only_disables_misregistration() -> None:
    base = load_aug_config(CONFIGS / "aug.yaml")
    noshift = load_aug_config(CONFIGS / "aug_noshift.yaml")
    assert noshift.misreg.p == 0.0 and noshift.misreg.max_shift_px == 0.0
    assert base.misreg.p > 0 and base.misreg.max_shift_px > 0
    for name in ("sampler", "cpu_geom", "scale", "photometric", "blur", "haze", "speckle", "sar_gain", "sar_blur", "loader"):
        assert getattr(noshift, name) == getattr(base, name), name


def test_crossattn_config_inherits_but_lists_replace() -> None:
    merged = load_config_dict(CONFIGS / "train_B_crossattn.yaml")
    assert merged["encoder"] == "convnext_tiny" and merged["model"] == "crossattn_unet"
    assert merged["sources"] == ["bright:@rcore", "timm_imagenet_weights"]
    assert merged["splits"] == {"train": ["train"], "val": ["val_iid"]}  # inherited from train_A
    assert merged["max_iters"] == 25000 and merged["batch_size"] == 8 and merged["ddp"] is False


def test_changemamba_config_without_output_map_is_exit_6() -> None:
    cfg, _ = load_train_config(CONFIGS / "train_B_changemamba.yaml")
    assert cfg.output_map is None
    with pytest.raises(ConfigMismatchError) as ei:
        build_model(cfg, bldg_prior=0.2)
    assert ei.value.exit_code == 6 and "output_map" in str(ei.value)


def test_hash_A_differs_from_A_noshift_and_B() -> None:
    hashes = {n: config_hash(load_config_dict(CONFIGS / n), exclude=set(SEMANTIC_EXCLUDE)) for n in ("train_A.yaml", *STAGE4)}
    assert len(set(hashes.values())) == len(hashes)


@pytest.mark.parametrize("seed", [0, 1])
def test_resolved_config_hash_matches_kaggle_v6_runs(seed: int) -> None:
    """The dict part of config_hash that train.py / run_matrix compute for train_A.yaml equals the one of the
    finished Kaggle version #6 runs A_r34_s0 / A_r34_s1 (config_resolved.yaml copied from the notebook output).
    The other parts (manifest / splits sha256, precision lock amp_dtype) are the same files on Kaggle, so
    run_matrix reuses those runs instead of retraining them."""
    args = _parse_args(["--config", str(CONFIGS / "train_A.yaml"), "--run-dir", "x", "--seed", str(seed), "--device", "cuda:0"])
    cfg, merged = load_train_config(CONFIGS / "train_A.yaml")
    ours = _resolved(merged, args, Path("x"), cfg)
    v6 = yaml.safe_load((DATA / f"v6_A_r34_s{seed}_config_resolved.yaml").read_text(encoding="utf-8"))
    assert config_hash(ours, exclude=set(SEMANTIC_EXCLUDE)) == config_hash(v6, exclude=set(SEMANTIC_EXCLUDE))
    differing = {k for k in set(ours) | set(v6) if ours.get(k) != v6.get(k)}
    assert differing <= set(SEMANTIC_EXCLUDE), differing  # only run_dir/device/num_workers/... differ


def test_matrix_yaml() -> None:
    m = load_matrix(CONFIGS / "matrix.yaml")
    names = [j.name for j in m.jobs]
    assert names == ["A_r34_s0", "A_r34_s1", "A_r34_s2", "B_s0", "B_s1", "B_s2", "A_noshift_s0"]
    by = {j.name: j for j in m.jobs}
    assert by["A_r34_s0"].config == by["A_r34_s1"].config == "configs/train_A.yaml"
    assert [by[f"A_r34_s{s}"].seed for s in range(3)] == [0, 1, 2]
    assert all(by[f"B_s{s}"].config == MODEL_B_MARKER for s in range(3))
    assert by["A_noshift_s0"].config == "configs/train_A_noshift.yaml"
    assert m.eval_splits == ["val_iid", "test_iid", "ood_test"] and m.eval_checkpoints == ["best", "last"]
    assert m.min_start_min == 25.0 and m.budget_reserve_min == 10.0 and m.num_slots == 2 and m.workers_per_proc == 2
