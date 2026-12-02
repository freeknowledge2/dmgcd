"""Research-protocol configs: the baseline configs (and the config_hash of the finished runs) are frozen; the new
gate configs differ from train_A.yaml only where the protocol says so."""

from __future__ import annotations

from pathlib import Path

import pytest

from dmgcd.config import config_hash, load_config_dict

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# dict-level config_hash of the merged YAML, recorded on 2026-12-01 before the research-protocol changes
FROZEN = {
    "train_A.yaml": "c5bf73729afc2f7b7e922be73fb80d685b3cdfb46d8bca5a62dc7891bfedfc82",
    "train_A_noshift.yaml": "bedd5f01730576113ff2fa082d4994feebd50705f215eda018c0538456f3f449",
    "train_B_crossattn.yaml": "8773461587a6d09741a5b6ab10bca9ea64048b5311fb901f1a5a3ce17e5c7bf7",
}


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_baseline_config_hash_frozen(name: str) -> None:
    d = load_config_dict(CONFIGS / name)
    assert config_hash(d) == FROZEN[name]
    assert "input_mode" not in d and "sar_aug_mode" not in d


def _diff(a: dict, b: dict) -> set[str]:
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def test_optical_only_differs_only_by_input_mode() -> None:
    a, o = load_config_dict(CONFIGS / "train_A.yaml"), load_config_dict(CONFIGS / "train_A_optical_only.yaml")
    assert _diff(a, o) == {"input_mode"} and o["input_mode"] == "optical_only"
    assert config_hash(o) != config_hash(a)
    for k in ("model", "encoder", "max_iters", "batch_size", "seeds", "aug", "lr_encoder", "lr_rest"):
        assert o.get(k) == a.get(k), k


def test_bright_official_configs() -> None:
    a = load_config_dict(CONFIGS / "train_A.yaml")
    off = load_config_dict(CONFIGS / "train_A_bright_official.yaml")
    assert _diff(a, off) == {"manifest", "tiles_root"} and off["manifest"].endswith("manifest_tiles_official.parquet")
    assert off["tiles_root"] == "/kaggle/working/tiles_official"  # main tiles + buffer418 merged by dmgcd.data.merge_tiles
    for name, aug in (("train_A_bright_official_sar_none.yaml", "configs/aug_sar_none.yaml"),
                      ("train_A_bright_official_sar_db.yaml", "configs/aug_sar_physical_db.yaml")):
        d = load_config_dict(CONFIGS / name)
        assert _diff(off, d) == {"aug"} and d["aug"] == aug


def test_aug_variants_change_only_sar_mode() -> None:
    base = load_config_dict(CONFIGS / "aug.yaml")
    assert "sar_aug_mode" not in base
    assert _diff(base, load_config_dict(CONFIGS / "aug_sar_none.yaml")) == {"sar_aug_mode"}
    assert _diff(base, load_config_dict(CONFIGS / "aug_sar_physical_db.yaml")) == {"sar_aug_mode", "sar_db_span"}


def test_new_configs_load_into_schemas() -> None:
    pytest.importorskip("torch")
    from dmgcd.data.augmentations import load_aug_config
    from dmgcd.train import load_train_config

    for name in ("train_A_optical_only.yaml", "train_A_bright_official.yaml", "train_A_bright_official_sar_none.yaml",
                 "train_A_bright_official_sar_db.yaml"):
        cfg, _ = load_train_config(CONFIGS / name)
        assert cfg.track == "research"
        load_aug_config(cfg.path(cfg.aug))
