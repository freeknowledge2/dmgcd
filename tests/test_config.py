"""Strict config loading, base inheritance and hashing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import pytest
import yaml

from dmgcd.config import config_hash, load_config_dict, load_yaml_config
from dmgcd.errors import ConfigMismatchError


@dataclass
class Optim:
    lr: float
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])


@dataclass
class TrainCfg:
    name: str
    track: Literal["research", "commercial"]
    sources: list[str]
    optim: Optim
    batch_size: int = 8
    pretrained: bool = True
    out_dir: Path = Path("runs")
    note: Optional[str] = None
    aug: dict[str, float] = field(default_factory=dict)


def _w(p: Path, data: dict) -> Path:
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


BASE = {
    "name": "A",
    "track": "research",
    "sources": ["bright:@rcore", "timm_imagenet_weights"],
    "optim": {"lr": 1e-3, "betas": [0.9, 0.99]},
    "aug": {"flip": 0.5, "rot": 0.25},
}


def test_load_and_types(tmp_path: Path) -> None:
    cfg = load_yaml_config(_w(tmp_path / "a.yaml", BASE), TrainCfg)
    assert cfg.optim.lr == 1e-3 and cfg.batch_size == 8 and isinstance(cfg.out_dir, Path)


def test_unknown_key_named(tmp_path: Path) -> None:
    bad = dict(BASE, optim={"lr": 1.0, "momentum": 0.9})
    with pytest.raises(ConfigMismatchError, match="optim.momentum"):
        load_yaml_config(_w(tmp_path / "a.yaml", bad), TrainCfg)


def test_wrong_type_named(tmp_path: Path) -> None:
    with pytest.raises(ConfigMismatchError, match="expected int"):
        load_yaml_config(_w(tmp_path / "a.yaml", dict(BASE, batch_size="8")), TrainCfg)
    with pytest.raises(ConfigMismatchError, match="expected bool"):
        load_yaml_config(_w(tmp_path / "a.yaml", dict(BASE, pretrained=1)), TrainCfg)
    with pytest.raises(ConfigMismatchError, match="one of"):
        load_yaml_config(_w(tmp_path / "a.yaml", dict(BASE, track="both")), TrainCfg)


def test_missing_required(tmp_path: Path) -> None:
    data = {k: v for k, v in BASE.items() if k != "sources"}
    with pytest.raises(ConfigMismatchError, match="missing required config key 'sources'"):
        load_yaml_config(_w(tmp_path / "a.yaml", data), TrainCfg)


def test_duplicate_key(tmp_path: Path) -> None:
    p = tmp_path / "d.yaml"
    p.write_text("name: a\nname: b\n", encoding="utf-8")
    with pytest.raises(ConfigMismatchError, match="duplicate key"):
        load_config_dict(p)


def test_base_merges_dicts_and_replaces_lists(tmp_path: Path) -> None:
    _w(tmp_path / "base.yaml", BASE)
    sub = tmp_path / "exp"
    sub.mkdir()
    child = _w(sub / "child.yaml", {"base": "../base.yaml", "name": "B", "sources": ["urbansarfloods"], "optim": {"lr": 5e-4}, "aug": {"rot": 0.0}})
    merged = load_config_dict(child)
    assert "base" not in merged
    assert merged["sources"] == ["urbansarfloods"]  # replaced, never concatenated
    assert merged["optim"] == {"lr": 5e-4, "betas": [0.9, 0.99]}  # deep-merged dict, base list kept
    assert merged["aug"] == {"flip": 0.5, "rot": 0.0}
    run_dir = tmp_path / "run"
    cfg = load_yaml_config(child, TrainCfg, run_dir=run_dir)
    assert cfg.name == "B"
    resolved = yaml.safe_load((run_dir / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert resolved == merged
    assert config_hash(resolved) == config_hash(merged)


def test_child_list_replaces_base_list_in_nested(tmp_path: Path) -> None:
    _w(tmp_path / "b.yaml", BASE)
    c = _w(tmp_path / "c.yaml", {"base": "b.yaml", "optim": {"betas": [0.5]}})
    assert load_config_dict(c)["optim"]["betas"] == [0.5]


def test_cycle(tmp_path: Path) -> None:
    _w(tmp_path / "a.yaml", {"base": "b.yaml", "name": "a"})
    _w(tmp_path / "b.yaml", {"base": "a.yaml", "name": "b"})
    with pytest.raises(ConfigMismatchError, match="cycle") as ei:
        load_config_dict(tmp_path / "a.yaml")
    chain = ei.value.context["chain"]
    assert chain[0].endswith("a.yaml") and chain[1].endswith("b.yaml") and chain[2].endswith("a.yaml")


def test_missing_base(tmp_path: Path) -> None:
    c = _w(tmp_path / "c.yaml", {"base": "nope.yaml"})
    with pytest.raises(ConfigMismatchError, match="not found") as ei:
        load_config_dict(c)
    assert len(ei.value.context["chain"]) == 2


def test_max_depth(tmp_path: Path) -> None:
    _w(tmp_path / "f0.yaml", {"name": "x"})
    for i in range(1, 5):
        _w(tmp_path / f"f{i}.yaml", {"base": f"f{i - 1}.yaml"})
    assert load_config_dict(tmp_path / "f3.yaml") == {"name": "x"}  # 3 base hops: allowed
    with pytest.raises(ConfigMismatchError, match="deeper"):
        load_config_dict(tmp_path / "f4.yaml")


def test_config_hash_exclude_and_canonical() -> None:
    a = {"x": 1, "y": {"z": 2, "log": "debug"}, "base": "ignored.yaml"}
    b = {"y": {"log": "info", "z": 2}, "x": 1}
    assert config_hash(a, {"y.log"}) == config_hash(b, {"y.log"})
    assert config_hash(a) != config_hash(b)
    assert config_hash({"x": 1}) == config_hash({"x": 1, "base": "q"})
    assert len(config_hash(b)) == 64
