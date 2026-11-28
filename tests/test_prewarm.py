"""prewarm: reads every member of the chosen splits in both shard layouts; integrity errors surface."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from bright_synth import kaggle_extract
from dmgcd.data.prewarm import prewarm_tiles
from dmgcd.errors import DataIntegrityError


def _n_tiles(tiles: Path, splits: list[str]) -> int:
    return int(pd.read_parquet(tiles / "manifest_tiles.parquet")["split"].isin(splits).sum())


@pytest.mark.parametrize("extracted", [False, True])
def test_prewarm_reads_all_members(synth_tiles: Path, tmp_path: Path, extracted: bool) -> None:
    tiles = tmp_path / "tiles"
    shutil.copytree(synth_tiles, tiles)
    if extracted:
        kaggle_extract(tiles)
    res = prewarm_tiles(tiles, ["train", "val_iid"], threads=4)
    n = _n_tiles(tiles, ["train", "val_iid"])
    assert res["tiles"] == n and res["files"] == 3 * n and res["bytes"] > 0 and res["tiles_per_s"] > 0


def test_prewarm_errors(synth_tiles: Path, tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError, match="not present"):
        prewarm_tiles(synth_tiles, ["nope"], threads=2)
    with pytest.raises(ValueError, match="threads"):
        prewarm_tiles(synth_tiles, ["train"], threads=0)
    tiles = tmp_path / "tiles"
    shutil.copytree(synth_tiles, tiles)
    kaggle_extract(tiles)
    row = pd.read_parquet(tiles / "manifest_tiles.parquet").query("split == 'train'").iloc[0]
    (tiles / Path(row.shard_post).with_suffix("") / row.member_post).unlink()
    with pytest.raises(DataIntegrityError, match="not found"):
        prewarm_tiles(tiles, ["train"], threads=2)


def test_prewarm_cli_report(synth_tiles: Path, tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    out = tmp_path / "rep"
    p = subprocess.run([python, "-m", "dmgcd.data.prewarm", "--tiles", str(synth_tiles), "--out", str(out), "--splits", "train", "--threads", "2"],
                       env=subprocess_env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "OK" and rep["details"]["tiles"] == _n_tiles(synth_tiles, ["train"])
