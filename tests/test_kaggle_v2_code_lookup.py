"""K00 failure 2026-12-30: Kaggle unpacked the zipped code dataset without its dmgcd/ folder, and the notebook set-up
looked only for ``**/dmgcd/pyproject.toml``. The code tree is now recognised by content, in both layouts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kaggle" / "v2"))


def _tree(base: Path) -> Path:
    (base / "src" / "dmgcd").mkdir(parents=True)
    (base / "pyproject.toml").write_text("[project]\nname='dmgcd'\n", encoding="utf-8")
    (base / "CODE_VERSION.json").write_text('{"commit": "x"}', encoding="utf-8")
    return base


@pytest.mark.parametrize("layout", ["dmgcd-code/dmgcd", "dmgcd-code", "datasets/johnberret/dmgcd-code/versions/3"])
def test_notebook_setup_and_find_repo_accept_both_layouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    import make_kernels_v2
    import stage_lib

    inp = tmp_path / "input"
    _tree(inp / layout)
    (inp / "other" / "pyproject.toml").parent.mkdir(parents=True)
    (inp / "other" / "pyproject.toml").write_text("", encoding="utf-8")  # not a code tree: no src/dmgcd, no CODE_VERSION
    monkeypatch.setenv("DMGCD_KAGGLE_INPUT", str(inp))
    monkeypatch.delenv("DMGCD_REPO", raising=False)
    assert stage_lib.find_repo() == Path("/tmp/dmgcd") and (Path("/tmp/dmgcd") / "CODE_VERSION.json").is_file()
    setup = make_kernels_v2.SETUP.split("NEED_PIP")[0].replace("/kaggle/input", str(inp)).replace("/tmp/dmgcd", str(tmp_path / "repo"))
    ns: dict = {}
    exec(compile(setup, "setup", "exec"), ns)  # noqa: S102 - the notebook's own set-up cell
    assert (tmp_path / "repo" / "src" / "dmgcd").is_dir()


def test_two_code_trees_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stage_lib

    inp = tmp_path / "input"
    _tree(inp / "a")
    _tree(inp / "b")
    monkeypatch.setenv("DMGCD_KAGGLE_INPUT", str(inp))
    monkeypatch.delenv("DMGCD_REPO", raising=False)
    with pytest.raises(stage_lib.StageBlocked):
        stage_lib.find_repo()
