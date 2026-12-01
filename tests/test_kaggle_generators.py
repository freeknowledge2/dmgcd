"""The Kaggle notebook generators in tools/kaggle build notebooks whose code cells compile."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

GEN = Path(__file__).resolve().parents[1] / "tools" / "kaggle"


@pytest.mark.parametrize("name", ["make_nb_stage4.py", "make_nb_stage5.py", "make_nb_stage6.py"])
def test_generator_cells_compile(name: str, tmp_path: Path) -> None:
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(GEN / name), "--out", str(out)], check=True, capture_output=True, text=True)
    cells = json.loads(out.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert len(code) >= 6
    for c in code:
        compile("".join(c["source"]), name, "exec")


def test_stage5_notebook_uses_every_stage5_cli(tmp_path: Path) -> None:
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(GEN / "make_nb_stage5.py"), "--out", str(out)], check=True, capture_output=True, text=True)
    text = "".join("".join(c["source"]) for c in json.loads(out.read_text(encoding="utf-8"))["cells"])
    for cli in ("dmgcd.eval", "dmgcd.calibration", "dmgcd.error_analysis", "dmgcd.stress", "dmgcd.codec_check", "--checkpoint', 'last", "--tta"):
        assert cli in text, cli
