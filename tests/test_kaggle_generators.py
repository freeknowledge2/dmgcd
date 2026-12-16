"""The Kaggle notebook generators in tools/kaggle build notebooks whose code cells compile."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

GEN = Path(__file__).resolve().parents[1] / "tools" / "kaggle"


@pytest.mark.parametrize("name", ["make_nb_stage4.py", "make_nb_stage5.py", "make_nb_stage6.py", "make_nb_g1.py", "make_nb_g2.py", "make_nb_e1.py"])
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


def test_g1_notebook_trains_optical_only_and_decides(tmp_path: Path) -> None:
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(GEN / "make_nb_g1.py"), "--out", str(out)], check=True, capture_output=True, text=True)
    text = "".join("".join(c["source"]) for c in json.loads(out.read_text(encoding="utf-8"))["cells"])
    for token in ("train_A_optical_only.yaml", "dmgcd.gates", "'g1'", "'g0'", "dmgcd.data.sar_scale_probe", "dmgcd.evaluate_run",
                  "A_optical_only_s{s}' for s in (0, 1)", "A_r34_s{s}' for s in (0, 1)", "--seed {seed}", "G1 DECISION"):
        assert token in text, token
    assert "--config configs/train_A.yaml" not in text  # the baseline is reused from Stage 4, never retrained here


def test_g2_notebook_relabels_trains_official_and_decides(tmp_path: Path) -> None:
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(GEN / "make_nb_g2.py"), "--out", str(out)], check=True, capture_output=True, text=True)
    text = "".join("".join(c["source"]) for c in json.loads(out.read_text(encoding="utf-8"))["cells"])
    for token in ("dmgcd.data.official_split", "train_A_bright_official.yaml", "train_A_bright_official_sar_none.yaml",
                  "'g2'", "'--round', str(round_)", "'--checkpoint', 'last'", "--splits', 'val_iid,test_iid'", "G2 DECISION",
                  "dmgcd.data.merge_tiles", "tiles_buffer418", "'--min-coverage', '0.9'", "coverage'] >= 0.9", "'--tiles', str(MERGED)"):
        assert token in text, token
    assert "ood_test" not in text  # the official split has no OOD part


def test_e1_notebook_fetches_evaluates_reference_and_decides(tmp_path: Path) -> None:
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(GEN / "make_nb_e1.py"), "--out", str(out)], check=True, capture_output=True, text=True)
    text = "".join("".join(c["source"]) for c in json.loads(out.read_text(encoding="utf-8"))["cells"])
    for token in ("dmgcd.data.official_split", "dmgcd.data.merge_tiles", "'dmgcd.bright_reference', 'fetch'", "'--dest', '/tmp/bright_weights'",
                  "'dmgcd.bright_reference', 'eval'", "'--allow-restricted-eval'", "'--require-gpu'", "'--split', 'test_iid'",
                  "'dmgcd.gates', 'e1'", "'--checkpoint', 'last'", "E1 DECISION"):
        assert token in text, token
    assert "dmgcd.train" not in text and "ood_test" not in text  # inference only, official split has no OOD part
