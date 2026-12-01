"""Packaging: SHA256SUMS verifies, R-noncommercial tag for BRIGHT, --track commercial -> exit 4, seed chosen on val_iid."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from dmgcd.io_utils import sha256_file
from dmgcd.package import main, select_seed
from package_helpers import make_package_inputs, package_args


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory, stage5_runs: Path, synth_tiles: Path) -> dict[str, Path]:
    return make_package_inputs(tmp_path_factory.mktemp("pkg_inputs"), stage5_runs, synth_tiles)


def test_package_builds_verifies_and_is_noncommercial(inputs: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "artifacts"
    assert main(package_args(inputs, out)) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))["details"]
    assert rep["track_tag"] == "R-noncommercial" and rep["name"].startswith("dmgcd-M-R-noncommercial-")
    assert rep["verification"]["checksums"] == "OK" and rep["verification"]["shapes"]["dmg"] == [1, 3, 32, 32]
    pkg = Path(rep["package_dir"])
    for f in ("model_fp16.pt", "model_meta.json", "norm_stats.json", "splits_bright.yaml", "manifest_sha256.json", "precision.lock.json",
              "provenance.json", "LICENSES.md", "MODEL_CARD.md", "requirements-infer.txt", "INFER.md", "SHA256SUMS",
              "metrics/results_table.csv", "metrics/decision.json", "metrics/eval/M/summary_seeds.csv"):
        assert (pkg / f).is_file(), f
    for line in (pkg / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        assert sha256_file(pkg / rel) == digest
    meta = json.loads((pkg / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["weights_dtype"] == "float16" and meta["track_tag"] == "R-noncommercial" and meta["temperature"]["T_dmg"] == 1.3
    assert meta["gsd_m"]["p5"] > 0 and meta["class_map"]["2"] == "damaged" and meta["code_version"]["commit"] == "abc1234"
    card = (pkg / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "$" not in card and "N/A" not in card and "komponent ≠ budynek" in card and "R-noncommercial" in card
    with zipfile.ZipFile(rep["zip"]) as zf:
        assert f"{rep['name']}/SHA256SUMS" in zf.namelist()


def test_commercial_track_is_exit_4(inputs: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "artifacts_c"
    assert main(package_args(inputs, out, "--track", "commercial")) == 4
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["error_type"] == "LicenseTrackError" and "commercial_ok" in rep["message"]


def test_seed_selection_reads_only_val_iid(inputs: dict[str, Path]) -> None:
    runs = inputs["runs"]
    scores = {s: json.loads((runs / f"M_s{s}" / "final_report.json").read_text(encoding="utf-8"))["best_metric"] for s in (0, 1)}
    d, seed, score = select_seed(runs, "M")
    assert score == max(scores.values()) and d.name == f"M_s{seed}"
