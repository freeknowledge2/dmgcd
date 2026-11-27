"""Exit-code mapping of @cli_entry, exercised through real subprocesses."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dmgcd import errors

CASES = [
    ("none", 0, "OK", None),
    ("EnvironmentPreconditionError", 2, "ERROR", "EnvironmentPreconditionError"),
    ("DataIntegrityError", 3, "ERROR", "DataIntegrityError"),
    ("DataLeakError", 3, "ERROR", "DataLeakError"),
    ("LicenseTrackError", 4, "ERROR", "LicenseTrackError"),
    ("DiskBudgetError", 5, "ERROR", "DiskBudgetError"),
    ("ResumeError", 6, "ERROR", "ResumeError"),
    ("ConfigMismatchError", 6, "ERROR", "ConfigMismatchError"),
    ("TrainingDivergedError", 7, "ERROR", "TrainingDivergedError"),
    ("QualityGateError", 8, "ERROR", "QualityGateError"),
    ("RemoteIOError", 9, "ERROR", "RemoteIOError"),
    ("ValueError", 1, "ERROR", "ValueError"),
    ("KeyboardInterrupt", 130, "INTERRUPTED", "KeyboardInterrupt"),
]


@pytest.mark.parametrize("exc,code,status,etype", CASES)
def test_cli_exit_codes(exc: str, code: int, status: str, etype: str | None, tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    out = tmp_path / "out"
    res = subprocess.run(
        [python, "-m", "cli_raiser", "--exc", exc, "--out", str(out)],
        env=subprocess_env, capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == code, res.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["exit_code"] == code
    assert report["status"] == status
    assert report["error_type"] == etype
    assert report["command"] == "cli_raiser"
    for key in ("started", "finished", "argv", "platform", "message"):
        assert key in report
    assert (out / "report_cli_raiser.json").is_file()
    if etype and etype.endswith("Error") and etype != "ValueError":
        assert report["context"] == {"value": 42}
        assert "Traceback" in report["traceback"]


def test_argparse_error_maps_to_1(tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    res = subprocess.run(
        [python, "-m", "cli_raiser", "--out", str(tmp_path)], env=subprocess_env, capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["error_type"] == "ArgumentError"


def test_exit_code_attributes() -> None:
    expected = {
        "EnvironmentPreconditionError": 2, "DataIntegrityError": 3, "DataLeakError": 3, "LicenseTrackError": 4,
        "DiskBudgetError": 5, "ResumeError": 6, "ConfigMismatchError": 6, "TrainingDivergedError": 7,
        "QualityGateError": 8, "RemoteIOError": 9,
    }
    for name, code in expected.items():
        cls = getattr(errors, name)
        assert issubclass(cls, errors.DmgcdError)
        assert cls.exit_code == code
        assert cls("x").status == "ERROR"


def test_custom_status_in_report(tmp_path: Path) -> None:
    @errors.cli_entry("out", command="custom")
    def main(argv: list[str]) -> None:
        raise errors.DataIntegrityError("changed", status="MISMATCH")

    assert main(["--out", str(tmp_path)]) == 3
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "MISMATCH"


def test_report_dir_fallback_chain(tmp_path: Path) -> None:
    @errors.cli_entry(("out", "tiles"), command="chain")
    def main(argv: list[str]) -> None:
        return None

    tiles, out = tmp_path / "tiles", tmp_path / "out"
    assert main(["--tiles", str(tiles)]) == 0
    assert (tiles / "report_chain.json").is_file()
    assert main(["--tiles", str(tiles), "--out", str(out)]) == 0
    assert (out / "report_chain.json").is_file()


def test_json_sanitize() -> None:
    import numpy as np

    data = {"p": Path("a/b"), "nan": float("nan"), "np": np.float32(1.5), "arr": np.arange(3), "t": (1, 2), "s": {"b", "a"}}
    out = errors.json_sanitize(data)
    assert out == {"p": "a/b", "nan": None, "np": 1.5, "arr": [0, 1, 2], "t": [1, 2], "s": ["a", "b"]}
    json.dumps(out, allow_nan=False)
