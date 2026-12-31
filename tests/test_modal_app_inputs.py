"""Modal app (A5) fixes found before the first paid call: stage folders found at any depth (the Windows stage root keeps
them in reports/K0x/output/k0x), REPO valid inside the container, packed extraction, torch/torchvision pinned together."""
from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "tools" / "modal" / "app_v2.py").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "tools" / "modal"))
from inputs_v2 import stage_dirs, upload_plan  # noqa: E402


def _stage_dirs() -> Any:  # noqa: ANN401
    return stage_dirs


def _rep(d: Path, stage: str, finished: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "stage_report.json").write_text(json.dumps({"stage": stage, "finished": finished, "verdict": "PASS"}), encoding="utf-8")


def test_stage_dirs_finds_nested_folders_and_newest_report(tmp_path: Path) -> None:
    for s in ("K00", "K01", "K02", "K03"):
        _rep(tmp_path / "reports" / s / "output" / s.lower(), s, "2026-12-31T10:00:00")
    _rep(tmp_path / "old" / "k03", "K03", "2026-12-30T10:00:00")
    got = _stage_dirs()(tmp_path)
    assert set(got) == {"K00", "K01", "K02", "K03"}
    assert got["K03"] == tmp_path / "reports" / "K03" / "output" / "k03"


def test_stage_dirs_missing_stage_is_an_error(tmp_path: Path) -> None:
    for s in ("K00", "K01", "K02"):
        _rep(tmp_path / s.lower(), s, "2026-12-31T10:00:00")
    with pytest.raises(RuntimeError, match="K03"):
        _stage_dirs()(tmp_path)


def test_container_side_fixes_are_in_place() -> None:
    assert "REPO = HERE.parents[1]\n" in SRC and "    REPO = CODE\n" in SRC  # container: no parents[1] of /root/app_v2.py
    assert '"--pack", "zip"' in SRC and "packed_sha256(staging, p)" in SRC
    assert 'f"torchvision=={TORCHVISION}", index_url=TORCH_INDEX' in SRC and 'TORCHVISION = "0.26.0"' in SRC
    assert "upload_plan(Path(stage_root))" in SRC


def test_upload_plan_maps_to_stage_folders_and_skips_aud04_files(tmp_path: Path) -> None:
    for s in ("K00", "K01", "K02", "K03"):
        _rep(tmp_path / "reports" / s / "output" / s.lower(), s, "2026-12-31T10:00:00")
    k01 = tmp_path / "reports" / "K01" / "output" / "k01"
    (k01 / "DATASET_MANIFEST_REDACTED.json").write_text("{}", encoding="utf-8")
    (k01 / "plan").mkdir()
    (k01 / "plan" / "plan.json").write_text("{}", encoding="utf-8")
    (k01 / "DATASET_MANIFEST.json").write_text("{}", encoding="utf-8")
    dst = {d for _, d in upload_plan(tmp_path)}
    assert "/input/kaggle/k01/DATASET_MANIFEST_REDACTED.json" in dst and "/input/kaggle/k03/stage_report.json" in dst
    assert not any(d.endswith(("plan.json", "/DATASET_MANIFEST.json")) for d in dst)


def test_connector_driver_dockerfile_and_cat_guard() -> None:
    import connector_driver as cd

    df = cd.dockerfile()
    assert "torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130" in df
    assert "DMGCD_MODAL_MODE=connector" in df and "timm==" in df
    with pytest.raises(SystemExit):
        cd.cat("input/kaggle/k01/DATASET_MANIFEST_REDACTED.json")


class _FakeVol:
    """In-memory stand-in for modal.Volume (read_file / batch_upload.put_file)."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def read_file(self, path: str):  # noqa: ANN201
        key = "/" + path.lstrip("/")
        if key not in self.files:
            raise FileNotFoundError(f"{path} not found")
        return iter([self.files[key]])

    def batch_upload(self, force: bool = False):  # noqa: ANN201
        vol = self

        class _Up:
            def __enter__(self):  # noqa: ANN204
                return self

            def __exit__(self, *a: object) -> None:
                return None

            def put_file(self, src: str, dst: str) -> None:
                vol.files[dst] = Path(src).read_bytes()

        return _Up()


def test_connector_settle_uses_spawn_to_finish_wall_and_volume_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    import connector_driver as cd

    vol = _FakeVol()
    monkeypatch.setattr(cd, "_vol", lambda: vol)
    led, calls_path = cd._ledger(vol)
    e = led.reserve("x00", gpu="A100-40GB", cpu_cores=8.0, mem_gib=32.0, timeout_s=2700)
    cd._push(vol, led.path, cd.LEDGER_PATH)
    calls_path.write_text(json.dumps({"fc-1": {"entry_id": e["id"], "what": "x00", "spawned_unix": 1000.0, "timeout_s": 2700}}))
    cd._push(vol, calls_path, cd.CALLS_PATH)
    monkeypatch.setattr(cd, "poll", lambda cid: {"status": "pending", "call_id": cid})
    assert cd.settle("fc-1")["status"] == "pending"
    monkeypatch.setattr(cd, "poll", lambda cid: {"status": "done", "result": {"exit_code": 0, "finished_unix": 1000.0 + 1800}})
    out = cd.settle("fc-1")
    assert out["settled"]["client_wall_s"] == 1800.0 and out["ledger"]["open_reservations_usd"] == 0
    assert out["ledger"]["spent_usd"] == pytest.approx(out["settled"]["rate_usd_per_h"] * 0.5, abs=1e-3)
    with pytest.raises(Exception, match="settled once"):
        cd.settle("fc-1")


def test_connector_settle_books_full_timeout_when_the_outcome_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import connector_driver as cd

    vol = _FakeVol()
    monkeypatch.setattr(cd, "_vol", lambda: vol)
    led, calls_path = cd._ledger(vol)
    e = led.reserve("prepare", gpu=None, cpu_cores=4.0, mem_gib=16.0, timeout_s=14400)
    cd._push(vol, led.path, cd.LEDGER_PATH)
    calls_path.write_text(json.dumps({"fc-2": {"entry_id": e["id"], "what": "prepare", "spawned_unix": 1.0, "timeout_s": 14400}}))
    cd._push(vol, calls_path, cd.CALLS_PATH)
    monkeypatch.setattr(cd, "poll", lambda cid: {"status": "unknown", "call_id": cid, "error": "ConnectionError: reset"})
    out = cd.settle("fc-2")
    assert out["settled"]["client_wall_s"] == 14400.0 and out["settled"]["outcome"].startswith("unknown_full_timeout")


def test_connector_mode_returns_only_file_names() -> None:
    assert 'if MODE == "connector":\n        return {str(p.relative_to(root)): ""' in SRC
