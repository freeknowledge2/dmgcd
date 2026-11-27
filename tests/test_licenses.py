"""License registry schema and track enforcement."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from dmgcd import licenses
from dmgcd.errors import DataIntegrityError, LicenseTrackError

RCORE = 11
REXT = 3


@pytest.fixture(scope="module")
def reg() -> licenses.Registry:
    return licenses.load_registry(Path(__file__).resolve().parents[1] / "configs" / "data_registry.yaml")


def _derived_registry(reg: licenses.Registry, tmp_path: Path) -> licenses.Registry:
    licenses.write_provenance(tmp_path / "run_a", ["bright:@rcore", "timm_imagenet_weights"], registry=reg, track="research")
    entry = licenses.derived_entry_from_provenance(tmp_path / "run_a" / "provenance.json", "derived:run_a")
    return reg.with_entries([entry])


CASES = [
    ("commercial", ["urbansarfloods"], {}, None),
    ("commercial", ["urbansarfloods", "timm_imagenet_weights"], {}, "commercial_ok=unknown"),
    ("commercial", ["bright:la_palma-volcano"], {}, "commercial_candidate"),
    ("commercial", ["nieistniejace"], {}, "unknown id"),
    ("research", ["bright:@rcore", "timm_imagenet_weights"], {}, None),
    ("research", ["bright:ukraine-conflict"], {}, "allow_restricted_training"),
    ("research", ["bright:ukraine-conflict"], {"allow_restricted_eval": True, "purpose": "eval"}, None),
    ("commercial", ["urbansarfloods"], {"purpose": "package"}, "gt_provenance=pending"),
    ("commercial", ["derived:run_a"], {}, "bright"),
]


@pytest.mark.parametrize("track,sources,flags,error", CASES)
def test_validate_track_table(track: str, sources: list[str], flags: dict, error: str | None, reg: licenses.Registry, tmp_path: Path) -> None:
    registry = _derived_registry(reg, tmp_path) if any(s.startswith("derived:") for s in sources) else reg
    if error is None:
        licenses.validate_track(track, sources, registry, **flags)
        return
    with pytest.raises(LicenseTrackError) as ei:
        licenses.validate_track(track, sources, registry, **flags)
    assert ei.value.exit_code == 4
    assert error in str(ei.value)


def test_restricted_training_flag(reg: licenses.Registry) -> None:
    licenses.validate_track("research", ["bright:@rext"], reg, allow_restricted_training=True, purpose="train")
    with pytest.raises(LicenseTrackError):
        licenses.validate_track("research", ["bright:@rext"], reg, allow_restricted_eval=True, purpose="train")
    with pytest.raises(LicenseTrackError, match="cannot be packaged"):
        licenses.validate_track("research", ["bright:@rext"], reg, allow_restricted_training=True, purpose="package")


def test_groups_and_wildcard(reg: licenses.Registry) -> None:
    core = licenses.resolve_sources(["bright:@rcore"], reg)
    assert len([e for e in core if e.kind == "dataset_event"]) == RCORE
    assert any(e.id == "bright" for e in core)  # parent appended
    ext = licenses.resolve_sources(["bright:@rext"], reg)
    assert {e.id for e in ext if e.kind == "dataset_event"} == {"bright:ukraine-conflict", "bright:mexico-hurricane", "bright:myanmar-hurricane"}
    allev = licenses.resolve_sources(["bright:*"], reg)
    assert len([e for e in allev if e.kind == "dataset_event"]) == RCORE + REXT
    with pytest.raises(LicenseTrackError):
        licenses.resolve_sources(["nope"], reg)


def test_commercial_bright_lists_all_events(reg: licenses.Registry) -> None:
    with pytest.raises(LicenseTrackError) as ei:
        licenses.validate_track("commercial", ["bright:@rcore"], reg)
    failed = {f[0] for f in ei.value.context["failures"]}
    assert len(failed - {"bright"}) == RCORE and "bright" in failed


def test_registry_entries_match_spec(reg: licenses.Registry) -> None:
    e = reg.get("bright")
    assert e.commercial_ok is False and e.research_ok is True and len(e.license_ids) == 3
    assert reg.get("bright:hawaii-wildfire").commercial_ok == "unknown"
    lp = reg.get("bright:la_palma-volcano")
    assert lp.commercial_ok is False and lp.commercial_candidate is True
    for ev in ("ukraine-conflict", "mexico-hurricane", "myanmar-hurricane"):
        assert reg.get(f"bright:{ev}").research_ok == "restricted"
    assert reg.get("urbansarfloods").gt_provenance == "pending"
    assert reg.get("bright_benchmark_code").commercial_ok is True
    assert reg.get("changemamba_code").commercial_ok == "unknown"
    assert all(e.parents == ("bright",) for e in reg.entries.values() if e.kind == "dataset_event")


def test_license_file_detection(tmp_path: Path) -> None:
    assert licenses.detect_license_file(tmp_path / "missing") == ["UNKNOWN"]
    p = tmp_path / "LICENSE"
    p.write_text("                                 Apache License\n                           Version 2.0, January 2004\n", encoding="utf-8")
    assert licenses.detect_license_file(p) == ["Apache-2.0"]
    p.write_text("MIT License\n\nPermission is hereby granted, free of charge", encoding="utf-8")
    assert licenses.detect_license_file(p) == ["MIT"]


def test_normalize_license_ids() -> None:
    text = "license: cc-by-sa-4.0 ... following CC-BY-NC-4.0 license ... IGN following CC-BY 4.0 license"
    assert licenses.normalize_license_ids([text]) == {"CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-4.0"}


def _write_reg(tmp_path: Path, entries: list[dict]) -> Path:
    p = tmp_path / "reg.yaml"
    p.write_text(yaml.safe_dump({"entries": entries}), encoding="utf-8")
    return p


def _entry(eid: str, **kw: object) -> dict:
    base = {"id": eid, "kind": "dataset", "license_ids": ["X"], "commercial_ok": True, "research_ok": True, "evidence": [], "parents": []}
    base.update(kw)
    return base


def test_duplicate_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError, match="duplicate"):
        licenses.load_registry(_write_reg(tmp_path, [_entry("a"), _entry("a")]))


def test_unknown_parent_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError, match="unknown parent"):
        licenses.load_registry(_write_reg(tmp_path, [_entry("a", parents=["ghost"])]))


def test_schema_violations(tmp_path: Path) -> None:
    with pytest.raises(DataIntegrityError, match="commercial_ok"):
        licenses.load_registry(_write_reg(tmp_path, [_entry("a", commercial_ok="maybe")]))
    with pytest.raises(DataIntegrityError, match="unknown keys"):
        licenses.load_registry(_write_reg(tmp_path, [_entry("a", colour="red")]))
    bad_ev = [{"url": "https://x", "quote": "q", "retrieved": None, "sha256_local": None}]
    with pytest.raises(DataIntegrityError, match="DO WERYFIKACJI"):
        licenses.load_registry(_write_reg(tmp_path, [_entry("a", evidence=bad_ev)]))


def test_provenance_and_derived(reg: licenses.Registry, tmp_path: Path) -> None:
    p = licenses.write_provenance(tmp_path / "r", ["urbansarfloods"], registry=reg, track="commercial")
    prov = json.loads(p.read_text(encoding="utf-8"))
    assert prov["commercial_ok"] is True and prov["parents"] == ["urbansarfloods"]
    assert prov["gt_provenance_pending"] == ["urbansarfloods"]
    d = licenses.derived_entry_from_provenance(p, "derived:usf")
    assert d.kind == "derived" and d.commercial_ok is True and d.gt_provenance == "pending"
    reg2 = reg.with_entries([d])
    licenses.validate_track("commercial", ["derived:usf"], reg2)
    with pytest.raises(LicenseTrackError):
        licenses.validate_track("commercial", ["derived:usf"], reg2, purpose="package")
    p2 = licenses.write_provenance(tmp_path / "r2", ["bright:@rcore", "timm_imagenet_weights"], registry=reg)
    assert json.loads(p2.read_text(encoding="utf-8"))["commercial_ok"] is False


def test_render_markdown(reg: licenses.Registry) -> None:
    md = licenses.render_markdown(reg)
    for needle in ("## Datasety", "## Zdarzenia BRIGHT", "## Wagi", "## Kod", "## Tor research", "## Tor commercial", licenses.DISCLAIMER):
        assert needle in md
    assert md == licenses.render_markdown(reg)  # deterministic


def test_cli_check_exit_codes(tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    ok = subprocess.run(
        [python, "-m", "dmgcd.licenses", "--report-dir", str(tmp_path), "check", "--track", "commercial", "--sources", "urbansarfloods"],
        env=subprocess_env, capture_output=True, text=True, timeout=120,
    )
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run(
        [python, "-m", "dmgcd.licenses", "--report-dir", str(tmp_path), "check", "--track", "commercial", "--sources", "bright:@rcore"],
        env=subprocess_env, capture_output=True, text=True, timeout=120,
    )
    assert bad.returncode == 4
    listed = [ln for ln in bad.stdout.splitlines() if ln.startswith("  - ")]
    assert len(listed) == RCORE + 1  # 11 events + parent `bright`


@pytest.mark.network
def test_check_upstream(reg: licenses.Registry, tmp_path: Path) -> None:
    res = licenses.check_upstream(reg, evidence_dir=tmp_path)
    assert res["status"] in ("OK", "UPSTREAM_CHANGED")
    assert Path(res["file"]).is_file() and len(res["sha256"]) == 64
