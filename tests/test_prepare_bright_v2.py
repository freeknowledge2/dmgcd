"""CPU test of tools/research_v2/prepare_bright_v2.py on synthetic BRIGHT archives with the R-core event names."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from bright_synth import EventSpec, make_synth_bright
from dmgcd.folds_v2 import R_CORE, read_composition

ROOT = Path(__file__).resolve().parents[1]
HAZ = {"bata-explosion": "explosion", "beirut-explosion": "explosion", "congo-volcano": "volcano",
       "haiti-earthquake": "earthquake", "hawaii-wildfire": "wildfire", "la_palma-volcano": "volcano",
       "libya-flood": "flood", "marshall-wildfire": "wildfire", "morocco-earthquake": "earthquake",
       "noto-earthquake": "earthquake", "turkey-earthquake": "earthquake"}


def _events() -> dict[str, EventSpec]:
    ev = {e: EventSpec(HAZ[e], 2, 1, origin=(400000.0 + 20000.0 * i, 5000000.0)) for i, e in enumerate(R_CORE)}
    ev["ukraine-conflict"] = EventSpec("conflict", 2, 1, origin=(900000.0, 5000000.0))
    return ev


def _run(sb_cfg: Path, out: Path, *mode: str, zip_dir: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1"}
    cmd = [sys.executable, str(ROOT / "tools" / "research_v2" / "prepare_bright_v2.py"), *mode, "--config", str(sb_cfg),
           "--local-zip-dir", str(zip_dir), "--work-dir", str(sb_cfg.parent / "work"), "--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, cwd=ROOT)


def test_plan_and_extract_rcore_only(tmp_path: Path) -> None:
    sb = make_synth_bright(tmp_path / "src", _events(), seed=1)
    p = _run(sb.config_path, tmp_path / "plan", "--plan", zip_dir=sb.zip_dir)
    assert p.returncode == 0, p.stderr[-3000:]
    plan = json.loads((tmp_path / "plan" / "plan.json").read_text())
    assert plan["n_triplets_r_core"] == 22 and plan["missing_r_core"] == [] and "ukraine-conflict" in plan["events_in_archives"]
    assert plan["licences"]["turkey-earthquake"]["research_ok"] in (True, "restricted")
    out = tmp_path / "bright_v2"
    r = _run(sb.config_path, out, "--extract", zip_dir=sb.zip_dir)
    assert r.returncode == 0, r.stderr[-3000:]
    assert not list(out.rglob("ukraine-conflict*")), "R-ext members must never be extracted"
    man = json.loads((out / "DATASET_MANIFEST.json").read_text())
    assert man["totals"]["n_tiles"] == 22 and man["totals"]["n_files"] == 66
    assert man["validation"]["n_problem_tiles"] == 0 and man["validation"]["geo_overlapping_event_pairs"] == []
    assert man["source"]["excluded_events_never_read"] == ["ukraine-conflict"]
    comp = read_composition(out / "composition.csv")
    assert [e.event for e in comp] == sorted(R_CORE) and all(e.n_tiles == 2 for e in comp)
    # deterministic: a second extraction gives byte-identical manifest
    r2 = _run(sb.config_path, tmp_path / "again", "--extract", zip_dir=sb.zip_dir)
    assert r2.returncode == 0, r2.stderr[-3000:]
    assert (tmp_path / "again" / "DATASET_MANIFEST.json").read_bytes() == (out / "DATASET_MANIFEST.json").read_bytes()


def test_invalid_mask_and_misaligned_post_fail(tmp_path: Path) -> None:
    def mutate(kind: str, raw_id: str, item: dict) -> None:  # noqa: ANN001 - synth hook
        if raw_id == "libya-flood_00000001" and kind == "target":
            item["arr"] = item["arr"].copy()
            item["arr"][0, 0, 0] = 7
        if raw_id == "haiti-earthquake_00000002" and kind == "post":
            t = list(item["transform"])
            t[2] += 5 * t[0]  # shifted by 5 px
            item["transform"] = tuple(t)

    sb = make_synth_bright(tmp_path / "src", _events(), seed=2, mutate=mutate)
    r = _run(sb.config_path, tmp_path / "out", "--extract", zip_dir=sb.zip_dir)
    assert r.returncode == 3, r.stderr[-3000:]
    probs = json.loads((tmp_path / "out" / "DATASET_MANIFEST.json").read_text())["validation"]["problems"]
    assert set(probs) == {"libya-flood_00000001", "haiti-earthquake_00000002"}


def test_missing_rcore_event_fails(tmp_path: Path) -> None:
    ev = _events()
    del ev["congo-volcano"]
    sb = make_synth_bright(tmp_path / "src", ev, seed=3, config_overrides={"event_types": {**{e: s.etype for e, s in ev.items()}, "congo-volcano": "volcano"}})
    r = _run(sb.config_path, tmp_path / "out", "--extract", zip_dir=sb.zip_dir)
    assert r.returncode == 3, r.stderr[-3000:]
