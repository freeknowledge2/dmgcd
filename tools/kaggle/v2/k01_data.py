"""K01 — Dataset Download & Integrity Verification (Kaggle CPU session, internet on, NO accelerator).

1. Preconditions: K00 PASS (its output attached as input), no GPU attached.
2. ``prepare_bright_v2.py --plan``: central directories of the pinned HF archives only; checks that all 11 R-core
   events are present, every R-core tile has pre/post/target, and the uncompressed R-core size fits the data budget
   (15 GB, CLAUDE.md) and the free space.
3. ``prepare_bright_v2.py --extract``: R-core members only (R-ext never read), original GeoTIFF bytes, per-triplet
   validation, ``DATASET_MANIFEST.json`` (sha256 of every file) and ``composition.csv`` (both stay on Kaggle), and
   ``DATASET_MANIFEST_REDACTED.json`` (no label statistics; the only manifest that is downloaded, AUD-04).
4. Integrity re-check: every file of the manifest re-hashed from disk; tile count equals the plan; zero problem tiles.

Output: /kaggle/working/k01/{stage_report.json, stage_log.txt, plan/, bright_v2/} — the private notebook output is the
persistent copy reused by K02, K03 and X00 as a kernel input (never published as a public dataset; see
KAGGLE_RUNBOOK_V2.md for the licence notes). Exit 0 PASS, 10 FAIL, 20 BLOCKED.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_lib import Stage, main_wrapper  # noqa: E402

BUDGET_GB = 15.0
# R-core is 17.8 GB unpacked (K01 run 6a7b2010..., 2026-12-30: BLOCKED by plan_fits_budget), more than the 15 GB data
# budget and the ~19.5 GB free in /kaggle/working. On Kaggle the layout folders are therefore stored as ZIP packs with
# the original member bytes (dmgcd.v2.packed); the manifest and every sha256 are the same as for loose files.
PACK = os.environ.get("DMGCD_BRIGHT_PACK", "zip")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def body(st: Stage) -> dict[str, Any]:
    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        st.block("K01 downloads and prepares data on CPU only: set Accelerator None")
    st.require_previous()
    tool = st.repo / "tools" / "research_v2" / "prepare_bright_v2.py"
    plan_dir, data = st.out / "plan", st.out / "bright_v2"
    work = Path(os.environ.get("DMGCD_BRIGHT_WORK", "/tmp/bright_work"))
    # DMGCD_BRIGHT_CONFIG / DMGCD_LOCAL_ZIP_DIR: an alternative data config or local archives (local dry runs, or
    # archives already present); on Kaggle neither is set and the pinned HF revision is streamed.
    src_args = ["--config", os.environ["DMGCD_BRIGHT_CONFIG"]] if os.environ.get("DMGCD_BRIGHT_CONFIG") else []
    src_args += ["--local-zip-dir", os.environ["DMGCD_LOCAL_ZIP_DIR"]] if os.environ.get("DMGCD_LOCAL_ZIP_DIR") else []
    st.facts["source_override"] = src_args or None
    p = st.run("plan", [sys.executable, str(tool), "--plan", *src_args, "--work-dir", str(work), "--out", str(plan_dir)], timeout_s=3600)
    if p is None or p.returncode != 0:
        st.block("plan failed (see logs/plan.txt); nothing was extracted")
    plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    st.facts["plan"] = {k: plan[k] for k in ("n_triplets_r_core", "bytes_uncompressed_r_core", "bytes_compressed_r_core",
                                             "workspace_needed_gb", "free_gb_out", "missing_r_core", "events_in_archives")}
    st.facts["licences"] = plan["licences"]
    st.check("plan_all_rcore_events", not plan["missing_r_core"], plan["missing_r_core"] or "11/11")
    st.check("plan_complete_triplets", not plan["incomplete_r_core"], plan["incomplete_r_core"][:20] or "all complete")
    gb = plan["bytes_uncompressed_r_core"] / 1e9
    stored_gb = plan["bytes_compressed_r_core"] * 1.15 / 1e9 if PACK == "zip" else gb
    need = plan["workspace_needed_gb_packed"] if PACK == "zip" else plan["workspace_needed_gb"]
    st.facts["pack"] = PACK
    st.check("plan_fits_budget", stored_gb <= BUDGET_GB, {"pack": PACK, "stored_gb_estimate": round(stored_gb, 3),
                                                          "uncompressed_gb": round(gb, 3), "budget_gb": BUDGET_GB})
    st.check("plan_fits_free_space", need <= plan["free_gb_out"], {"pack": PACK, "need_gb": need, "free_gb": plan["free_gb_out"]})
    if st.verdict() != "PASS":
        st.block("plan checks failed: the full extraction was not started (owner decision required)")
    e = st.run("extract", [sys.executable, str(tool), "--extract", *src_args, "--work-dir", str(work), "--budget-gb", str(BUDGET_GB),
                           "--pack", PACK, "--out", str(data)], timeout_s=6 * 3600)
    man_path = data / "DATASET_MANIFEST.json"
    if e is None or not man_path.is_file():
        st.check("manifest_written", False, "extraction did not produce DATASET_MANIFEST.json")
        return {}
    man = json.loads(man_path.read_text(encoding="utf-8"))
    msha = _sha256(man_path)
    v = man["validation"]
    st.check("tiles_equal_plan", man["totals"]["n_tiles"] == plan["n_triplets_r_core"],
             {"manifest": man["totals"]["n_tiles"], "plan": plan["n_triplets_r_core"]})
    st.check("no_problem_tiles", v["n_problem_tiles"] == 0, {"n": v["n_problem_tiles"], "examples": dict(list(v["problems"].items())[:5])})
    st.check("only_rcore_extracted", set(man["events"]) == set(plan["r_core_events_found"]) and not any(
        f["event"] not in man["events"] for f in man["files"]), sorted(man["events"]))
    from dmgcd.v2.packed import LAYOUT_DIRS, pack_path, sha256 as packed_sha256

    bad = [f["path"] for f in man["files"] if packed_sha256(data, f["path"]) != f["sha256"]]
    st.check("all_files_rehashed", not bad, {"n_files": len(man["files"]), "mismatch": bad[:10], "pack": PACK})
    stored = sum(p.stat().st_size for p in data.rglob("*.tif")) + sum(pack_path(data, d).stat().st_size for d in LAYOUT_DIRS
                                                                     if pack_path(data, d).is_file())
    st.check("stored_bytes_within_budget", stored / 1e9 <= BUDGET_GB, {"stored_gb": round(stored / 1e9, 3), "budget_gb": BUDGET_GB})
    st.check("no_cross_event_geo_overlap", not v["geo_overlapping_event_pairs"], v["geo_overlapping_event_pairs"], required=False)
    st.check("no_cross_event_near_duplicates", not v["cross_event_near_duplicates"], v["cross_event_near_duplicates"][:20], required=False)
    red = redacted_manifest(man, msha)
    red["pack"] = PACK
    st.facts["dataset"] = {k: red[k] for k in ("manifest_sha256", "n_tiles", "bytes", "events_n_tiles")}
    (st.out / "DATASET_MANIFEST_REDACTED.json").write_text(json.dumps(red, indent=1), encoding="utf-8")
    return {"manifest_sha256": msha, "data_dir": str(data)}


def redacted_manifest(man: dict, msha: str) -> dict:
    """The part of DATASET_MANIFEST.json that leaves Kaggle (AUD-04): sizes and hashes, no label statistics.

    Per-tile and per-event class pixel counts and component counts (and composition.csv) stay in the Kaggle dataset,
    where K02 needs them for the draw; downloading them locally, or reporting totals over all events, would let anyone
    with the K02 fold lists reconstruct fold-B label statistics before stage B. This is an agreed (procedural) access
    restriction, not a cryptographic protection: whoever controls the Kaggle account can open the full manifest.

    ``files_sha256`` (path -> sha256) lets another platform (Modal) prove that its own extraction is byte-identical to the
    one K01 validated. Per-file sizes are withheld: the compressed size of a mask tracks how much of it is labelled.
    """
    return {"schema": "dmgcd.dataset_manifest_redacted/1", "manifest_sha256": msha, "n_tiles": man["totals"]["n_tiles"],
            "bytes": man["totals"]["bytes"], "events_n_tiles": {k: man["events"][k]["n_tiles"] for k in sorted(man["events"])},
            "n_files": len(man["files"]), "files_sha256": {f["path"]: f["sha256"] for f in man["files"]},
            "withheld": ["tiles[*].px", "tiles[*].components", "events[*].px", "events[*].components", "files[*].bytes",
                         "composition.csv"]}


if __name__ == "__main__":
    raise SystemExit(main_wrapper("K01", body))
