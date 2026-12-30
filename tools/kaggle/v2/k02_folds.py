"""K02 — Dataset Manifest & Fold Assignment (Kaggle CPU session, internet off is fine, NO accelerator).

1. Preconditions: K00 and K01 PASS (outputs attached), the K01 dataset found among the inputs, the fold
   pre-registration APPROVED by the owner (with the amendments A1–A3) and unchanged since approval.
2. Manifest integrity: DATASET_MANIFEST.json sha256 equals the value in the K01 report; a deterministic sample of
   files is re-hashed (all files were re-hashed in K01).
3. ``freeze_folds_v2.py``: one draw with the registered seed, post-draw checks, fold lists, dataset lock, frozen
   access policy, sealed fold-B statistics.
4. Usability: the trainer's lock check accepts fold_T/fold_A in their roles and refuses fold_B (exit 3).

Output: /kaggle/working/k02/{stage_report.json, stage_log.txt, folds/}. Exit 0 PASS, 10 FAIL, 20 BLOCKED.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_lib import Stage, find_input_dir, main_wrapper  # noqa: E402


def body(st: Stage) -> dict[str, Any]:
    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        st.block("K02 is a CPU stage: set Accelerator None")
    prev = st.require_previous()
    data = find_input_dir("DATASET_MANIFEST.json", stage="K01")
    if data is None:
        st.block("K01 dataset (bright_v2/DATASET_MANIFEST.json) not found among the inputs")
    sys.path.insert(0, str(st.repo / "src"))
    from dmgcd.io_utils import sha256_file
    from dmgcd.v2.prereg import check_approved, load_prereg

    try:
        approval = check_approved(load_prereg(st.repo / "configs" / "v2" / "fold_assignment_prereg.json"), root=st.repo)
    except Exception as exc:  # noqa: BLE001 - any refusal blocks the draw
        st.block(f"fold pre-registration not approved or changed: {exc}")
    st.check("prereg_approved_unchanged", True, approval)
    msha = sha256_file(data / "DATASET_MANIFEST.json")
    st.check("manifest_sha_matches_k01", msha == prev["K01"].get("manifest_sha256"), {"found": msha, "k01": prev["K01"].get("manifest_sha256")})
    man = json.loads((data / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    sample = random.Random(0).sample(man["files"], min(200, len(man["files"])))
    from dmgcd.v2.packed import sha256 as packed_sha256

    bad = [f["path"] for f in sample if packed_sha256(data, f["path"]) != f["sha256"]]  # loose file or K01 ZIP pack
    st.check("sample_files_rehashed", not bad, {"n": len(sample), "mismatch": bad[:10]})
    if st.verdict() != "PASS":
        st.block("integrity checks failed before the draw; no draw made")
    k01_report = Path(prev["K01"]["path"])
    folds = st.out / "folds"
    r = st.run("freeze_folds", [sys.executable, str(st.repo / "tools" / "research_v2" / "freeze_folds_v2.py"), "--data-root", str(data),
                                "--k01-report", str(k01_report), "--out", str(folds)], timeout_s=1800)
    if r is None or r.returncode != 0:
        return {}
    rep = json.loads((folds / "report.json").read_text(encoding="utf-8"))["details"]
    st.facts["folds"] = {k: rep[k] for k in ("T", "A", "B", "n_valid_partitions", "drawn_index", "folds_sha256", "dataset_lock_sha256",
                                              "folds_doc_sha256", "n_tiles", "post_draw_checks", "fold_B_sealed_stats_sha256")}
    st.facts["stats_TA"] = rep["stats_TA"]
    from dmgcd.errors import DataLeakError
    from dmgcd.v2.dataset_lock import verify_run_inputs

    lock = folds / "dataset_lock.json"
    ok = st.guard("lock_accepts_T_A", lambda: verify_run_inputs(lock, data_root=data, train_list=folds / "fold_T.txt",
                                                                 val_list=folds / "fold_A.txt", verify_files=16))
    st.check("lock_accepts_T_train_A_selection", ok is not None, ok)
    try:
        verify_run_inputs(lock, data_root=data, train_list=folds / "fold_B.txt", val_list=None, verify_files=0)
        st.check("lock_refuses_fold_B", False, "fold_B accepted as a training list")
    except DataLeakError as exc:
        st.check("lock_refuses_fold_B", True, str(exc)[:200])
    return {"dataset_lock_sha256": rep["dataset_lock_sha256"], "folds_sha256": rep["folds_sha256"], "manifest_sha256": msha}


if __name__ == "__main__":
    raise SystemExit(main_wrapper("K02", body))
