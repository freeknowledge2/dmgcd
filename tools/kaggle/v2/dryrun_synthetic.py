"""CPU dress rehearsal of the whole Kaggle chain K01 -> K02 -> K03 -> X00 on synthetic BRIGHT-like archives.

Runs the real stage scripts with a simulated ``/kaggle/input`` (each stage's output directory becomes an input of
the next ones, exactly like attaching notebook outputs on Kaggle). It cannot replace the Kaggle runs: K00 needs the
internet (a PASS report is written as a stand-in and labelled so), the data are 64 px synthetic tiles, the dry-run
code copy uses a test fold rule (``min_components`` 1 instead of 50, approved only inside the copy) and a test
weights registry (random Swin-T file, prefix check off inside the copy), and X00 runs on CPU (its verdict is never PASS).

``python tools/kaggle/v2/dryrun_synthetic.py --work /tmp/dmgcd_dryrun``  -> prints the verdict of every stage and
writes ``dryrun_summary.json``. Exit 0 when K01, K02 and K03 PASS and X00 fails only on the GPU check.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _copy_repo(dst: Path) -> Path:
    code = dst / "dmgcd-code" / "dmgcd"
    shutil.copytree(ROOT, code, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pt", ".pytest_cache", "runs", "work"))
    # as written by kaggle_v2.ps1 -Action UploadCode from Windows PowerShell 5.1: UTF-8 WITH a BOM must still be read
    (code / "CODE_VERSION.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"commit": "dry-run", "dirty_worktree_not_uploaded": False}).encode())
    return code


def _planner_contract(summary_path: Path, code: Path) -> dict:
    """AUD-01 end to end: the x00_summary.json the X00 script actually wrote is accepted by the planner's own function
    (tools/research_v2/plan_steps_v2.plan). A ConfigMismatchError (CPU numbers too small for a plan) still proves the
    contract; a schema error or a missing key does not."""
    sys.path[:0] = [str(code / "tools" / "research_v2"), str(code / "src")]
    from plan_steps_v2 import plan

    from dmgcd.errors import ConfigMismatchError

    try:
        res = plan(json.loads(summary_path.read_text(encoding="utf-8")), {}, 3.5, 2.0)
        return {"verdict": "PASS", "plan": {m: v["max_steps"] for m, v in res["models"].items()}, "train_h_equal_G": res["train_h_equal_G"]}
    except ConfigMismatchError as exc:
        return {"verdict": "PASS", "plan": None, "infeasible_on_cpu_numbers": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any other failure is a broken producer-consumer contract
        return {"verdict": "FAIL", "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=Path("/tmp/dmgcd_dryrun"))
    ap.add_argument("--skip-x00", action="store_true")
    a = ap.parse_args()
    shutil.rmtree(a.work, ignore_errors=True)
    inp = a.work / "input"
    code = _copy_repo(inp)
    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from bright_synth import make_synth_bright
    from test_prepare_bright_v2 import _events

    import numpy as np

    def distinct_scenes(kind: str, raw_id: str, item: dict) -> None:
        # bright_synth draws every pre image as the same colour ramp (near-duplicates by design); real scenes differ
        if kind == "pre":
            rng = np.random.default_rng(zlib.crc32(raw_id.encode()))
            item["arr"] = rng.integers(0, 256, item["arr"].shape, dtype=np.uint8)

    sb = make_synth_bright(a.work / "synth", _events(), seed=11, mutate=distinct_scenes)
    # test rule inside the copy only: synthetic 64 px masks have few components
    pre = code / "configs" / "v2" / "fold_assignment_prereg.json"
    doc = json.loads(pre.read_text(encoding="utf-8"))
    doc["rule"]["min_components"] = 1
    pre.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(code / "src"), "DMGCD_REPO": str(code), "DMGCD_KAGGLE_INPUT": str(inp), "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, str(code / "tools" / "research_v2" / "approve_prereg.py"), "--approver", "DRY-RUN (test rule, not the owner)",
                    "--prereg", str(pre), "--out", str(a.work / "approve")], env=env, check=True, capture_output=True)
    reg = code / "configs" / "v2" / "weights_registry_v2.yaml"
    reg.write_text(reg.read_text(encoding="utf-8").replace('sha256_prefix: "704ceda3"', "sha256_prefix: null"), encoding="utf-8")
    k00 = inp / "k00-out" / "k00"
    k00.mkdir(parents=True)
    (k00 / "stage_report.json").write_text(json.dumps({
        "schema": "dmgcd.kaggle_stage_report/2", "stage": "K00", "verdict": "PASS", "run_id": "dryrun-k00-stand-in",
        "finished": "2000-01-01T00:00:00.000+00:00", "facts": {}, "code": {},
        "note": "DRY-RUN stand-in: K00 needs the internet and was not executed"}))
    import timm
    from torchvision.models import swin_t

    wdir = a.work / "weights"
    wdir.mkdir()
    torch.save(timm.create_model("resnet34", pretrained=False).state_dict(), wdir / "resnet34_a1_in1k.pth")
    torch.save(swin_t(weights=None).state_dict(), wdir / "swin_t-704ceda3.pth")
    from dmgcd.io_utils import sha256_file

    files = [{"model": "dual_r34_unet", "entry": "timm_resnet34_a1_in1k", "path": str(wdir / "resnet34_a1_in1k.pth")},
             {"model": "damageformer", "entry": "torchvision_swin_t_imagenet1k_v1", "path": str(wdir / "swin_t-704ceda3.pth")}]
    for f in files:
        f.update(sha256=sha256_file(Path(f["path"])), bytes=Path(f["path"]).stat().st_size, note="DRY-RUN random weights")
    (wdir / "weights_fetch.json").write_text(json.dumps({"files": files}))
    verdicts = {}
    stages = [("K01", "k01_data.py", {"DMGCD_BRIGHT_CONFIG": str(sb.config_path), "DMGCD_LOCAL_ZIP_DIR": str(sb.zip_dir),
                                      "DMGCD_BRIGHT_WORK": str(sb.work_dir)}),
              ("K02", "k02_folds.py", {}),
              ("K03", "k03_pipeline.py", {"DMGCD_WEIGHTS_FETCH_JSON": str(wdir / "weights_fetch.json"), "DMGCD_SMOKE_CROP": "64"})]
    if not a.skip_x00:
        stages.append(("X00", "x00_gpu.py", {"DMGCD_X00_DRYRUN_CPU": "1"}))
    for name, script, extra in stages:
        out = inp / f"{name.lower()}-out" / name.lower()
        if name == "X00":
            out = a.work / "x00"
        r = subprocess.run([sys.executable, str(code / "tools" / "kaggle" / "v2" / script)], env={**env, **extra, "DMGCD_STAGE_OUT": str(out)},
                           capture_output=True, text=True, timeout=7200)
        rep = json.loads((out / "stage_report.json").read_text(encoding="utf-8"))
        failed = [c["name"] for c in rep["checks"] if c["required"] and c["status"] != "PASS"]
        verdicts[name] = {"verdict": rep["verdict"], "exit": r.returncode, "failed_required": failed, "blocked": rep["blocked_reasons"],
                          "n_checks": rep["n_checks"]}
        print(name, json.dumps(verdicts[name]), flush=True)
        if name == "K02" and rep["verdict"] == "PASS":
            # kaggle_v2.ps1 -Action FreezeCommit: the frozen draw becomes part of the uploaded code ...
            frozen = code / "configs" / "v2" / "frozen"
            frozen.mkdir(parents=True, exist_ok=True)
            for n in ("folds_v2_frozen.json", "dataset_lock.json", "access_policy_frozen.json", "fold_T.txt", "fold_A.txt", "fold_B.txt"):
                shutil.copy(out / "folds" / n, frozen / n)
            # ... and a second K02 in a fresh session (empty output directory) must refuse to draw again
            again = a.work / "k02_redraw"
            r2 = subprocess.run([sys.executable, str(code / "tools" / "kaggle" / "v2" / script)],
                                env={**env, **extra, "DMGCD_STAGE_OUT": str(again)}, capture_output=True, text=True, timeout=3600)
            rep2 = json.loads((again / "stage_report.json").read_text(encoding="utf-8"))
            verdicts["K02_redraw_refused"] = {"verdict": "PASS" if rep2["verdict"] != "PASS" and not (again / "folds" / "dataset_lock.json").exists() else "FAIL",
                                              "k02_rerun_verdict": rep2["verdict"], "exit": r2.returncode}
            print("K02_redraw_refused", json.dumps(verdicts["K02_redraw_refused"]), flush=True)
        if name == "K03" and (inp / "k03-out" / "k03").is_dir():
            # the dry-run weights live outside the K03 output; mirror Kaggle, where X00 finds them next to K03's report
            shutil.copytree(wdir, inp / "k03-out" / "k03" / "weights", dirs_exist_ok=True)
    if "X00" in verdicts:
        verdicts["X00_summary_to_planner"] = _planner_contract(a.work / "x00" / "x00_summary.json", code)
        print("X00_summary_to_planner", json.dumps(verdicts["X00_summary_to_planner"]), flush=True)
    (a.work / "dryrun_summary.json").write_text(json.dumps(verdicts, indent=1))
    ok = all(verdicts[s]["verdict"] == "PASS" for s in ("K01", "K02", "K02_redraw_refused", "K03"))
    if "X00" in verdicts:
        ok = ok and set(verdicts["X00"]["failed_required"]) <= {"gpu_t4x2_present", "precision_lock", "precision_lock_fp16"}
        ok = ok and verdicts["X00_summary_to_planner"]["verdict"] == "PASS"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
