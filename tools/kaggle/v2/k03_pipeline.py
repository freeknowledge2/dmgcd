"""K03 — Model & Training Pipeline Validation (Kaggle CPU session, internet on for the weights, NO accelerator).

1. Preconditions: K00, K01, K02 PASS (outputs attached), K01 dataset and K02 folds found among the inputs, and the K02
   outputs identical to the copy committed in ``configs/v2/frozen/`` of the uploaded code (runbook step after K02).
2. ``fetch_weights.py``: timm ResNet-34 (M1) and torchvision Swin-T IMAGENET1K_V1 (M2) into the stage output,
   registry-checked; both load into the encoders (every encoder tensor initialised, sha256 pinned).
3. CPU test suite of the v2 code (models, trainer, evaluation, data preparation, fold freeze; not slow).
4. Real data, each of B-REDUCED / M1 / M2 on CPU through ``python -m dmgcd.v2.train``: frozen dataset lock, frozen
   access policy, fold_T train list, crop 256, global batch 2, 2 optimizer steps with a real SIGINT after step 1 and
   ``--resume auto``; parameter counts, run manifest and provenance written.
5. Evaluation CLI on 4 fold-A tiles with the M1 smoke checkpoint (counts only), and the refusals: training on fold_B
   (exit 3) and evaluating split fold_B in phase campaign1 (exit 3).

These are functional checks on CPU in FP32; they say nothing about GPU speed or model quality.
Output: /kaggle/working/k03/{stage_report.json, stage_log.txt, weights/, smoke/}. Exit 0 PASS, 10 FAIL, 20 BLOCKED.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_lib import Stage, check_frozen_committed, find_input_dir, main_wrapper, sha256_file  # noqa: E402

MODELS = ("bright_unet", "dual_r34_unet", "damageformer")


CAMPAIGN = {"bright_unet": "X01_b_reduced.yaml", "dual_r34_unet": "X02_m1.yaml", "damageformer": "X03_m2.yaml"}


def smoke_config(repo: Path, model: str, data: Path, folds: Path, weights: dict[str, Any], out: Path, **over: Any) -> Path:
    """The campaign config of ``model`` (configs/v2/campaign1) with CPU smoke length, crop and batch."""
    cfg: dict[str, Any] = yaml.safe_load((repo / "configs" / "v2" / "campaign1" / CAMPAIGN[model]).read_text(encoding="utf-8"))
    cfg.update({"experiment_id": f"K03-smoke-{model}", "data_root": str(data), "train_list": str(folds / "fold_T.txt"), "val_list": None,
                "dataset_lock": str(folds / "dataset_lock.json"), "access_policy": str(folds / "access_policy_frozen.json"),
                "crop": int(os.environ.get("DMGCD_SMOKE_CROP", "256")), "global_batch": 2, "max_steps": 2, "eval_every_steps": 0,
                "verify_files": 32, "log_every_steps": 1,
                # pinned like the frozen campaign configs: the trainer refuses a lock / policy whose content differs
                "dataset_lock_sha256": sha256_file(folds / "dataset_lock.json"),
                "access_policy_sha256": sha256_file(folds / "access_policy_frozen.json")})
    w = weights.get(model)
    if w:
        cfg.update(encoder_weights=w["path"], encoder_weights_sha256=w["sha256"])
    cfg.update(over)
    path = out / f"smoke_{cfg['experiment_id']}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def body(st: Stage) -> dict[str, Any]:
    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        st.block("K03 is a CPU stage: set Accelerator None")
    st.require_previous()
    data = find_input_dir("DATASET_MANIFEST.json", stage="K01")
    lock = find_input_dir("dataset_lock.json", stage="K02")
    if data is None or lock is None:
        st.block("K01 dataset or K02 folds not found among the inputs")
    folds = lock
    check_frozen_committed(st, folds)
    py = sys.executable
    wdir = st.out / "weights"
    provided = os.environ.get("DMGCD_WEIGHTS_FETCH_JSON")  # reuse weights fetched earlier (recorded, not re-downloaded)
    if provided:
        fetch_json = Path(provided)
        st.facts["weights_provided_not_fetched"] = provided
    else:
        st.run("fetch_weights", [py, "tools/research_v2/fetch_weights.py", "--out", str(wdir)], timeout_s=1800)
        fetch_json = wdir / "weights_fetch.json"
    weights: dict[str, Any] = {}
    if fetch_json.is_file():
        weights = {r["model"]: r for r in json.loads(fetch_json.read_text(encoding="utf-8"))["files"]}
    st.check("weights_fetched", set(weights) == {"dual_r34_unet", "damageformer"}, {k: v["sha256"] for k, v in weights.items()})
    sys.path.insert(0, str(st.repo / "src"))
    from dmgcd.v2.models import build_model, count_parameters

    params: dict[str, Any] = {}
    for m in MODELS:
        def _load(m: str = m) -> dict[str, Any]:
            w = weights.get(m, {})
            net = build_model({"model": m, "encoder_weights": w.get("path"), "encoder_weights_sha256": w.get("sha256")})
            return {**count_parameters(net), "weights_info": getattr(net, "weights_info", [])}
        res = st.guard(f"build_{m}", _load)
        if res is not None:
            params[m] = res
            st.check(f"build_with_weights_{m}", True, {"total": res["total"], "trainable": res["trainable"],
                                                        "encoders_loaded": len(res["weights_info"])})
    st.facts["parameters"] = {m: {k: v for k, v in r.items() if k != "weights_info"} for m, r in params.items()}
    st.run("cpu_tests_v2", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not slow and not network",
                            "tests/test_models_v2.py", "tests/test_train_v2.py", "tests/test_eval_v2.py", "tests/test_budget_bench_v2.py",
                            "tests/test_prepare_bright_v2.py", "tests/test_freeze_folds_v2.py"], timeout_s=3600, env={"OMP_NUM_THREADS": "4"})
    smoke = st.out / "smoke"
    smoke.mkdir(exist_ok=True)
    access_log = smoke / "access_log.jsonl"
    for m in MODELS:
        cfg = smoke_config(st.repo, m, data, folds, weights, smoke)
        run_dir = smoke / f"run_{m}"
        base = [py, "-m", "dmgcd.v2.train", "--config", str(cfg), "--run-dir", str(run_dir), "--device", "cpu", "--num-workers", "2",
                "--access-log", str(access_log)]
        st.run(f"train_{m}_interrupt", [*base, "--debug-signal-at-step", "1"], timeout_s=2400)
        st.run(f"train_{m}_resume", [*base, "--resume", "auto"], timeout_s=2400)
        summ = run_dir / "train_summary.json"
        ok = summ.is_file() and json.loads(summ.read_text(encoding="utf-8"))["step"] == 2
        bl = [json.loads(x) for x in (run_dir / "budget_log.jsonl").read_text(encoding="utf-8").splitlines()] if (run_dir / "budget_log.jsonl").is_file() else []
        st.check(f"smoke_{m}_resumed_to_step_2", ok and sum(r.get("event") == "session_start" for r in bl) == 2,
                 {"sessions": sum(r.get("event") == "session_start" for r in bl)})
        man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")) if (run_dir / "run_manifest.json").is_file() else {}
        st.check(f"smoke_{m}_manifest", man.get("dataset_lock", {}).get("train_list", {}).get("name") == "fold_T",
                 {"parameters": man.get("parameters"), "encoder_weights": (man.get("encoder_weights") or {}).get("entry")})
        for p in run_dir.glob("*.pt"):
            if m != "dual_r34_unet":
                p.unlink()  # keep the output light; the M1 checkpoint is reused by the evaluation check below
    sub = smoke / "fold_A_4tiles.txt"
    sub.write_text("\n".join((folds / "fold_A.txt").read_text(encoding="utf-8").split()[:4]) + "\n", encoding="utf-8")
    def eval_cmd(split_list: Path, split_name: str, out: Path) -> list[str]:
        return [py, "-m", "dmgcd.v2.evaluate", "--checkpoint", str(smoke / "run_dual_r34_unet" / "last.pt"), "--data-root", str(data),
                "--split-list", str(split_list), "--split-name", split_name, "--purpose", "monitoring",
                "--policy", str(folds / "access_policy_frozen.json"), "--phase", "campaign1", "--access-log", str(access_log),
                "--min-components", "1", "--batch-size", "1", "--num-workers", "0", "--device", "cpu", "--out", str(out)]

    st.run("eval_fold_A_subset", eval_cmd(sub, "fold_A", smoke / "eval_fold_A_4tiles"), timeout_s=1800)
    st.run("refuse_eval_fold_B", eval_cmd(folds / "fold_B.txt", "fold_B", smoke / "eval_fold_B"), timeout_s=600, expect=(3,))
    st.run("refuse_fold_B_tiles_named_fold_A", eval_cmd(folds / "fold_B.txt", "fold_A", smoke / "eval_B_as_A"), timeout_s=600, expect=(3,))
    cfg_b = smoke_config(st.repo, "bright_unet", data, folds, weights, smoke, train_list=str(folds / "fold_B.txt"), experiment_id="K03-refuse-B")
    st.run("refuse_train_fold_B", [py, "-m", "dmgcd.v2.train", "--config", str(cfg_b), "--run-dir", str(smoke / "run_refuse_B"),
                                   "--device", "cpu", "--num-workers", "0", "--access-log", str(access_log)], timeout_s=600, expect=(3,))
    for p in smoke.rglob("*.pt"):
        p.unlink()
    return {"weights": {k: {"sha256": v["sha256"], "path": v["path"], "bytes": v["bytes"]} for k, v in weights.items()}}


if __name__ == "__main__":
    raise SystemExit(main_wrapper("K03", body))
