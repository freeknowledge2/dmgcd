"""X00 — GPU Validation & Performance Benchmark (Kaggle GPU T4 x2, hard quota limit 2 h).

Not a campaign run and not a quality experiment: no model is compared on quality, fold B and ood_ext are never read
(the frozen dataset lock and access policy refuse them), smoke-run validation numbers are not reported.

Time limit. The owner's budget is ``DMGCD_X00_QUOTA_H`` = 2.0 quota hours including failed runs. Until Kaggle's
billing of the two-GPU machine is measured (``kaggle quota`` before/after, see the runbook), the session is assumed to
consume quota at ``DMGCD_X00_BILLING_MULT`` = 2.0 quota hours per wall hour, so the wall limit is 1.0 h. The runbook
pushes the kernel with ``kaggle kernels push -t <wall limit in s>`` (hard server-side stop); this script also keeps an
internal deadline (wall limit minus a start-up reserve and a reporting reserve) and skips the remaining steps when a
step cannot finish before it, so the report is always written.

Steps (priority order): environment (2 GPUs, sm_75, CUDA / NCCL / cuDNN versions, precision lock); per model the
largest micro-batch that fits at crop 640 (1 GPU, 8 per rank, OOM -> 4 -> 2 -> 1; DamageFormer then with gradient
checkpointing), then the same configuration under DDP on 2 GPUs (global batch 16, SyncBN, NCCL) -> samples/s, step time
p50/p90, peak allocated / reserved VRAM, warm-up separated, DDP efficiency; data-loader benchmark on fold_T (1024 GeoTIFF
decode + crop 640, workers 0/2/3/4); end-to-end smoke training of each model on fold_T with the real loader under
torchrun (2 GPUs): a real SIGINT at the middle step, ``--resume auto``, one validation pass on a fixed 64-tile fold_A
subset (time per tile only),
periodic checkpoints (save time), GradScaler state, data-wait fraction; GPU utilisation sampled by nvidia-smi; DDP
evaluation equal to single-GPU evaluation on 32 fold_A tiles (per-tile counts identical).

``DMGCD_X00_DRYRUN_CPU=1`` runs the same orchestration on CPU (gloo, tiny crop / steps) to test the script itself;
its verdict is never PASS (``gpu_t4x2_present`` fails).
Output: /kaggle/working/x00/{stage_report.json, stage_log.txt, x00_summary.json, bench/, smoke/, eval/, gpu_util.csv}.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from dmgcd.errors import ConfigMismatchError, DataIntegrityError
from dmgcd.v2.x00_schema import SCHEMA, equal_compute_plan, smoke_record, validate_summary

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_lib import Stage, check_frozen_committed, find_input_dir, main_wrapper, sha256_file  # noqa: E402

MODELS = {"bright_unet": "X01_b_reduced.yaml", "dual_r34_unet": "X02_m1.yaml", "damageformer": "X03_m2.yaml"}
BENCH_NAME = {"bright_unet": "v2_bright_unet", "dual_r34_unet": "dual_r34_unet", "damageformer": "damageformer"}
DRY = os.environ.get("DMGCD_X00_DRYRUN_CPU") == "1"
# Hardware profile (amendment A5): Kaggle 2x T4 under DDP, or one Modal A100-40GB holding the global batch 16 alone.
PROFILES = {"kaggle_t4x2": {"world": 2, "per_rank": 8, "billing": "2.0"},
            "modal_a100_40gb": {"world": 1, "per_rank": 16, "billing": "1.0"}}
PROFILE = os.environ.get("DMGCD_X00_PROFILE", "kaggle_t4x2")
if PROFILE not in PROFILES:
    raise SystemExit(f"DMGCD_X00_PROFILE={PROFILE!r}; expected one of {sorted(PROFILES)}")
WORLD = PROFILES[PROFILE]["world"]
QUOTA_H = float(os.environ.get("DMGCD_X00_QUOTA_H", "2.0"))
BILLING = float(os.environ.get("DMGCD_X00_BILLING_MULT", PROFILES[PROFILE]["billing"]))
# The wall limit embedded in the notebook by make_kernels_v2.py (= the -t of the push, from kaggle_v2.ps1) wins over
# the quota / billing default, so the internal deadline always matches the server-side hard stop.
WALL_S = float(os.environ.get("DMGCD_X00_WALL_S") or QUOTA_H * 3600.0 / BILLING)
STARTUP_RESERVE_S = float(os.environ.get("DMGCD_X00_STARTUP_RESERVE_S", "300"))   # container start + setup cell
REPORT_RESERVE_S = 240.0
CROP = 64 if DRY else 640
PER_RANK = 2 if DRY else PROFILES[PROFILE]["per_rank"]
SMOKE_STEPS = 4 if DRY else 40
WARMUP, ITERS = (1, 2) if DRY else (5, 15)
SMOKE_VAL_TILES = 4 if DRY else 64  # validation time is measured on a fixed fold-A subset and reported per tile
# Step estimates used by the internal deadline (s, incl. process start, model build, cuDNN autotuning). Sum for a full
# run: 3 x (150 + 180) + 240 + 300 + 300 + 420 + 180 = 2430 s against a deadline of 3600 - 300 - 240 = 3060 s.
EST = {"bench_1gpu": 150, "bench_ddp": 180, "loader": 240, "smoke": {"bright_unet": 300, "dual_r34_unet": 300, "damageformer": 420},
       "eval_parity": 180}


def _est_total() -> int:
    """Sum of the step estimates for a full run (first micro-batch fits for every model)."""
    return len(MODELS) * (EST["bench_1gpu"] + EST["bench_ddp"]) + EST["loader"] + sum(EST["smoke"].values()) + EST["eval_parity"]


class GpuSampler(threading.Thread):
    """nvidia-smi every ``period`` s -> CSV rows (time, phase, gpu, util %, memory used MiB)."""

    def __init__(self, path: Path, period: float = 5.0) -> None:
        super().__init__(daemon=True)
        self.path, self.period, self.phase = path, period, "idle"
        self._stop = threading.Event()
        self.exe = shutil.which("nvidia-smi")

    def run(self) -> None:
        if self.exe is None:
            return
        with self.path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "phase", "gpu", "util_pct", "mem_used_mib"])
            t0 = time.time()
            while not self._stop.is_set():
                r = subprocess.run([self.exe, "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20, check=False)
                for line in r.stdout.strip().splitlines():
                    i, u, m = (x.strip() for x in line.split(","))
                    w.writerow([round(time.time() - t0, 1), self.phase, i, u, m])
                fh.flush()
                self._stop.wait(self.period)

    def stop(self) -> None:
        self._stop.set()


def util_by_phase(path: Path) -> dict[str, Any]:
    """Mean / p50 GPU utilisation and max memory per phase from the sampler CSV."""
    if not path.is_file():
        return {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out: dict[str, Any] = {}
    for ph in sorted({r["phase"] for r in rows}):
        u = sorted(float(r["util_pct"]) for r in rows if r["phase"] == ph)
        m = [float(r["mem_used_mib"]) for r in rows if r["phase"] == ph]
        out[ph] = {"samples": len(u), "util_mean": round(sum(u) / len(u), 1), "util_p50": u[len(u) // 2], "mem_max_mib": max(m)}
    return out


class X00:
    """State of one X00 session."""

    def __init__(self, st: Stage) -> None:
        self.st = st
        self.deadline = WALL_S - STARTUP_RESERVE_S - REPORT_RESERVE_S
        self.py = sys.executable
        self.device = "cpu" if DRY else "cuda"
        self.results: dict[str, Any] = {m: {} for m in MODELS}

    def remaining(self) -> float:
        return self.deadline - self.st.elapsed_s()

    def can(self, name: str, need_s: float, *, required: bool = True) -> bool:
        """True if ``need_s`` fits before the deadline; otherwise the step is recorded as skipped."""
        if self.remaining() >= need_s:
            return True
        self.st.skip(name, f"budget: needs ~{need_s:.0f} s, {self.remaining():.0f} s left before the internal deadline", required=required)
        return False

    def torchrun(self, nproc: int, args: list[str]) -> list[str]:
        if nproc == 1:
            return [self.py, *args]
        return [self.py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(nproc), *args]

    # ------------------------------------------------------------ steps
    def env(self) -> None:
        import torch

        st = self.st
        n = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        caps = [torch.cuda.get_device_capability(i) for i in range(n)]
        st.facts["gpu"] = {"count": n, "names": names, "capability": caps, "torch": torch.__version__, "cuda": torch.version.cuda,
                           "cudnn": torch.backends.cudnn.version() if n else None,
                           "nccl": ".".join(map(str, torch.cuda.nccl.version())) if n else None}
        smi = shutil.which("nvidia-smi")
        if smi:
            r = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current", "--format=csv"],
                               capture_output=True, text=True, check=False)
            st.facts["nvidia_smi"] = r.stdout.strip()
        st.facts["gpu"]["profile"] = PROFILE
        if PROFILE == "kaggle_t4x2":
            st.check("gpu_t4x2_present", n == 2 and all("T4" in x for x in names) and all(c == (7, 5) for c in caps),
                     {"names": names, "capability": caps})
        else:
            mem_gib = [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(n)]
            st.check("gpu_a100_40gb_present", n == 1 and "A100" in names[0] and caps[0] == (8, 0) and mem_gib[0] < 45,
                     {"names": names, "capability": caps, "memory_gib": mem_gib})
        if not DRY and n == 0:
            st.block("no GPU attached: " + ("set Accelerator GPU T4 x2" if PROFILE == "kaggle_t4x2" else "the Modal function needs gpu=A100-40GB"))
        if n:
            sys.path.insert(0, str(st.repo / "src"))
            from dmgcd.precision import load_precision_lock

            lock = st.guard("precision_lock", lambda: load_precision_lock(require=True))
            st.check("precision_lock_fp16", lock is not None, str(lock)[:300])

    def bench(self, model: str) -> None:
        """Largest fitting micro-batch on 1 GPU, then DDP with it."""
        st, out = self.st, self.st.out / "bench"
        candidates: list[tuple[int, bool]] = [(PER_RANK, False), (PER_RANK // 2, False), (max(1, PER_RANK // 4), False)]
        candidates += [(max(1, PER_RANK // 4), True), (1, True)] if model == "damageformer" else [(1, False)]
        chosen = None
        for micro, gc in dict.fromkeys(candidates):
            if not self.can(f"bench_1gpu_{model}_mb{micro}{'_gc' if gc else ''}", EST["bench_1gpu"]):
                return
            args = ["tools/research_v2/microbench_t4.py", "--model", BENCH_NAME[model], "--crop", str(CROP), "--batch", str(PER_RANK),
                    "--micro-batch", str(micro), "--iters", str(ITERS), "--warmup", str(WARMUP), "--device", self.device, "--out", str(out)]
            args += ["--grad-checkpoint"] if gc else []
            p = st.run(f"bench_1gpu_{model}_mb{micro}{'_gc' if gc else ''}", self.torchrun(1, args), timeout_s=min(450, self.remaining()),
                       required=False)
            if p is not None and p.returncode == 0:
                chosen = (micro, gc, args)
                break
            oom = p is not None and "out of memory" in (p.stdout + p.stderr).lower()
            st.log(f"{model} micro {micro} gc {gc}: {'OOM, trying smaller' if oom else 'failed (not OOM)'}")
            if not oom:
                break
        st.check(f"fits_t4_{model}", chosen is not None, {"micro_batch": chosen[0] if chosen else None, "grad_checkpoint": chosen[1] if chosen else None})
        if chosen is None:
            return
        micro, gc, args = chosen
        tag = f"_mb{micro}" if micro != PER_RANK else ""
        tag += "_gc" if gc else ""
        one = json.loads((out / f"microbench_{BENCH_NAME[model]}_{CROP}_bs{PER_RANK}{tag}.json").read_text(encoding="utf-8"))
        self.results[model].update(micro_batch=micro, grad_checkpoint=gc, bench_1gpu=one)
        if WORLD == 1:
            return  # single-GPU profile: the one-GPU run is the training configuration, no DDP (A5 point 4)
        if not self.can(f"bench_ddp_{model}", EST["bench_ddp"]):
            return
        p = st.run(f"bench_ddp_{model}", self.torchrun(2, args), timeout_s=min(450, self.remaining()))
        f = out / f"microbench_{BENCH_NAME[model]}_{CROP}_bs{PER_RANK}_ddp2{tag}.json"
        if p is not None and p.returncode == 0 and f.is_file():
            two = json.loads(f.read_text(encoding="utf-8"))
            eff = two["samples_per_s"] / (2 * one["samples_per_s"])
            self.results[model].update(bench_ddp=two, ddp_efficiency=round(eff, 3))
            st.check(f"ddp_nccl_syncbn_{model}", two["backend"] == ("gloo" if DRY else "nccl") and two["world_size"] == 2,
                     {"backend": two["backend"], "samples_per_s": round(two["samples_per_s"], 2), "ddp_efficiency": round(eff, 3)})
            st.check(f"loss_finite_bench_{model}", two["last_loss"] == two["last_loss"] and abs(two["last_loss"]) < 1e4, two["last_loss"])

    def loader(self, data: Path, folds: Path) -> None:
        if not self.can("loader_bench", EST["loader"]):
            return
        workers = ["0", "2"] if DRY else ["0", "2", "4"]
        p = self.st.run("loader_bench", [self.py, "tools/research_v2/loader_bench.py", "--data-root", str(data), "--split-list",
                                         str(folds / "fold_T.txt"), "--workers", *workers, "--n", "8" if DRY else "64", "--batch",
                                         str(PER_RANK), "--crop", str(CROP), "--out", str(self.st.out / "loader")],
                        timeout_s=min(450, self.remaining()))
        rep = self.st.out / "loader" / "report.json"
        if p is not None and rep.is_file():
            self.st.facts["loader_bench"] = json.loads(rep.read_text(encoding="utf-8")).get("details")

    def smoke(self, model: str, data: Path, folds: Path, weights: dict[str, Any]) -> None:
        st = self.st
        r = self.results[model]
        if "micro_batch" not in r:
            st.skip(f"smoke_{model}", "no fitting micro-batch from the benchmark", required=True)
            return
        if not self.can(f"smoke_{model}", EST["smoke"][model]):
            return
        cfg = yaml.safe_load((st.repo / "configs" / "v2" / "campaign1" / MODELS[model]).read_text(encoding="utf-8"))
        cfg.update(experiment_id=f"X00-smoke-{model}", data_root=str(data), train_list=str(folds / "fold_T.txt"),
                   val_list=str(folds / "fold_A.txt"), dataset_lock=str(folds / "dataset_lock.json"),
                   access_policy=str(folds / "access_policy_frozen.json"), max_steps=SMOKE_STEPS, eval_every_steps=SMOKE_STEPS,
                   ckpt_every_min=1.0, log_every_steps=max(1, SMOKE_STEPS // 8), micro_batch=r["micro_batch"],
                   grad_checkpoint=r["grad_checkpoint"], crop=CROP, global_batch=WORLD * PER_RANK, verify_files=64,
                   val_max_tiles=SMOKE_VAL_TILES, dataset_lock_sha256=sha256_file(folds / "dataset_lock.json"),
                   access_policy_sha256=sha256_file(folds / "access_policy_frozen.json"))
        w = weights.get(model)
        if w:
            cfg.update(encoder_weights=w["path"], encoder_weights_sha256=w["sha256"])
        path = st.out / "smoke" / f"{model}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run_dir = st.out / "smoke" / f"run_{model}"
        base = ["-m", "dmgcd.v2.train", "--config", str(path), "--run-dir", str(run_dir), "--device", self.device, "--num-workers",
                "2" if DRY else "3", "--access-log", str(st.out / "smoke" / "access_log.jsonl")]
        self.sampler.phase = f"smoke_{model}"
        st.run(f"smoke_{model}_interrupt", self.torchrun(WORLD, [*base, "--debug-signal-at-step", str(SMOKE_STEPS // 2)]),
               timeout_s=min(600, self.remaining()))
        if self.remaining() > 60:
            st.run(f"smoke_{model}_resume", self.torchrun(WORLD, [*base, "--resume", "auto"]), timeout_s=min(600, self.remaining()))
        self.sampler.phase = "idle"
        summ = run_dir / "train_summary.json"
        bl = [json.loads(x) for x in (run_dir / "budget_log.jsonl").read_text(encoding="utf-8").splitlines()] if (run_dir / "budget_log.jsonl").is_file() else []
        done = summ.is_file() and json.loads(summ.read_text(encoding="utf-8"))["step"] == SMOKE_STEPS
        st.check(f"smoke_resume_{model}", done and sum(x["event"] == "session_start" for x in bl) == 2,
                 {"sessions": sum(x["event"] == "session_start" for x in bl)})
        r["smoke"] = smoke_record(bl)  # shared X00 -> planner contract (dmgcd.v2.x00_schema)
        windows = [x for x in bl if x["event"] == "train_window"]
        if done:
            s = json.loads(summ.read_text(encoding="utf-8"))
            c = s.get("counters") or {}
            st.check(f"smoke_stable_{model}", s["skipped_steps"] == 0 and all(w_["train_loss_mean"] == w_["train_loss_mean"] for w_ in windows),
                     {"skipped_nonfinite": s["skipped_steps"], "amp_overflow_skips": c.get("amp_overflow_skips"),
                      "optimizer_updates": c.get("optimizer_updates"), "attempted_steps": c.get("attempted_steps"),
                      "grad_scale_last": windows[-1].get("grad_scale") if windows else None})
            r["smoke_counters"] = c
            fe = run_dir / "final_eval.json"
            st.check(f"smoke_final_eval_of_last_pt_{model}", fe.is_file() and json.loads(fe.read_text(encoding="utf-8"))["step"] == SMOKE_STEPS,
                     {"final_eval": fe.is_file()})
        for p in run_dir.glob("*.pt"):
            if model != "dual_r34_unet":
                p.unlink()

    def eval_parity(self, data: Path, folds: Path) -> None:
        st = self.st
        if WORLD == 1:
            st.skip("eval_ddp_equals_single", "single-GPU profile: campaign evaluations do not use DDP (A5)", required=False)
            return
        ck = st.out / "smoke" / "run_dual_r34_unet" / "last.pt"
        if not ck.is_file():
            st.skip("eval_ddp_equals_single", "M1 smoke checkpoint missing", required=True)
            return
        if not self.can("eval_ddp_equals_single", EST["eval_parity"]):
            return
        sub = st.out / "eval" / "fold_A_32.txt"
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.write_text("\n".join((folds / "fold_A.txt").read_text(encoding="utf-8").split()[: 4 if DRY else 32]) + "\n", encoding="utf-8")
        outs = {}
        for n in (1, 2):
            out = st.out / "eval" / f"gpu{n}"
            st.run(f"eval_{n}gpu", self.torchrun(n, ["-m", "dmgcd.v2.evaluate", "--checkpoint", str(ck), "--data-root", str(data),
                                                     "--split-list", str(sub), "--split-name", "fold_A", "--purpose", "monitoring",
                                                     "--policy", str(folds / "access_policy_frozen.json"), "--phase", "campaign1",
                                                     "--access-log", str(st.out / "eval" / "access_log.jsonl"), "--min-components", "1",
                                                     "--batch-size", "2", "--num-workers", "2", "--device", self.device, "--out", str(out)]),
                   timeout_s=min(300, self.remaining()))
            outs[n] = out / "per_tile_counts.csv"
        same = all(p.is_file() for p in outs.values()) and outs[1].read_text() == outs[2].read_text()
        st.check("eval_ddp_equals_single", same, {"tiles": 4 if DRY else 32})
        for p in (st.out / "smoke").rglob("*.pt"):
            p.unlink()


CAMPAIGN_QUOTA_H = 3.5  # owner's variant R: every campaign-I run (X01-X05 arms) gets 3.5 quota hours
# Modal (A5): preliminary projection of one arm at DMGCD_MODAL_RUN_USD (default 3 USD) on A100-40GB with 8 cores and
# 32 GiB; container start ESTIMATED until measured (client wall minus in-container elapsed of the X00 call).
MODAL_RUN_USD = float(os.environ.get("DMGCD_MODAL_RUN_USD", "3.0"))
MODAL_STARTUP_S = float(os.environ.get("DMGCD_MODAL_STARTUP_S", "180"))


def campaign_projection(summary: dict[str, Any]) -> dict[str, Any]:
    """Preliminary plan at billing x2 (until measured) and x1 with the SAME computation the planner uses
    (dmgcd.v2.x00_schema.equal_compute_plan); not frozen: plan_steps_v2.py freezes after the owner approves X00."""
    if PROFILE == "modal_a100_40gb":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modal"))
        from modal_ledger import hourly_rate_usd

        rate = hourly_rate_usd("A100-40GB", 8.0, 32.0)
        out: dict[str, Any] = {"note": f"{MODAL_RUN_USD} USD per arm at {rate:.3f} USD/h; billing x1 (per second)", "rate_usd_per_h": rate}
        try:
            out["modal_usd_per_arm"] = equal_compute_plan(summary, MODAL_RUN_USD / rate, 1.0, startup_s=MODAL_STARTUP_S)
        except (DataIntegrityError, ConfigMismatchError) as exc:
            out["modal_usd_per_arm"] = {"error": f"{type(exc).__name__}: {exc}"}
        return out
    out = {"note": "quota h != session wall h != active training h != GPU h (= 2 x wall h on 2x T4)"}
    for b in (2.0, 1.0):
        try:
            out[f"billing_x{b:g}"] = equal_compute_plan(summary, CAMPAIGN_QUOTA_H, b)
        except (DataIntegrityError, ConfigMismatchError) as exc:
            out[f"billing_x{b:g}"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def body(st: Stage) -> dict[str, Any]:
    x = X00(st)
    st.facts["budget"] = {"quota_budget_h": QUOTA_H, "billing_multiplier_assumed": BILLING, "wall_limit_s": WALL_S,
                          "internal_deadline_s": x.deadline, "startup_reserve_s": STARTUP_RESERVE_S, "dry_run_cpu": DRY,
                          "wall_limit_source": "DMGCD_X00_WALL_S (embedded in the notebook)" if os.environ.get("DMGCD_X00_WALL_S")
                          else "quota / billing default", "step_estimates_s": EST, "estimated_total_s": _est_total()}
    x.env()
    st.require_previous()
    data = find_input_dir("DATASET_MANIFEST.json", stage="K01")
    folds = find_input_dir("dataset_lock.json", stage="K02")
    wjson = find_input_dir("weights_fetch.json", stage="K03")
    if data is None or folds is None or wjson is None:
        st.block("K01 dataset, K02 folds or K03 weights not found among the inputs")
    check_frozen_committed(st, folds)
    weights = {r["model"]: r for r in json.loads((wjson / "weights_fetch.json").read_text(encoding="utf-8"))["files"]}
    for r in weights.values():  # paths inside the K03 output as mounted in this session
        r["path"] = str(wjson / Path(r["path"]).name)
    x.sampler = GpuSampler(st.out / "gpu_util.csv")
    x.sampler.start()
    try:
        for m in MODELS:
            x.sampler.phase = f"bench_{m}"
            x.bench(m)
        x.sampler.phase = "loader"
        x.loader(data, folds)
        for m in MODELS:
            x.smoke(m, data, folds, weights)
        x.sampler.phase = "eval"
        x.eval_parity(data, folds)
    finally:
        x.sampler.stop()
    st.facts["gpu_util_by_phase"] = util_by_phase(st.out / "gpu_util.csv")
    n_t = len((folds / "fold_T.txt").read_text(encoding="utf-8").split())
    n_a = len((folds / "fold_A.txt").read_text(encoding="utf-8").split())
    summary = {"schema": SCHEMA, "definition_of_sample": f"one {CROP}x{CROP} training crop (pre RGB uint8 + post SAR uint8 + mask)",
               "fold_tiles": {"T": n_t, "A": n_a}, "per_model": x.results, "elapsed_s": round(st.elapsed_s(), 1),
               "quota_h_upper_bound": round((st.elapsed_s() + STARTUP_RESERVE_S) / 3600 * BILLING, 3),
               "note": "quota actually used = difference of `kaggle quota` before / after (runbook); smoke validation metrics are "
                       "deliberately not summarised (not a quality experiment)"}
    summary["campaign_projection"] = campaign_projection(summary)
    try:
        validate_summary(summary)
        st.check("x00_summary_matches_planner_schema", True, SCHEMA)
    except DataIntegrityError as exc:
        st.check("x00_summary_matches_planner_schema", False, str(exc))
    (st.out / "x00_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return {"x00_summary": "x00_summary.json"}


if __name__ == "__main__":
    raise SystemExit(main_wrapper("X00", body))
