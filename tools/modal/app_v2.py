"""DMGCD 2.0 campaign I on Modal (amendment A5): data preparation, X00 and training on one ``A100-40GB``.

Every paid call goes through the local USD ledger (:mod:`modal_ledger`): reserve before, settle after, refused when the
campaign would pass 25 USD. All calls run in an ephemeral app (``modal run``), never deployed, with ``retries=0``
(Modal retries crashed containers of deployed apps indefinitely, which would be billed).

Local commands (Windows PowerShell or Linux, from the repository root, after ``pip install modal`` and ``modal token
new``; the Modal token stays in ``%USERPROFILE%\\.modal.toml``, never in the repository)::

    modal run tools/modal/app_v2.py::upload_inputs --stage-root C:\\dev\\_kaggle_stage\\dmgcd_v2
    modal run tools/modal/app_v2.py::prepare --ledger C:\\dev\\_kaggle_stage\\dmgcd_v2\\modal_spend.json
    modal run tools/modal/app_v2.py::x00 --ledger ... --minutes 40
    modal run tools/modal/app_v2.py::train --ledger ... --config configs/v2/campaign1/X01_b_reduced.yaml --run-name X01 --minutes 75
    modal run tools/modal/app_v2.py::fetch --run x00 --dest C:\\dev\\_kaggle_stage\\dmgcd_v2\\modal

``upload_inputs`` copies the light, already downloaded Kaggle outputs of K00-K03 (reports, frozen folds, the redacted
manifest, ``weights_fetch.json``) to the private Volume. ``prepare`` extracts BRIGHT from the pinned public HF revision
on Modal and accepts it only when every file's sha256 equals ``files_sha256`` of the K01 redacted manifest; encoder
weights are fetched again and must equal ``weights_fetch.json`` of K03. Label statistics never leave the Volume:
``fetch`` downloads only reports, summaries and logs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).resolve().parent
MNT = Path("/vol")
# MODE "local": ``modal run`` from a repository checkout; the code snapshot is baked into the image at /code.
# MODE "connector": launched by tools/modal/connector_driver.py from a Modal sandbox (no repository, no local token); the
# image is prebuilt (DMGCD_MODAL_IMAGE_ID, Dockerfile from connector_driver.py) and the code snapshot is read from the
# Volume at /vol/code/current, uploaded from the owner's checkout (``git archive``) through a one-time Volume URL.
MODE = os.environ.get("DMGCD_MODAL_MODE", "local")
VOLUME_CODE = MNT / "code" / "current"
if modal.is_local():
    CODE = Path("/code") if MODE == "local" else VOLUME_CODE
    # this file is tools/modal/app_v2.py of a checkout (local) or of the extracted snapshot (connector driver)
    REPO = HERE.parents[1]
else:
    # in the container Modal mounts this file as /root/app_v2.py (no parents[1]); the code is at /code or on the Volume
    CODE = Path("/code") if Path("/code/pyproject.toml").is_file() else VOLUME_CODE
    REPO = CODE
sys.path.insert(0, str(HERE))

GPU = "A100-40GB"  # exact string: plain "A100" may be served by an 80 GB card (A5 point 1)
GPU_CPU, GPU_MEM_GIB = 8.0, 32.0
PREP_CPU, PREP_MEM_GIB = 4.0, 16.0
PYTHON = "3.13"  # Kaggle K00-K03 ran Python 3.13; requirements-kaggle.txt pins need >= 3.12 (contourpy 1.4.0)
TORCH = "2.11.0"
TORCHVISION = "0.26.0"  # the pair verified in K00; unpinned, timm would pull a newer torchvision and replace torch
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
VOLUME = "dmgcd-v2"
INPUT = MNT / "input" / "kaggle"
REPORT_RESERVE_S = 300  # the stage or trainer stops this long before the Modal timeout, so reports are always written
COMMIT_EVERY_S = 600  # Volume commit cadence during training (checkpoints are written every <= 15 min)
FETCH_NAMES = ("stage_report.json", "stage_log.txt", "x00_summary.json", "gpu_util.csv", "budget_log.jsonl", "train_summary.json",
               "final_eval.json", "run_manifest.json", "provenance.json", "report.json", "prepare_summary.json")


def _code_snapshot() -> tuple[str, str]:
    """``git archive HEAD`` extracted to a cache directory (local side only): the exact committed code, like Kaggle."""
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        print(f"WARNING: uncommitted changes are NOT sent; Modal runs commit {commit}", file=sys.stderr)
    dest = Path(tempfile.gettempdir()) / "dmgcd_modal_code" / commit
    if not (dest / "pyproject.toml").is_file():
        dest.mkdir(parents=True, exist_ok=True)
        tar = dest.with_suffix(".tar")
        with tar.open("wb") as fh:
            subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", commit], stdout=fh, check=True)
        with tarfile.open(tar) as tf:
            tf.extractall(dest, filter="data")
        tar.unlink()
    (dest / "CODE_VERSION.json").write_text(json.dumps({"commit": commit, "platform": "modal"}), encoding="utf-8")
    return str(dest), commit


def _commit_of(code: Path) -> str:
    try:
        return json.loads((code / "CODE_VERSION.json").read_text(encoding="utf-8-sig")).get("commit", "unknown")
    except (OSError, ValueError):
        return "unknown"


if MODE not in ("local", "connector"):
    raise SystemExit(f"DMGCD_MODAL_MODE={MODE!r}; expected 'local' or 'connector'")
if modal.is_local() and MODE == "local":
    CODE_DIR, COMMIT = _code_snapshot()
elif modal.is_local():
    CODE_DIR, COMMIT = str(REPO), _commit_of(REPO)
else:
    CODE_DIR, COMMIT = str(CODE), os.environ.get("DMGCD_CODE_COMMIT") or _commit_of(CODE)

if MODE == "connector":
    if modal.is_local() and not os.environ.get("DMGCD_MODAL_IMAGE_ID"):
        raise SystemExit("connector mode needs DMGCD_MODAL_IMAGE_ID (build it from connector_driver.py dockerfile)")
    image = modal.Image.from_id(os.environ["DMGCD_MODAL_IMAGE_ID"]) if modal.is_local() else modal.Image.debian_slim()
else:
    image = (modal.Image.debian_slim(python_version=PYTHON)
             .apt_install("git")
             .pip_install(f"torch=={TORCH}", f"torchvision=={TORCHVISION}", index_url=TORCH_INDEX)
             .pip_install_from_requirements(str(REPO / "requirements-kaggle.txt"))
             .run_commands(f"python -c \"import torch, torchvision; assert torch.__version__.startswith('{TORCH}') and "
                           f"torchvision.__version__.startswith('{TORCHVISION}'), (torch.__version__, torchvision.__version__)\"")
             .env({"PYTHONPATH": str(CODE / "src"), "DMGCD_REPO": str(CODE), "DMGCD_CODE_COMMIT": COMMIT, "PYTHONUNBUFFERED": "1"})
             .add_local_dir(CODE_DIR, str(CODE)))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("dmgcd-v2", image=image)


# ---------------------------------------------------------------------------------------------- remote side
def _newest_report(stage: str) -> tuple[Path, dict[str, Any]]:
    reps = []
    for p in INPUT.rglob("stage_report.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("stage") == stage:
            reps.append((p, r))
    if not reps:
        raise FileNotFoundError(f"no {stage} stage_report.json under {INPUT}: run upload_inputs after fetching {stage}")
    return max(reps, key=lambda x: x[1]["finished"])


def _run(args: list[str], log: Path, env: dict[str, str] | None = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        return subprocess.run(args, cwd=str(CODE), stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}).returncode


def _sha(p: Path) -> str:
    sys.path.insert(0, str(CODE / "tools" / "kaggle" / "v2"))
    from stage_lib import sha256_file

    return sha256_file(p)


@app.function(volumes={str(MNT): vol}, cpu=PREP_CPU, memory=int(PREP_MEM_GIB * 1024), timeout=4 * 3600, retries=0)
def prepare_remote() -> dict[str, Any]:
    """Extract R-core from the pinned HF revision and accept it only if it is byte-identical to the K01 extraction."""
    t_start = time.time()
    vol.reload()
    for s in ("K00", "K01", "K02", "K03"):
        p, r = _newest_report(s)
        if r["verdict"] != "PASS":
            raise RuntimeError(f"newest {s} report {p} is {r['verdict']}; Modal preparation needs K00-K03 PASS")
    k01_dir = _newest_report("K01")[0].parent
    red = json.loads(next(k01_dir.rglob("DATASET_MANIFEST_REDACTED.json")).read_text(encoding="utf-8"))
    if "files_sha256" not in red:
        raise RuntimeError("K01 redacted manifest has no files_sha256: re-run K01 with code >= 410479d")
    staging, logs = MNT / "data" / "bright_v2_staging", MNT / "data" / "logs"
    shutil.rmtree(staging, ignore_errors=True)
    tool = ["python", "tools/research_v2/prepare_bright_v2.py"]
    rc = _run([*tool, "--plan", "--work-dir", "/tmp/bright_work", "--out", "/tmp/plan"], logs / "plan.txt")
    rc = rc or _run([*tool, "--extract", "--work-dir", "/tmp/bright_work", "--budget-gb", "15", "--pack", "zip", "--out", str(staging)], logs / "extract.txt")
    if rc:
        raise RuntimeError(f"prepare_bright_v2.py failed (exit {rc}); see /vol/data/logs")
    man = json.loads((staging / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    mine = {f["path"]: f["sha256"] for f in man["files"]}
    sys.path.insert(0, str(CODE / "src"))
    from dmgcd.v2.packed import sha256 as packed_sha256  # same packs as K01 (17.8 GB unpacked > 15 GB budget)

    rehash_bad = [p for p, h in mine.items() if packed_sha256(staging, p) != h]
    missing = sorted(set(red["files_sha256"]) - set(mine))
    extra = sorted(set(mine) - set(red["files_sha256"]))
    differ = sorted(p for p in set(mine) & set(red["files_sha256"]) if mine[p] != red["files_sha256"][p])
    out = {"n_files_modal": len(mine), "n_files_k01": len(red["files_sha256"]), "missing": missing[:10], "extra": extra[:10],
           "sha_differs": differ[:10], "rehash_mismatch": rehash_bad[:10], "n_tiles": man["totals"]["n_tiles"],
           "n_tiles_k01": red["n_tiles"], "events_n_tiles_equal": {k: v["n_tiles"] for k, v in man["events"].items()} == red["events_n_tiles"]}
    out["data_identical_to_k01"] = not (missing or extra or differ or rehash_bad) and out["events_n_tiles_equal"] and \
        out["n_tiles"] == out["n_tiles_k01"]
    if out["data_identical_to_k01"]:
        final = k01_dir / "bright_v2"
        shutil.rmtree(final, ignore_errors=True)
        os.replace(staging, final)  # same Volume: atomic rename; stage_report of K01 (Kaggle) is its parent
    k03_dir = _newest_report("K03")[0].parent
    wf_path = next(k03_dir.rglob("weights_fetch.json"))
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    rc = _run(["python", "tools/research_v2/fetch_weights.py", "--out", "/tmp/weights"], logs / "weights.txt")
    w_ok = {}
    for r in wf["files"]:
        src = Path("/tmp/weights") / Path(r["path"]).name
        w_ok[r["model"]] = rc == 0 and src.is_file() and _sha(src) == r["sha256"]
        if w_ok[r["model"]]:
            shutil.copy2(src, wf_path.parent / src.name)
    out["weights_identical_to_k03"] = w_ok
    out["verdict"] = "PASS" if out["data_identical_to_k01"] and all(w_ok.values()) else "FAIL"
    out.update(code_commit=COMMIT, container_wall_s=round(time.time() - t_start, 1), finished_unix=time.time())
    (MNT / "data" / "prepare_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    vol.commit()
    return out


def _committer(stop: threading.Event) -> None:
    while not stop.wait(COMMIT_EVERY_S):
        try:
            vol.commit()
        except Exception as e:  # noqa: BLE001 - a failed periodic commit is retried at the next tick and at the end
            print(f"periodic volume commit failed: {e}", file=sys.stderr)


def _light_files(root: Path) -> dict[str, str]:
    """Bodies of the light files under ``root`` (local mode). In connector mode only their names: a large return value is
    stored by Modal as a blob behind a CDN host the connector sandbox cannot reach (X00 2026-12-31), and the files are on
    the Volume anyway (read them with ``connector_driver.py cat``)."""
    if MODE == "connector":
        return {str(p.relative_to(root)): "" for p in sorted(root.rglob("*")) if p.is_file() and p.name in FETCH_NAMES}
    return {str(p.relative_to(root)): p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(root.rglob("*")) if p.is_file() and p.name in FETCH_NAMES and p.stat().st_size < 20_000_000}


@app.function(volumes={str(MNT): vol}, gpu=GPU, cpu=GPU_CPU, memory=int(GPU_MEM_GIB * 1024), timeout=2 * 3600, retries=0)
def x00_remote(wall_s: float) -> dict[str, Any]:
    """X00 on one A100-40GB (profile ``modal_a100_40gb`` of x00_gpu.py); returns the light outputs."""
    t_start = time.time()
    vol.reload()
    out = MNT / "runs" / "x00" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    try:
        rc = _run(["python", "tools/kaggle/v2/x00_gpu.py"], out.parent / f"{out.name}.console.txt",
                  env={"DMGCD_X00_PROFILE": "modal_a100_40gb", "DMGCD_STAGE_OUT": str(out), "DMGCD_KAGGLE_INPUT": str(INPUT),
                       "DMGCD_X00_WALL_S": str(wall_s), "DMGCD_X00_BILLING_MULT": "1"})
    finally:
        stop.set()
        vol.commit()
    return {"exit_code": rc, "out": str(out), "code_commit": COMMIT, "container_wall_s": round(time.time() - t_start, 1),
            "finished_unix": time.time(), "files": _light_files(out)}


@app.function(volumes={str(MNT): vol}, gpu=GPU, cpu=GPU_CPU, memory=int(GPU_MEM_GIB * 1024), timeout=24 * 3600, retries=0)
def train_remote(config: str, run_name: str, session_h: float, run_cap_h: float) -> dict[str, Any]:
    """One training session; ``run_cap_h`` bounds the run's wall time summed over all its sessions (preemption, resume)."""
    t_start = time.time()
    vol.reload()
    sys.path.insert(0, str(CODE / "src"))
    import yaml

    from dmgcd.v2.budget import summarise_budget_log

    run_dir = MNT / "runs" / run_name
    used_h = summarise_budget_log(run_dir / "budget_log.jsonl")["session_wall_s"] / 3600.0
    budget_h = min(session_h, run_cap_h - used_h)
    if budget_h <= 0.05:
        return {"exit_code": 0, "status": "run_cap_reached", "used_h": round(used_h, 4), "finished_unix": time.time(),
                "files": _light_files(run_dir)}
    # Runtime locations (not hashed by the trainer): data checked by prepare_remote against K01, folds from K02, weights
    # from K03 (copied next to weights_fetch.json by prepare_remote after their sha256 matched).
    data, folds = _newest_report("K01")[0].parent / "bright_v2", _newest_report("K02")[0].parent / "folds"
    k03 = _newest_report("K03")[0].parent
    if not (MNT / "data" / "prepare_summary.json").is_file() or \
            json.loads((MNT / "data" / "prepare_summary.json").read_text(encoding="utf-8")).get("verdict") != "PASS":
        raise RuntimeError("prepare_summary.json is missing or not PASS: run prepare first")
    sets = [f"data_root={data}", f"train_list={folds / 'fold_T.txt'}", f"val_list={folds / 'fold_A.txt'}",
            f"dataset_lock={folds / 'dataset_lock.json'}", f"access_policy={folds / 'access_policy_frozen.json'}"]
    model = yaml.safe_load((CODE / config).read_text(encoding="utf-8"))["model"]
    wf = next(k03.rglob("weights_fetch.json"))
    for r in json.loads(wf.read_text(encoding="utf-8"))["files"]:
        if r["model"] == model:
            sets.append(f"encoder_weights={wf.parent / Path(r['path']).name}")
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    try:
        rc = _run(["python", "-m", "dmgcd.v2.train", "--config", str(CODE / config), "--run-dir", str(run_dir), "--resume", "auto",
                   "--time-budget-h", f"{budget_h:.4f}", "--num-workers", "6", "--access-log", str(run_dir / "access_log.jsonl"),
                   *[x for kv in sets for x in ("--set", kv)]], run_dir / f"console_{int(time.time())}.txt")
    finally:
        stop.set()
        vol.commit()
    return {"exit_code": rc, "used_h_before": round(used_h, 4), "session_budget_h": round(budget_h, 4), "code_commit": COMMIT,
            "container_wall_s": round(time.time() - t_start, 1), "finished_unix": time.time(), "files": _light_files(run_dir)}


@app.function(volumes={str(MNT): vol}, timeout=600, retries=0)
def fetch_remote(rel: str) -> dict[str, str]:
    """Light files (reports, summaries, logs) under ``/vol/<rel>``; never manifests, masks or predictions."""
    vol.reload()
    root = (MNT / rel).resolve()
    if MNT.resolve() not in root.parents and root != MNT.resolve():
        raise ValueError(f"{rel!r} is outside the Volume")
    return _light_files(root)


# ---------------------------------------------------------------------------------------------- local side
def _paid(ledger: str, label: str, *, gpu: str | None, cpu: float, mem: float, timeout_s: float, call) -> Any:  # noqa: ANN001
    from modal_ledger import Ledger

    led = Ledger(Path(ledger))
    entry = led.reserve(label, gpu=gpu, cpu_cores=cpu, mem_gib=mem, timeout_s=timeout_s)
    print(f"reserved {entry['reserved_usd']:.4f} USD for {label} (entry {entry['id']}); {led.summary()}")
    t0, outcome = time.monotonic(), "error"
    try:
        res = call()
        outcome = "ok" if not isinstance(res, dict) or res.get("exit_code", 0) == 0 else f"exit_{res.get('exit_code')}"
        return res
    finally:
        e = led.settle(entry["id"], time.monotonic() - t0, outcome)
        print(f"settled {label}: {e['cost_usd']:.4f} USD ({e['client_wall_s']:.0f} s, {outcome}); {led.summary()}")


def _save(files: dict[str, str], dest: Path) -> None:
    for rel, text in files.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


@app.local_entrypoint()
def upload_inputs(stage_root: str) -> None:
    """Copy the fetched K00-K03 outputs (light files only) to ``/vol/input/kaggle/<k0x>/`` (no GPU, negligible cost)."""
    from inputs_v2 import upload_plan

    plan = upload_plan(Path(stage_root))
    with vol.batch_upload(force=True) as up:
        for src, dst in plan:
            up.put_file(str(src), dst)
    print(f"uploaded {len(plan)} files from {stage_root} to volume {VOLUME}:/input/kaggle")


@app.local_entrypoint()
def prepare(ledger: str) -> None:
    """Paid (CPU only): data and weights on the Volume, checked against K01 and K03."""
    res = _paid(ledger, "prepare", gpu=None, cpu=PREP_CPU, mem=PREP_MEM_GIB, timeout_s=4 * 3600, call=prepare_remote.remote)
    print(json.dumps(res, indent=1))
    if res["verdict"] != "PASS":
        raise SystemExit(3)


@app.local_entrypoint()
def x00(ledger: str, minutes: int = 40, dest: str = "") -> None:
    """Paid (GPU): X00 with a hard Modal timeout of ``minutes`` + 5."""
    timeout = (minutes + 5) * 60
    fn = x00_remote.with_options(timeout=timeout)
    res = _paid(ledger, "X00", gpu=GPU, cpu=GPU_CPU, mem=GPU_MEM_GIB, timeout_s=timeout,
                call=lambda: fn.remote(minutes * 60 - REPORT_RESERVE_S))
    if dest:
        _save(res["files"], Path(dest) / "x00")
    print(f"X00 exit {res['exit_code']}; {len(res['files'])} light files" + (f" saved to {dest}" if dest else ""))


@app.local_entrypoint()
def train(ledger: str, config: str, run_name: str, minutes: int, run_cap_minutes: int = 0, dest: str = "") -> None:
    """Paid (GPU): one session of a campaign run; ``minutes`` is the reservation and Modal timeout of this session."""
    timeout = (minutes + 5) * 60
    cap_h = (run_cap_minutes or minutes) / 60.0
    res = _paid(ledger, f"train:{run_name}", gpu=GPU, cpu=GPU_CPU, mem=GPU_MEM_GIB, timeout_s=timeout,
                call=lambda: train_remote.with_options(timeout=timeout).remote(config, run_name, (minutes * 60 - REPORT_RESERVE_S) / 3600.0, cap_h))
    if dest:
        _save(res["files"], Path(dest) / run_name)
    print({k: v for k, v in res.items() if k != "files"})


@app.local_entrypoint()
def fetch(run: str, dest: str) -> None:
    """Download the light files of ``/vol/runs/<run>`` (or ``data`` for the preparation summary)."""
    rel = "data" if run == "data" else f"runs/{run}"
    _save(fetch_remote.remote(rel), Path(dest) / run)
    print(f"saved light files of {rel} to {dest}")
