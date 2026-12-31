"""Run campaign I on Modal through the owner's Modal connector (no local Modal token), amendment A5.

The connector runs short (<= 90 s) Python calls in a Modal sandbox that can reach only Modal. The owner's computer
uploads two tar files to the Volume through one-time URLs (``modal-volume-url upload``): ``upload/code.tar``
(``git archive HEAD`` of the checkout) and ``upload/inputs.tar`` (the fetched K00-K03 folders). Every connector call
first extracts ``upload/code.tar`` to ``/tmp/code`` and runs this file from there::

    stage-code --commit <sha>   code snapshot -> /vol/code/current (+ CODE_VERSION.json); refuses another commit
    stage-inputs                upload/inputs.tar -> /vol/input/kaggle/<k0x>/ (light files, AUD-04 exclusions)
    dockerfile                  the image (torch 2.11.0 + torchvision 0.26.0 cu130, requirements-kaggle.txt)
    spawn prepare|x00 [--minutes N]   detached ephemeral app, retries=0; prints the call id (needs DMGCD_MODAL_IMAGE_ID)
    poll <call id>              {"status": "pending"} or the result without file bodies
    cat <volume path>           a light file from the Volume (reports, summaries, logs only)

    settle <call id>            when the call is done: settle its ledger entry with finished_unix - spawned_unix

The USD ledger (``modal_ledger.Ledger``, cap 25 USD) lives on the Volume at ``ledger/modal_spend.json``: ``spawn``
reserves the worst case (timeout x full rate x 1.10) before it starts anything and refuses when the reservation does not
fit; the call id, entry id and start time are recorded in ``ledger/calls.json`` for ``settle``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VOLUME = "dmgcd-v2"
CAT_NAMES = ("run_manifest.json", "provenance.json", "stage_report.json", "stage_log.txt", "x00_summary.json", "gpu_util.csv", "budget_log.jsonl", "prepare_summary.json",
             "plan.txt", "extract.txt", "weights.txt", "report.json", "train_summary.json", "final_eval.json")
CAT_MAX_BYTES = 2_000_000
LEDGER_PATH, CALLS_PATH = "ledger/modal_spend.json", "ledger/calls.json"
RATES = {"prepare": (None, 4.0, 16.0), "x00": ("A100-40GB", 8.0, 32.0), "train": ("A100-40GB", 8.0, 32.0)}  # gpu, cpu cores, memory GiB (as app_v2.py)


def dockerfile(repo: Path = REPO) -> str:
    """Image for connector mode: same pins as the local image of app_v2.py, code read from the Volume at run time."""
    reqs = [ln.strip() for ln in (repo / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]
    torch, tv, index = "2.11.0", "0.26.0", "https://download.pytorch.org/whl/cu130"
    return "\n".join([
        "FROM python:3.13-slim-bookworm",
        "RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*",
        f"RUN pip install --no-cache-dir torch=={torch} torchvision=={tv} --index-url {index}",
        "RUN pip install --no-cache-dir " + " ".join(reqs),
        f"RUN python -c \"import torch, torchvision; assert torch.__version__.startswith('{torch}') and "
        f"torchvision.__version__.startswith('{tv}'), (torch.__version__, torchvision.__version__)\"",
        "ENV DMGCD_MODAL_MODE=connector PYTHONPATH=/vol/code/current/src DMGCD_REPO=/vol/code/current PYTHONUNBUFFERED=1",
        ""])


def _vol():  # noqa: ANN202
    import modal

    return modal.Volume.from_name(VOLUME, create_if_missing=True)


def _read_tar(vol, path: str, dest: Path) -> tarfile.TarFile:  # noqa: ANN001
    tmp = Path(tempfile.mkdtemp()) / "x.tar"
    with tmp.open("wb") as fh:
        for chunk in vol.read_file(path):
            fh.write(chunk)
    tf = tarfile.open(tmp)
    tf.extractall(dest, filter="data")
    return tf


def _remove(vol, path: str) -> None:  # noqa: ANN001
    try:
        vol.remove_file(path, recursive=True)
    except FileNotFoundError:  # a missing path is fine
        pass
    except Exception as e:  # noqa: BLE001 - older clients report a missing path as NotFoundError
        if "not found" not in str(e).lower() and "does not exist" not in str(e).lower():
            raise


def stage_code(commit: str) -> dict:
    """Put the extracted snapshot (``/tmp/code``) on the Volume as /code/current, with CODE_VERSION.json."""
    vol = _vol()
    src = Path(tempfile.mkdtemp()) / "c"
    tf = _read_tar(vol, "upload/code.tar", src)
    got = tf.pax_headers.get("comment", "")
    if got != commit:
        raise SystemExit(f"upload/code.tar is commit {got!r} (git archive pax header), expected {commit!r}")
    if not (src / "pyproject.toml").is_file() or not (src / "src" / "dmgcd").is_dir():
        raise SystemExit(f"upload/code.tar has no dmgcd code tree: {sorted(p.name for p in src.iterdir())[:20]}")
    (src / "CODE_VERSION.json").write_text(json.dumps({"commit": commit, "platform": "modal-connector"}), encoding="utf-8")
    _remove(vol, "code/current")
    with vol.batch_upload(force=True) as up:
        up.put_directory(str(src), "/code/current")
    return {"commit": commit, "n_files": sum(1 for p in src.rglob("*") if p.is_file())}


def stage_inputs() -> dict:
    """``upload/inputs.tar`` (a tar of the stage root) -> /input/kaggle/<k0x>/ with the same rules as upload_inputs."""
    sys.path.insert(0, str(HERE))
    from inputs_v2 import upload_plan

    vol = _vol()
    root = Path(tempfile.mkdtemp()) / "in"
    _read_tar(vol, "upload/inputs.tar", root)
    plan = upload_plan(root)
    _remove(vol, "input/kaggle")
    with vol.batch_upload(force=True) as up:
        for src, dst in plan:
            up.put_file(str(src), dst)
    by_stage: dict[str, int] = {}
    for _, dst in plan:
        by_stage[dst.split("/")[3]] = by_stage.get(dst.split("/")[3], 0) + 1
    return {"n_files": len(plan), "by_stage": by_stage}


def _pull(vol, path: str, local: Path) -> Path:  # noqa: ANN001
    """Copy a Volume file to ``local`` if it exists (a missing ledger is an empty ledger)."""
    try:
        data = b"".join(vol.read_file(path))
    except FileNotFoundError:  # modal raises it for a missing Volume path ("... does not exist")
        return local
    local.write_bytes(data)
    return local


def _push(vol, local: Path, path: str) -> None:  # noqa: ANN001
    with vol.batch_upload(force=True) as up:
        up.put_file(str(local), "/" + path)


def _ledger(vol):  # noqa: ANN001, ANN202
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(REPO / "src"))
    from modal_ledger import Ledger

    d = Path(tempfile.mkdtemp())
    return Ledger(_pull(vol, LEDGER_PATH, d / "modal_spend.json")), _pull(vol, CALLS_PATH, d / "calls.json")


def spawn(what: str, minutes: int, config: str = "", run_name: str = "", run_cap_minutes: int = 0) -> dict:
    """Start ``prepare_remote`` or ``x00_remote`` in a detached ephemeral app; never waits for it."""
    if not os.environ.get("DMGCD_MODAL_IMAGE_ID"):
        raise SystemExit("set DMGCD_MODAL_IMAGE_ID (from modal-image-build of the dockerfile command)")
    os.environ["DMGCD_MODAL_MODE"] = "connector"
    sys.path.insert(0, str(HERE))
    import app_v2

    if what == "prepare":
        timeout = 4 * 3600
        fn, args = app_v2.prepare_remote, ()
    elif what == "x00":
        timeout = (minutes + 5) * 60
        fn, args = app_v2.x00_remote.with_options(timeout=timeout), (minutes * 60 - app_v2.REPORT_RESERVE_S,)
    elif what == "train":
        if not (config.startswith("configs/v2/campaign1/frozen/") and run_name):
            raise SystemExit("spawn train needs --config configs/v2/campaign1/frozen/<X0?>.yaml and --run-name")
        timeout = (minutes + 5) * 60
        cap_h = (run_cap_minutes or minutes) / 60.0
        fn = app_v2.train_remote.with_options(timeout=timeout)
        args = (config, run_name, (minutes * 60 - app_v2.REPORT_RESERVE_S) / 3600.0, cap_h)
    else:
        raise SystemExit(f"spawn {what!r}: expected prepare, x00 or train")
    vol = _vol()
    led, calls_path = _ledger(vol)
    gpu, cpu, mem = RATES[what]
    entry = led.reserve(f"{what}:{run_name}" if run_name else what, gpu=gpu, cpu_cores=cpu, mem_gib=mem, timeout_s=timeout)  # refuses over the 25 USD cap
    _push(vol, led.path, LEDGER_PATH)
    calls = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.is_file() else {}
    t = time.time()
    # On an error here the reservation stays open (worst case booked): a call may have started before the error.
    with app_v2.app.run(detach=True):
        fc = fn.spawn(*args)
    calls[fc.object_id] = {"entry_id": entry["id"], "what": what, "run_name": run_name, "config": config, "spawned_unix": t, "timeout_s": timeout}
    calls_path.write_text(json.dumps(calls, indent=1), encoding="utf-8")
    _push(vol, calls_path, CALLS_PATH)
    return {"call_id": fc.object_id, "what": what, "timeout_s": timeout, "spawned_unix": t,
            "reserved_usd": entry["reserved_usd"], "ledger": led.summary()}


def settle(call_id: str) -> dict:
    """Settle the ledger entry of a finished call (wall time from spawn to the function's own finish time)."""
    vol = _vol()
    led, calls_path = _ledger(vol)
    calls = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.is_file() else {}
    if call_id not in calls:
        raise SystemExit(f"call {call_id} is not in {CALLS_PATH}")
    st = poll(call_id)
    c = calls[call_id]
    if st["status"] == "pending":
        return {**st, "ledger": led.summary()}
    if st["status"] == "unknown":
        # never under-book: without the function's own finish time the whole timeout is charged
        wall, outcome = float(c["timeout_s"]), f"unknown_full_timeout: {st['error'][:200]}"
    else:
        res = st["result"]
        if not isinstance(res, dict) or not res.get("finished_unix"):
            wall, outcome = float(c["timeout_s"]), "no_finish_time_full_timeout"
        else:
            wall = max(0.0, float(res["finished_unix"]) - float(c["spawned_unix"]))
            outcome = "ok" if res.get("exit_code", 0) == 0 else f"exit_{res.get('exit_code')}"
    e = led.settle(c["entry_id"], wall, outcome)
    _push(vol, led.path, LEDGER_PATH)
    return {"settled": e, "ledger": led.summary()}


def poll(call_id: str) -> dict:
    """Result of a spawned call without waiting; file bodies are left out (read them with ``cat``)."""
    import modal

    try:
        res = modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        return {"status": "pending", "call_id": call_id}
    except Exception as e:  # noqa: BLE001
        # A remote exception or a Modal timeout ends the call, but a network or auth error of this client does not, and
        # the two cannot be told apart reliably: report it as "unknown" and let settle book the full timeout.
        return {"status": "unknown", "call_id": call_id, "error": f"{type(e).__name__}: {e}"}
    if isinstance(res, dict) and "files" in res:
        res = {**res, "files": sorted(res["files"])}
    return {"status": "done", "result": res}


def cat(path: str) -> str:
    """A light file from the Volume; refuses manifests, masks and anything not in CAT_NAMES."""
    if Path(path).name not in CAT_NAMES + ("modal_spend.json", "calls.json") and not path.endswith(".console.txt"):
        raise SystemExit(f"{path!r} is not a light report/log file ({CAT_NAMES})")
    data = b"".join(_vol().read_file(path))
    return data[:CAT_MAX_BYTES].decode("utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """CLI used from the connector sandbox (and ``dockerfile`` locally)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dockerfile")
    sub.add_parser("stage-inputs")
    p = sub.add_parser("stage-code")
    p.add_argument("--commit", required=True)
    p = sub.add_parser("spawn")
    p.add_argument("what", choices=("prepare", "x00", "train"))
    p.add_argument("--minutes", type=int, default=40)
    p.add_argument("--config", default="")
    p.add_argument("--run-name", default="")
    p.add_argument("--run-cap-minutes", type=int, default=0)
    p = sub.add_parser("poll")
    p.add_argument("call_id")
    p = sub.add_parser("settle")
    p.add_argument("call_id")
    p = sub.add_parser("cat")
    p.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "dockerfile":
        print(dockerfile(), end="")
    elif a.cmd == "cat":
        print(cat(a.path))
    else:
        out = {"stage-code": lambda: stage_code(a.commit), "stage-inputs": stage_inputs,
               "spawn": lambda: spawn(a.what, a.minutes, a.config, a.run_name, a.run_cap_minutes), "poll": lambda: poll(a.call_id),
               "settle": lambda: settle(a.call_id)}[a.cmd]()
        print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
