"""Shared runtime of the DMGCD 2.0 Kaggle stages K00–K03 and X00 (Phase 02).

Every stage writes, in its output directory (``/kaggle/working/<stage>``):

* ``stage_report.json``: machine-readable checks and the verdict ``PASS`` / ``FAIL`` / ``BLOCKED``;
* ``stage_log.txt``: the full text log (commands, exit codes, tails of their output);
* the artefacts of the stage (manifest, folds, benchmark JSONs, ...).

Verdict rules: ``BLOCKED`` when a precondition is not met (previous stage not PASS, missing input, missing
approval, no internet, wrong accelerator); ``FAIL`` when any required check fails; ``PASS`` when every required check
passed. Optional checks are reported but never change the verdict. A stage never starts the next one: the owner (or
``kaggle_v2.ps1``) pushes the next stage only after reading ``stage_report.json`` with verdict PASS, and every stage
re-checks the reports of its predecessors found among its inputs.

Secrets: nothing here reads ``KAGGLE_*`` variables or ``kaggle.json``; :meth:`Stage.finish` scans the stage output for
token-like strings and fails the stage if one is found.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import glob
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

VERDICTS = ("PASS", "FAIL", "BLOCKED")
REPORT_SCHEMA = "dmgcd.kaggle_stage_report/2"
# Inputs of the frozen protocol: K02 (the draw) and every later stage must run with identical copies.
PINNED_FROM_K02 = ("configs/v2/fold_assignment_prereg.json", "src/dmgcd/folds_v2.py", "configs/v2/access_policy.json")
# Code tree hashed into every report (CODE_VERSION.json and the frozen folds added by FreezeCommit are excluded, so
# the hash identifies the code a stage ran with, not the upload time).
TREE_DIRS = ("src", "tools", "configs")
TREE_EXCLUDE = ("configs/v2/frozen/",)
STAGES = ("K00", "K01", "K02", "K03", "X00")
PREVIOUS = {"K00": (), "K01": ("K00",), "K02": ("K00", "K01"), "K03": ("K00", "K01", "K02"), "X00": ("K00", "K01", "K02", "K03")}
# Token-like strings that must never appear in outputs: Kaggle legacy keys (32 hex after "key"), KGAT_ access tokens,
# HF tokens, generic bearer headers.
_SECRET_PATTERNS = (re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"'), re.compile(r"KGAT_[A-Za-z0-9_\-]{16,}"),
                    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), re.compile(r"Authorization:\s*Bearer\s+\S{16,}", re.I))


class StageBlocked(Exception):
    """A precondition of the stage is not met (verdict BLOCKED)."""


class Stage:
    """Collects checks, logs and writes the stage report.

    Args:
        name: one of :data:`STAGES`.
        out: output directory of the stage.
        repo: path of the dmgcd code used by the stage.
    """

    def __init__(self, name: str, out: Path, repo: Path) -> None:
        if name not in STAGES:
            raise ValueError(f"unknown stage {name!r}")
        self.name, self.out, self.repo = name, Path(out), Path(repo)
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.run_id = uuid.uuid4().hex
        self.checks: list[dict[str, Any]] = []
        self.facts: dict[str, Any] = {}
        self.blocked: list[str] = []
        self._log = (self.out / "stage_log.txt").open("a", encoding="utf-8")
        self.log(f"===== stage {name} start {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} repo {repo}")

    # ------------------------------------------------------------ logging
    def log(self, msg: str) -> None:
        """Print and append to stage_log.txt."""
        line = f"[{time.time() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def elapsed_s(self) -> float:
        """Seconds since the stage started."""
        return time.time() - self.t0

    # ------------------------------------------------------------ checks
    def check(self, name: str, ok: bool, evidence: Any = None, *, required: bool = True) -> bool:
        """Record one check (``ok`` True/False) with its evidence."""
        status = "PASS" if ok else ("FAIL" if required else "WARN")
        self.checks.append({"name": name, "status": status, "required": required, "evidence": evidence})
        self.log(f"CHECK {status:5s} {name}: {json.dumps(evidence, default=str)[:600]}")
        return ok

    def skip(self, name: str, reason: str, *, required: bool = False) -> None:
        """Record a check that was not run (required skips make the verdict FAIL)."""
        self.checks.append({"name": name, "status": "SKIPPED", "required": required, "evidence": reason})
        self.log(f"CHECK SKIP  {name}: {reason}")

    def block(self, reason: str) -> None:
        """Record a failed precondition and stop the stage (verdict BLOCKED)."""
        self.blocked.append(reason)
        raise StageBlocked(reason)

    def guard(self, name: str, fn: Callable[[], Any], *, required: bool = True) -> Any:
        """Run ``fn``; an exception becomes a failed check with the traceback tail as evidence."""
        try:
            return fn()
        except StageBlocked:
            raise
        except Exception as exc:  # noqa: BLE001 - every failure is reported as a check
            self.check(name, False, {"exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]},
                       required=required)
            return None

    # ------------------------------------------------------------ commands
    def run(self, name: str, args: Sequence[str], *, timeout_s: float, env: dict[str, str] | None = None,
            cwd: Path | None = None, expect: Sequence[int] = (0,), required: bool = True, tail: int = 4000) -> subprocess.CompletedProcess[str] | None:
        """Run a command with a hard timeout; full output goes to ``logs/<name>.txt`` and its tail to the log."""
        logs = self.out / "logs"
        logs.mkdir(exist_ok=True)
        full_env = {**os.environ, "PYTHONPATH": str(self.repo / "src"), "PYTHONUNBUFFERED": "1", "DMGCD_ROOT": str(self.repo),
                    **(env or {})}
        self.log(f"RUN {name}: {' '.join(map(str, args))} (timeout {timeout_s:.0f} s)")
        t = time.time()
        # On timeout the whole process tree is killed: the descendants found in /proc (torch.distributed.run starts its
        # workers in their own sessions, so neither killing the launcher nor its process group reaches them), then the
        # group, then whatever still holds a GPU.
        posix = hasattr(os, "killpg")
        proc = subprocess.Popen(list(map(str, args)), cwd=str(cwd or self.repo), env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=posix)
        try:
            stdout, stderr = proc.communicate(timeout=max(1.0, timeout_s))
        except subprocess.TimeoutExpired:
            tree = _descendants(proc.pid)
            for pid in tree:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
            if posix:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.kill()
            try:
                stdout, stderr = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", "(output pipes still held after kill)"
            killed = kill_gpu_leftovers(self.log)
            (logs / f"{name}.txt").write_text((stdout or "") + "\n----- stderr -----\n" + (stderr or ""), encoding="utf-8")
            self.check(f"cmd:{name}", False, {"timeout_s": timeout_s, "killed_descendants": tree, "killed_process_group": posix,
                                                 "gpu_leftovers_killed": killed},
                       required=required)
            return None
        p = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
        (logs / f"{name}.txt").write_text(p.stdout + "\n----- stderr -----\n" + p.stderr, encoding="utf-8")
        self.log(f"EXIT {name}: {p.returncode} in {time.time() - t:.1f} s\n{(p.stdout + p.stderr)[-tail:]}")
        self.check(f"cmd:{name}", p.returncode in expect, {"exit": p.returncode, "expected": list(expect),
                                                           "seconds": round(time.time() - t, 1)}, required=required)
        return p

    # ------------------------------------------------------------ previous stages
    def require_previous(self, search_root: Path | None = None) -> dict[str, dict[str, Any]]:
        """Find the reports of all previous stages among the inputs and check their provenance (AUD-08).

        BLOCKED unless, for every previous stage: the newest report of that stage (schema
        :data:`REPORT_SCHEMA`, by ``finished``) has verdict PASS (an older PASS never outranks a newer FAIL); the
        reports form one chain (the previous_stages run ids recorded by each predecessor are the very reports found
        here); and the frozen-protocol inputs (:data:`PINNED_FROM_K02`) of K02 and every later predecessor equal this
        stage's code. Other code changes between stages (FreezeCommit, fixes after approve_prereg) are allowed and
        recorded with the commit and the code-tree hash of each predecessor.
        """
        search_root = search_root or input_root()
        found: dict[str, dict[str, Any]] = {}
        for prev in PREVIOUS[self.name]:
            reps = []
            for p in glob.glob(str(search_root / "**" / "stage_report.json"), recursive=True):
                try:
                    r = json.loads(Path(p).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if r.get("stage") == prev:
                    reps.append((p, r))
            if not reps:
                self.block(f"report of {prev} not found under {search_root}: attach the {prev} notebook output as an input")
            bad = [p for p, r in reps if r.get("schema") != REPORT_SCHEMA or r.get("verdict") not in VERDICTS or not r.get("run_id")]
            if bad:
                self.block(f"{prev} report(s) without schema {REPORT_SCHEMA}, a valid verdict or a run_id: {bad[:3]} "
                           f"(re-run {prev} with the current code)")
            path, rep = max(reps, key=lambda x: (dt.datetime.fromisoformat(x[1]["finished"]), x[1].get("started", "")))
            if rep["verdict"] != "PASS":
                self.block(f"newest {prev} report is {rep['verdict']!r} ({path}, run {rep['run_id']}); this stage starts only after {prev} "
                           f"PASS, an older PASS does not count")
            found[prev] = {"path": path, "report_sha256": sha256_file(Path(path)), **rep}
            self.log(f"previous stage {prev}: PASS ({path}, run {rep['run_id']}, finished {rep.get('finished')})")
        for name, rep in found.items():
            for q, ref in (rep.get("facts", {}).get("previous_stages") or {}).items():
                if q in found and ref.get("run_id") != found[q]["run_id"]:
                    self.block(f"{name} (run {rep['run_id']}) was made from {q} run {ref.get('run_id')}, but the {q} report found here is run "
                               f"{found[q]['run_id']}: inputs come from different chains")
        mine = code_identity(self.repo).get("sha256", {})
        if self.name in STAGES[STAGES.index("K02"):]:
            for name, rep in found.items():
                if STAGES.index(name) < STAGES.index("K02"):
                    continue
                theirs = rep.get("code", {}).get("sha256", {})
                diff = [k for k in PINNED_FROM_K02 if theirs.get(k) not in eol_variant_sha256(self.repo / k, mine.get(k))]
                if diff:
                    self.block(f"{name} ran with different frozen-protocol files {diff} than this stage: the draw and its checks must use the "
                               "same pre-registration, fold rule and access policy")
        self.facts["previous_stages"] = {k: {"path": v["path"], "run_id": v["run_id"], "report_sha256": v["report_sha256"],
                                             "finished": v.get("finished"), "code_commit": v.get("code", {}).get("commit"),
                                             "code_tree_sha256": v.get("code", {}).get("tree_sha256")} for k, v in found.items()}
        return found

    # ------------------------------------------------------------ finish
    def _scan_secrets(self) -> list[str]:
        hits = []
        for p in self.out.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".txt", ".csv", ".log", ".md", ".yaml") and p.stat().st_size < 50_000_000:
                text = p.read_text(encoding="utf-8", errors="ignore")
                if any(rx.search(text) for rx in _SECRET_PATTERNS):
                    hits.append(str(p.relative_to(self.out)))
        return hits

    def verdict(self) -> str:
        """BLOCKED if a precondition failed, FAIL if a required check failed or was skipped, else PASS."""
        if self.blocked:
            return "BLOCKED"
        if any(c["required"] and c["status"] in ("FAIL", "SKIPPED") for c in self.checks):
            return "FAIL"
        return "PASS" if self.checks else "FAIL"

    def finish(self, extra: dict[str, Any] | None = None) -> str:
        """Scan for secrets, write stage_report.json atomically and return the verdict."""
        hits = self._scan_secrets()
        if hits:
            self.check("no_secrets_in_outputs", False, {"files": hits})
        else:
            self.check("no_secrets_in_outputs", True, "no token-like strings in stage outputs")
        v = self.verdict()
        rep = {"schema": REPORT_SCHEMA, "stage": self.name, "verdict": v, "run_id": self.run_id,
               "session": {"hostname": platform.node(), "kaggle_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
                           "kaggle_kernel": os.environ.get("KAGGLE_KERNEL_SLUG") or os.environ.get("KAGGLE_URL_BASE"), "pid": os.getpid()},
               "started": dt.datetime.fromtimestamp(self.t0, dt.timezone.utc).isoformat(timespec="seconds"),
               "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
               "elapsed_s": round(self.elapsed_s(), 1), "blocked_reasons": self.blocked,
               "n_checks": len(self.checks), "n_failed_required": sum(c["required"] and c["status"] != "PASS" for c in self.checks),
               "checks": self.checks, "facts": self.facts, "code": code_identity(self.repo), **(extra or {})}
        tmp = self.out / "stage_report.json.tmp"
        tmp.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.out / "stage_report.json")
        self.log(f"===== stage {self.name} VERDICT {v} ({self.elapsed_s() / 60:.1f} min)")
        self._log.close()
        return v


def eol_variant_sha256(path: Path, own: str | None) -> set[str | None]:
    """sha256 values that count as the same file as ``path``: its own hash and, for a text file, the hashes of the same bytes
    with LF and with CRLF line endings. A Windows checkout with ``core.autocrlf`` may hand a stage either form (K02 run
    9a40d132 hashed the CRLF form, later stages get LF from ``.gitattributes``); any other byte difference still differs."""
    import hashlib

    out: set[str | None] = {own}
    if path.is_file():
        raw = path.read_bytes()
        if b"\0" not in raw:
            lf = raw.replace(b"\r\n", b"\n")
            out |= {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
    return out


def code_identity(repo: Path) -> dict[str, Any]:
    """Commit (from ``CODE_VERSION.json`` written at upload, or git) and the sha256 of key files."""
    import hashlib

    info: dict[str, Any] = {}
    cv = Path(repo) / "CODE_VERSION.json"
    if cv.is_file():
        info.update(json.loads(cv.read_text(encoding="utf-8-sig")))  # tolerate a BOM (Windows PowerShell 5.1 upload)
    elif shutil.which("git") and (Path(repo) / ".git").exists():
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
        info["commit"] = r.stdout.strip() or None
    for rel in ("src/dmgcd/v2/train.py", "src/dmgcd/v2/models.py", "src/dmgcd/folds_v2.py", "configs/v2/fold_assignment_prereg.json",
                "configs/v2/access_policy.json", "configs/precision.lock.json"):
        p = Path(repo) / rel
        info.setdefault("sha256", {})[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    tree = hashlib.sha256()
    for d in TREE_DIRS:
        for p in sorted((Path(repo) / d).rglob("*")):
            rel = p.relative_to(repo).as_posix()
            if p.is_file() and "__pycache__" not in rel and not rel.startswith(TREE_EXCLUDE):
                tree.update(rel.encode() + b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    info["tree_sha256"] = tree.hexdigest()
    return info


def _descendants(root: int) -> list[int]:
    """All descendant pids of ``root`` from /proc (Linux; empty elsewhere), children before their parents' siblings."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    children: dict[int, list[int]] = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [root]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def kill_gpu_leftovers(log: Callable[[str], None]) -> list[int]:
    """Kill compute processes still on the GPUs (other than this one) after a timed-out step; returns their pids.

    Without this a hung DDP job would keep its GPU memory and later steps would see out-of-memory errors that the
    benchmark would misread as "does not fit".
    """
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    r = subprocess.run([smi, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=30, check=False)
    pids = sorted({int(x) for x in r.stdout.split() if x.strip().isdigit()} - {os.getpid()})
    for pid in pids:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    if pids:
        log(f"killed GPU leftovers {pids}")
        time.sleep(5)
    return pids


def sha256_file(path: Path) -> str:
    """sha256 hex digest of a file (streamed)."""
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen_committed(st: "Stage", folds: Path) -> None:
    """K03 / X00: the K02 outputs must be the ones committed to the code (``configs/v2/frozen/``), so a later K02
    run in a fresh session cannot replace the draw unnoticed. BLOCKED until the runbook's commit step is done."""
    frozen = st.repo / "configs" / "v2" / "frozen"
    names = ("folds_v2_frozen.json", "dataset_lock.json", "access_policy_frozen.json")
    missing = [n for n in names if not (frozen / n).is_file()]
    if missing:
        st.block(f"K02 outputs {missing} are not committed to configs/v2/frozen/ of the uploaded code: run the runbook step "
                 "'commit the frozen folds' (kaggle_v2.ps1 -Action FreezeCommit) and upload the code again")
    sha = {n: (sha256_file(frozen / n), sha256_file(folds / n)) for n in names}
    st.check("k02_outputs_equal_committed_frozen", all(a == b for a, b in sha.values()),
             {n: {"committed": a[:16], "k02_output": b[:16]} for n, (a, b) in sha.items()})


def find_repo() -> Path:
    """The dmgcd code: ``DMGCD_REPO`` env, else the only code tree under the inputs copied to /tmp.

    A code tree is a ``pyproject.toml`` with ``src/dmgcd/`` and ``CODE_VERSION.json`` next to it; the folder name is not
    used because Kaggle may unpack the zipped dataset with or without its ``dmgcd/`` folder.
    """
    if os.environ.get("DMGCD_REPO"):
        return Path(os.environ["DMGCD_REPO"])
    hits = sorted(h for h in glob.glob(str(input_root() / "**" / "pyproject.toml"), recursive=True)
                  if (Path(h).parent / "src" / "dmgcd").is_dir() and (Path(h).parent / "CODE_VERSION.json").is_file())
    if len(hits) != 1:
        raise StageBlocked(f"dmgcd code: expected exactly one code tree under {input_root()}, found {hits} "
                           "(attach the private dataset dmgcd-code once)")
    src = Path(hits[0]).parent
    dst = Path("/tmp/dmgcd")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return dst


def input_root() -> Path:
    """Root of the attached inputs: ``/kaggle/input`` (``DMGCD_KAGGLE_INPUT`` overrides it for local dry runs)."""
    return Path(os.environ.get("DMGCD_KAGGLE_INPUT", "/kaggle/input"))


def find_input_dir(marker: str, *, stage: str | None = None, search_root: Path | None = None) -> Path | None:
    """Directory of the newest file named ``marker`` under the inputs (optionally next to a report of ``stage``)."""
    search_root = search_root or input_root()
    hits = sorted(glob.glob(str(search_root / "**" / marker), recursive=True))
    if stage is not None:
        hits = [h for h in hits if _stage_of_tree(Path(h)) == stage]
    return Path(hits[-1]).parent if hits else None


def _stage_of_tree(p: Path) -> str | None:
    for parent in p.parents:
        rep = parent / "stage_report.json"
        if rep.is_file():
            try:
                return json.loads(rep.read_text(encoding="utf-8")).get("stage")
            except (OSError, json.JSONDecodeError):
                return None
    return None


def main_wrapper(name: str, body: Callable[[Stage], dict[str, Any] | None], out: Path | None = None) -> int:
    """Run ``body(stage)``; any exception is recorded; exit code 0 for PASS, 10 FAIL, 20 BLOCKED (never 0 otherwise)."""
    out = out or Path(os.environ.get("DMGCD_STAGE_OUT", f"/kaggle/working/{name.lower()}"))
    try:
        repo = find_repo()
    except StageBlocked as exc:
        st = Stage(name, out, Path("/tmp"))
        st.blocked.append(str(exc))
        st.finish()
        return 20
    st = Stage(name, out, repo)
    extra = None
    try:
        extra = body(st)
    except StageBlocked as exc:
        st.log(f"BLOCKED: {exc}")
    except Exception as exc:  # noqa: BLE001 - recorded as a failed required check
        st.check("stage_body", False, {"exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]})
    v = st.finish(extra)
    return {"PASS": 0, "FAIL": 10, "BLOCKED": 20}[v]


if __name__ == "__main__":
    sys.exit("stage_lib is a library; run one of k00_env.py, k01_data.py, k02_folds.py, k03_pipeline.py, x00_gpu.py")
