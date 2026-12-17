"""kaggle_v2.ps1 under PowerShell 7 with a fake ``kaggle`` executable (AUD-05 quota ledger, AUD-08 gate freshness).

These tests exercise the script's own logic only. They do NOT validate Kaggle's real quota accounting (update delay,
billing multiplier of GPU T4 x2) nor Windows PowerShell 5.1: both remain to be validated on the owner's machine
("mechanizm oczekujący na walidację środowiskową"). Skipped when ``pwsh`` is not installed.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import stat
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PS1 = ROOT / "tools" / "kaggle" / "v2" / "kaggle_v2.ps1"
pytestmark = pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh (PowerShell 7) not installed")

FAKE = r'''#!/usr/bin/env python3
"""Fake kaggle CLI: state in $FAKE_KAGGLE_DIR (quota_seq: one 'used,refreshAt' per call, the last one sticky;
status: text of `kernels status`; push_rc: exit code of `kernels push`)."""
import os, sys
from pathlib import Path
d = Path(os.environ["FAKE_KAGGLE_DIR"])
with (d / "calls.log").open("a") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\n")
a = sys.argv[1:3]
if a == ["quota", "-v"]:
    seq = (d / "quota_seq").read_text().split()
    used, refresh = seq[0].split(",")
    if len(seq) > 1:
        (d / "quota_seq").write_text("\n".join(seq[1:]))
    print("Warning: Looks like you're using an outdated API Version", file=sys.stderr)
    print(f"resource,used,remaining,total,refreshAt\nGPU,{used}h,{30 - float(used):.1f}h,30.0h,{refresh}")
elif a == ["kernels", "status"]:
    st = (d / "status").read_text().strip() if (d / "status").exists() else ""
    if not st:
        print("404 Client Error: Not Found", file=sys.stderr); sys.exit(1)
    print(f'{sys.argv[3]} has status "{st}"')
elif a == ["kernels", "push"]:
    rc = int((d / "push_rc").read_text()) if (d / "push_rc").exists() else 0
    print("Kernel version 1 successfully pushed" if rc == 0 else "500 Server Error", file=sys.stdout if rc == 0 else sys.stderr)
    sys.exit(rc)
else:
    print("ok")
'''


def _now(offset_s: float = 0.0) -> str:
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=offset_s)).isoformat(timespec="milliseconds")


@pytest.fixture()
def env(tmp_path: Path) -> dict:
    fb = tmp_path / "bin"
    fb.mkdir()
    (fb / "kaggle").write_text(FAKE)
    (fb / "py").write_text(f'#!/bin/sh\nshift\nexec "{sys.executable}" "$@"\n')
    for f in fb.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "state"
    state.mkdir()
    (state / "quota_seq").write_text("2.7,2026-12-20")
    root = tmp_path / "stage"
    subprocess.run([sys.executable, str(ROOT / "tools" / "kaggle" / "v2" / "make_kernels_v2.py"), "--owner", "tester", "--out",
                    str(root / "kernels")], check=True, capture_output=True)
    return {"root": root, "state": state, "env": {**os.environ, "PATH": f"{fb}{os.pathsep}{os.environ['PATH']}", "FAKE_KAGGLE_DIR": str(state)}}


def ps(e: dict, action: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", str(PS1), "-Action", action, "-Owner", "tester",
                           "-Repo", str(ROOT), "-StageRoot", str(e["root"]), *args], capture_output=True, text=True, env=e["env"], timeout=300)


def put_report(e: dict, stage: str, *, verdict: str = "PASS", finished_offset_s: float = 5.0, prev: dict | None = None,
               pushed_offset_s: float = 0.0, schema: str = "dmgcd.kaggle_stage_report/2", elapsed_s: float = 1800.0) -> str:
    d = e["root"] / "reports" / stage
    out = d / "output" / stage.lower()
    out.mkdir(parents=True, exist_ok=True)
    (d / "push.json").write_text(json.dumps({"stage": stage, "pushed_utc": _now(pushed_offset_s), "args": "test"}))
    rid = uuid.uuid4().hex
    (out / "stage_report.json").write_text(json.dumps({
        "schema": schema, "stage": stage, "verdict": verdict, "run_id": rid, "finished": _now(finished_offset_s), "elapsed_s": elapsed_s,
        "facts": {"previous_stages": {k: {"run_id": v} for k, v in (prev or {}).items()}}}))
    return rid


def chain(e: dict, upto: str) -> dict:
    ids: dict = {}
    for s in ("K00", "K01", "K02", "K03"):
        if s == upto:
            break
        ids[s] = put_report(e, s, prev=dict(ids))
    return ids


def ledger(e: dict) -> list:
    return json.loads((e["root"] / "x00_spend.json").read_text())


# ------------------------------------------------------------------ AUD-08 gate
def test_gate_refuses_stale_report_and_accepts_fresh(env: dict) -> None:
    put_report(env, "K00", finished_offset_s=-60)  # report finished before our last push: from an earlier version
    r = ps(env, "Gate", "-Stage", "K01")
    assert r.returncode != 0 and "stale report" in r.stdout + r.stderr
    put_report(env, "K00")
    assert ps(env, "Gate", "-Stage", "K01").returncode == 0


def test_gate_refuses_newer_fail_old_schema_and_other_chain(env: dict) -> None:
    put_report(env, "K00", verdict="FAIL")  # Fetch replaced the earlier PASS with the newer FAIL
    r = ps(env, "Gate", "-Stage", "K01")
    assert r.returncode != 0 and "verdict is FAIL" in r.stdout + r.stderr
    put_report(env, "K00", schema="dmgcd.kaggle_stage_report/1")
    assert "re-run K00" in (lambda r: r.stdout + r.stderr)(ps(env, "Gate", "-Stage", "K01"))
    ids = chain(env, "K02")
    assert ps(env, "Gate", "-Stage", "K02").returncode == 0
    put_report(env, "K00")  # K00 re-run later: K01 was made from the previous K00 run
    r = ps(env, "Gate", "-Stage", "K02")
    assert r.returncode != 0 and "different chains" in r.stdout + r.stderr and ids["K00"] in r.stdout + r.stderr


# ------------------------------------------------------------------ AUD-05 ledger
def _x00_ready(env: dict) -> None:
    chain(env, "X00")


def test_ledger_reservation_measurement_and_late_billing(env: dict) -> None:
    _x00_ready(env)
    r = ps(env, "Push", "-Stage", "X00")
    assert r.returncode == 0, r.stdout + r.stderr
    (e,) = ledger(env)
    assert e["state"] == "reserved" and e["push"] == "pushed" and e["reserved_quota_h"] == 2.0 and e["timeout_s"] == 3600
    # session still running -> measurement refused, reservation kept, second push refused
    (env["state"] / "status").write_text("KernelWorkerStatus.RUNNING")
    r = ps(env, "X00Quota", "-SettleMinutes", "0")
    assert r.returncode == 3 and "not finished" in r.stdout + r.stderr and ledger(env)[0]["state"] == "reserved"
    r = ps(env, "Push", "-Stage", "X00")
    assert r.returncode != 0 and "no second X00" in r.stdout + r.stderr
    # finished, fresh report, quota settled in the same period -> accepted
    (env["state"] / "status").write_text("KernelWorkerStatus.COMPLETE")
    put_report(env, "X00", pushed_offset_s=-3600, elapsed_s=1800)
    (env["state"] / "quota_seq").write_text("3.9,2026-12-20\n3.9,2026-12-20")
    r = ps(env, "X00Quota", "-SettleMinutes", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    (e,) = ledger(env)
    assert e["state"] == "measured" and e["measured_quota_h"] == 1.2
    r = ps(env, "X00Quota", "-SettleMinutes", "0")
    assert r.returncode != 0 and "double count" in r.stdout + r.stderr
    # billing that appears later is added to that run before the next push: 2.0 - (1.2 + 0.1) = 0.7 h -> 1260 s at x2
    (env["state"] / "quota_seq").write_text("4.0,2026-12-20")
    r = ps(env, "Push", "-Stage", "X00")
    assert r.returncode == 0, r.stdout + r.stderr
    es = ledger(env)
    assert es[0]["late_billing_h"] == 0.1 and es[1]["timeout_s"] == 1260 and es[1]["reserved_quota_h"] == 0.7


@pytest.mark.parametrize("quota_seq,reason", [
    ("3.0,2026-12-20\n3.4,2026-12-20", "still changing"),
    ("0.4,2026-12-27\n0.4,2026-12-27", "renewed"),
    ("2.5,2026-12-20\n2.5,2026-12-20", "negative quota delta"),
    ("2.9,2026-12-20\n2.9,2026-12-20", "billing not yet visible"),
])
def test_measurement_refused_keeps_reservation(env: dict, quota_seq: str, reason: str) -> None:
    _x00_ready(env)
    assert ps(env, "Push", "-Stage", "X00").returncode == 0
    (env["state"] / "status").write_text("KernelWorkerStatus.COMPLETE")
    put_report(env, "X00", pushed_offset_s=-3600, elapsed_s=1800)
    (env["state"] / "quota_seq").write_text(quota_seq)
    r = ps(env, "X00Quota", "-SettleMinutes", "0")
    assert r.returncode == 3 and reason in r.stdout + r.stderr
    (e,) = ledger(env)
    assert e["state"] == "reserved" and e["reserved_quota_h"] == 2.0
    r = ps(env, "Push", "-Stage", "X00")
    assert r.returncode != 0 and "budget exhausted" in r.stdout + r.stderr


def test_failed_push_stays_reserved_and_delta_above_reservation_counts(env: dict) -> None:
    _x00_ready(env)
    (env["state"] / "push_rc").write_text("1")
    r = ps(env, "Push", "-Stage", "X00", "-X00QuotaHours", "1.0")
    assert r.returncode != 0
    (e,) = ledger(env)
    assert e["push"] == "failed_or_unknown" and e["state"] == "reserved" and e["reserved_quota_h"] == 1.0
    # the CLI failed but Kaggle may have started it anyway: the larger measured delta is kept even when not accepted
    (env["state"] / "status").write_text("KernelWorkerStatus.RUNNING")
    (env["state"] / "quota_seq").write_text("4.1,2026-12-20\n4.2,2026-12-20")
    r = ps(env, "X00Quota", "-SettleMinutes", "0", "-X00QuotaHours", "1.0")
    assert r.returncode == 3 and ledger(env)[0]["reserved_quota_h"] == 1.5
    assert "exceeds the budget" in r.stdout + r.stderr
