"""CPU tests of the Kaggle stage runtime (tools/kaggle/v2): timeouts kill whole process trees, BOM-tolerant code
identity, the X00 wall limit embedded in the generated notebook, and the committed-frozen-folds gate of K03 / X00."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kaggle" / "v2"))

from stage_lib import Stage, StageBlocked, check_frozen_committed, code_identity  # noqa: E402


def _alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    return stat.is_file() and stat.read_text().split()[2] != "Z"


@pytest.mark.skipif(not Path("/proc").is_dir() or not hasattr(os, "killpg"), reason="Linux process tree (Kaggle) only")
def test_timeout_kills_grandchildren_in_their_own_session(tmp_path: Path) -> None:
    """torch.distributed.run starts workers with start_new_session=True; a timed-out step must not leave them alive."""
    st = Stage("K00", tmp_path / "out", ROOT)
    pidfile = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time; "
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True); "
            f"open({str(pidfile)!r}, 'w').write(str(p.pid)); time.sleep(120)")
    t0 = time.time()
    assert st.run("hang", [sys.executable, "-c", code], timeout_s=3) is None
    assert time.time() - t0 < 60
    gpid = int(pidfile.read_text())
    time.sleep(0.5)
    assert not _alive(gpid)
    ev = st.checks[-1]["evidence"]
    assert st.checks[-1]["status"] == "FAIL" and gpid in ev["killed_descendants"]


def test_code_identity_tolerates_bom(tmp_path: Path) -> None:
    """Windows PowerShell 5.1 writes UTF-8 with BOM; the stage report must still name the uploaded commit."""
    (tmp_path / "CODE_VERSION.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"commit": "abc123"}).encode())
    assert code_identity(tmp_path)["commit"] == "abc123"


def test_x00_notebook_embeds_wall_limit_and_reads_bom(tmp_path: Path) -> None:
    gen = ROOT / "tools" / "kaggle" / "v2" / "make_kernels_v2.py"
    r = subprocess.run([sys.executable, str(gen), "--owner", "tester", "--out", str(tmp_path), "--only", "X00", "--x00-wall-s", "1440"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert not (tmp_path / "K00").exists()
    nb = json.loads((tmp_path / "X00" / "dmgcd-v2-x00-gpu.ipynb").read_text(encoding="utf-8"))
    setup = "".join(nb["cells"][1]["source"])
    assert "os.environ['DMGCD_X00_WALL_S'] = '1440'" in setup and "encoding='utf-8-sig'" in setup
    compile(setup, "setup", "exec")
    bad = subprocess.run([sys.executable, str(gen), "--owner", "tester", "--out", str(tmp_path), "--x00-wall-s", "9000"],
                         capture_output=True, text=True, check=False)
    assert bad.returncode != 0
    r = subprocess.run([sys.executable, str(gen), "--owner", "tester", "--out", str(tmp_path / "all")], capture_output=True, text=True,
                       check=False)
    k00 = "".join(json.loads((tmp_path / "all" / "K00" / "dmgcd-v2-k00-env.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"])
    assert "DMGCD_X00_WALL_S" not in k00


def test_k03_x00_need_the_committed_frozen_folds(tmp_path: Path) -> None:
    repo, folds = tmp_path / "repo", tmp_path / "k02"
    folds.mkdir()
    names = ("folds_v2_frozen.json", "dataset_lock.json", "access_policy_frozen.json")
    for n in names:
        (folds / n).write_text(json.dumps({"n": n}), encoding="utf-8")
    st = Stage("K03", tmp_path / "out", repo)
    with pytest.raises(StageBlocked):
        check_frozen_committed(st, folds)
    frozen = repo / "configs" / "v2" / "frozen"
    frozen.mkdir(parents=True)
    for n in names:
        (frozen / n).write_bytes((folds / n).read_bytes())
    check_frozen_committed(st, folds)
    assert st.checks[-1]["status"] == "PASS"
    (frozen / "dataset_lock.json").write_text("{}", encoding="utf-8")
    check_frozen_committed(st, folds)
    assert st.checks[-1]["status"] == "FAIL"
