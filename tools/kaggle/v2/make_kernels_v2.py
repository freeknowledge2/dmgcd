"""Generate the five private Kaggle notebooks of DMGCD 2.0 Phase 02 (K00, K01, K02, K03, X00) with their metadata.

``python tools/kaggle/v2/make_kernels_v2.py --owner <kaggle-username> --out <dir>``

Each ``<dir>/<stage>/`` holds ``kernel-metadata.json`` and the notebook; push it with
``kaggle kernels push -p <dir>/<stage> [-t <seconds>]`` (see KAGGLE_RUNBOOK_V2.md / kaggle_v2.ps1) or upload the
notebook in the web UI and attach the same inputs. Notebooks are always private (``is_private: true``); the outputs of
K01 hold BRIGHT imagery and must never become public. Inputs: the private dataset ``<owner>/dmgcd-code`` and the
outputs of the previous stage notebooks (``kernel_sources``), so each stage sees the reports of its predecessors and
refuses to start without their PASS. No credential is read or written by the notebooks.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STAGES = {
    "K00": {"slug": "dmgcd-v2-k00-env", "title": "dmgcd v2 k00 env", "script": "k00_env.py", "gpu": False, "internet": True, "prev": [],
            "what": "Environment & Access Validation (CPU): versions, disk, RAM, read access to the pinned BRIGHT revision and to the "
                    "encoder weights, fast CPU tests of the v2 code."},
    "K01": {"slug": "dmgcd-v2-k01-data", "title": "dmgcd v2 k01 data", "script": "k01_data.py", "gpu": False, "internet": True, "prev": ["K00"],
            "what": "Dataset Download & Integrity Verification (CPU): plan from archive directories, R-core-only extraction of the "
                    "original 1024 GeoTIFFs from HF Kullervo/BRIGHT @46f202d9, validation, DATASET_MANIFEST.json, composition.csv."},
    "K02": {"slug": "dmgcd-v2-k02-folds", "title": "dmgcd v2 k02 folds", "script": "k02_folds.py", "gpu": False, "internet": False,
            "prev": ["K00", "K01"],
            "what": "Dataset Manifest & Fold Assignment (CPU): manifest integrity, ONE pre-registered fold draw (requires the owner's "
                    "approval of the pre-registration and of amendments A1-A3), dataset lock, frozen access policy."},
    "K03": {"slug": "dmgcd-v2-k03-pipeline", "title": "dmgcd v2 k03 pipeline", "script": "k03_pipeline.py", "gpu": False, "internet": True,
            "prev": ["K00", "K01", "K02"],
            "what": "Model & Training Pipeline Validation (CPU): encoder weights fetch and load, v2 CPU tests, real-data smoke "
                    "training of B-REDUCED / M1 / M2 with interrupt + resume, evaluation, fold-B refusals."},
    "X00": {"slug": "dmgcd-v2-x00-gpu", "title": "dmgcd v2 x00 gpu", "script": "x00_gpu.py", "gpu": True, "internet": False,
            "prev": ["K00", "K01", "K02", "K03"],
            "what": "GPU Validation & Performance Benchmark (GPU T4 x2, hard limit: push with -t from the runbook): micro-batch fit, "
                    "1 GPU vs DDP, loader, end-to-end smoke with resume, DDP evaluation parity, VRAM, utilisation."},
}

SETUP = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
T0 = time.time()
hits = sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))
assert hits, 'dmgcd code not found: attach the private dataset <owner>/dmgcd-code as an input'
REPO = Path('/tmp/dmgcd')
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(os.path.dirname(hits[0]), REPO)
print('code', hits[0], json.loads((REPO / 'CODE_VERSION.json').read_text()) if (REPO / 'CODE_VERSION.json').exists() else 'no CODE_VERSION.json')
NEED_PIP = __NEED_PIP__
if NEED_PIP:
    try:
        import rasterio  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rasterio>=1.3'], check=True)
os.environ.update({'DMGCD_REPO': str(REPO), 'PYTHONPATH': str(REPO / 'src'), 'PYTHONUNBUFFERED': '1'})
'''

RUN = r'''
STAGE = '__STAGE__'
out = Path('/kaggle/working') / STAGE.lower()
p = subprocess.Popen([sys.executable, str(REPO / 'tools' / 'kaggle' / 'v2' / '__SCRIPT__')], cwd=REPO, env=os.environ,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='')
code = p.wait()
rep = json.loads((out / 'stage_report.json').read_text())
print('=' * 80)
print(f"{STAGE} VERDICT: {rep['verdict']}  (exit {code}, {(time.time() - T0) / 60:.1f} min)")
for c in rep['checks']:
    if c['status'] != 'PASS':
        print(f"  {c['status']:7s} {c['name']}: {str(c['evidence'])[:300]}")
for b in rep['blocked_reasons']:
    print('  BLOCKED:', b)
print('Next stage only after the owner reads this report (verdict must be PASS).')
'''


def _cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}


def notebook(stage: str) -> dict:
    s = STAGES[stage]
    acc = "GPU T4 x2" if s["gpu"] else "None (CPU)"
    md = (f"# DMGCD 2.0 Phase 02 - {stage}\n\n{s['what']}\n\n"
          f"- Accelerator: **{acc}**; Internet: **{'On' if s['internet'] else 'Off'}**; keep this notebook **private**.\n"
          f"- Inputs: dataset `dmgcd-code` (private)" + "".join(f", output of `{STAGES[p]['slug']}`" for p in s["prev"]) + ".\n"
          "- Output: `/kaggle/working/" + stage.lower() + "/stage_report.json` (verdict PASS / FAIL / BLOCKED) and `stage_log.txt`.\n"
          "- Do not edit the code cells; only the inputs and settings above are configured.\n")
    setup = SETUP.replace("__NEED_PIP__", "True" if stage in ("K00", "K01", "K03") else "False")
    run = RUN.replace("__STAGE__", stage).replace("__SCRIPT__", s["script"])
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)}, _cell(setup), _cell(run)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def metadata(stage: str, owner: str) -> dict:
    s = STAGES[stage]
    assert re.fullmatch(r"[a-z0-9-]+", s["slug"]) and s["slug"] == s["title"].replace(" ", "-")
    return {"id": f"{owner}/{s['slug']}", "title": s["title"], "code_file": f"{s['slug']}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true" if s["gpu"] else "false",
            "enable_internet": "true" if s["internet"] else "false", "machine_shape": "NvidiaTeslaT4" if s["gpu"] else "",
            "dataset_sources": [f"{owner}/dmgcd-code"], "competition_sources": [],
            "kernel_sources": [f"{owner}/{STAGES[p]['slug']}" for p in s["prev"]], "model_sources": []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--owner", required=True, help="Kaggle username (owner of dmgcd-code and the notebooks)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.owner):
        raise SystemExit(f"invalid Kaggle username {a.owner!r}")
    for stage, s in STAGES.items():
        d = a.out / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{s['slug']}.ipynb").write_text(json.dumps(notebook(stage), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(metadata(stage, a.owner), indent=1), encoding="utf-8")
        print(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
