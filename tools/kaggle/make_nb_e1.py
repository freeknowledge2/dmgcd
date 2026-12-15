"""Build dmgcd_e1.ipynb: experiment E1 of RESEARCH_PROTOCOL.md 1.1 on Kaggle (one T4, inference only, ~0.5 h).

The published BRIGHT UNet (Zenodo 15349462) is evaluated on the same official test tiles as G2 round 0, and
``python -m dmgcd.gates e1`` takes the pre-registered decision (INVALID / COMPOSITION / PIPELINE_GAP / MIXED).

Inputs: dmgcd-code (with dmgcd.bright_reference), bright-tiles-512-v1 (frozen), bright-tiles-512-v1-buffer418; optionally
the output of the G2 session (runs/A_official_s0/per_tile_counts_last.parquet) for the paired Δ = reference − round 0.
GPU T4, internet on (pip install, Zenodo download into /tmp, never into /kaggle/working).

Cells:
  1. setup: code copy + pip, input discovery, helpers;
  2. dmgcd.data.merge_tiles + dmgcd.data.official_split (identical to the G2 notebook) -> official test_iid manifest;
  3. python -m dmgcd.bright_reference fetch (Zenodo REST listing, md5 check, licence id into weights_source.json);
  4. python -m dmgcd.bright_reference eval --allow-restricted-eval --require-gpu on test_iid;
  5. python -m dmgcd.gates e1 (with --ours when the G2 round 0 per-tile counts are mounted);
  6. summary (exit codes, session time, decision).

Usage: python tools/kaggle/make_nb_e1.py [--out <file.ipynb>]
"""
import json
import sys
from pathlib import Path

SETUP = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
W = Path('/kaggle/working')
OUT = W / 'e1'
OFFICIAL = W / 'official'
MERGED = W / 'tiles_official'
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
for mod in ('bright_reference.py', 'models/bright_unet.py', 'gates.py', 'data/official_split.py', 'data/merge_tiles.py'):
    assert (REPO / 'src' / 'dmgcd' / mod).exists(), f'dmgcd-code input lacks src/dmgcd/{mod}: upload the protocol 1.1 version'
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
supp = sorted(glob.glob('/kaggle/input/**/tiles_buffer418/manifest_tiles.parquet', recursive=True))
assert supp, 'bright-tiles-512-v1-buffer418 is not mounted (add it as an input)'
SUPP = Path(supp[0]).parent
ours = sorted(glob.glob('/kaggle/input/**/runs/A_official_s0/per_tile_counts_last.parquet', recursive=True))
OURS = Path(ours[0]).parent if ours else None
print('code', src, '| tiles', TILES, '| buffer418', SUPP, '| G2 round 0', OURS)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
CODES = {}

def elapsed_h():
    return (time.time() - T0) / 3600.0

def run(name, args, **kw):
    """Run ``python -m <args>`` in the foreground; print the tail of its output."""
    t = time.time()
    p = subprocess.run([sys.executable, '-m', *args], cwd=REPO, env=ENV, capture_output=True, text=True, **kw)
    CODES[name] = p.returncode
    print(f'===== {name}: exit={p.returncode} ({(time.time() - t) / 60:.1f} min, session {elapsed_h():.2f} h)')
    print((p.stdout + p.stderr)[-3000:])
    return p.returncode
'''

OFFICIAL_SPLIT = r'''
if not (MERGED / 'merge_report.json').exists():
    run('merge_tiles', ['dmgcd.data.merge_tiles', '--main', str(TILES), '--extra', str(SUPP), '--out', str(MERGED)])
run('official_split', ['dmgcd.data.official_split', '--manifest', str(MERGED / 'manifest_tiles.parquet'), '--min-coverage', '0.9', '--out', str(OFFICIAL)])
cov = json.loads((OFFICIAL / 'coverage.json').read_text())
shutil.copy(OFFICIAL / 'coverage.json', OUT / 'coverage.json')
for s, v in cov['per_split'].items():
    print(f"{s:9s} tiles {v['n_tiles']:6d}  coverage {v['coverage']:.1%} of {v['listed_in_tiled_events']} listed images in tiled events")
assert all(v['coverage'] >= 0.9 for v in cov['per_split'].values()), 'official split coverage below 0.9'
MANIFEST = OFFICIAL / 'manifest_tiles_official.parquet'
assert MANIFEST.exists()
'''

FETCH = r'''
# Weights go to /tmp (not /kaggle/working): only weights_source.json and zenodo_files.json are kept as output.
code = run('fetch', ['dmgcd.bright_reference', 'fetch', '--dest', '/tmp/bright_weights', '--out', str(OUT / 'fetch')])
if code != 0:
    print((OUT / 'fetch' / 'zenodo_files.json').read_text() if (OUT / 'fetch' / 'zenodo_files.json').exists() else 'no listing')
    raise SystemExit('fetch failed: pick the file with --file / --member from the listing above and re-run')
SRC = json.loads((OUT / 'fetch' / 'weights_source.json').read_text())
print('weights', SRC['file'], SRC['member'], '| licence', SRC['license'], '| sha256', SRC['sha256'])
'''

EVAL = r'''
run('eval_reference', ['dmgcd.bright_reference', 'eval', '--weights', SRC['weights'], '--tiles-root', str(MERGED), '--manifest', str(MANIFEST),
                       '--split', 'test_iid', '--batch-size', '8', '--num-workers', '4', '--require-gpu', '--allow-restricted-eval',
                       '--out', str(OUT / 'reference')])
print(json.dumps(json.loads((OUT / 'reference' / 'metrics.json').read_text())['pooled'], indent=1))
'''

DECIDE = r'''
args = ['dmgcd.gates', 'e1', '--reference', str(OUT / 'reference' / 'per_tile.parquet'), '--out', str(OUT / 'decision')]
if OURS is not None:
    args += ['--ours', str(OURS), '--checkpoint', 'last']
run('decision_e1', args)
dec = json.loads((OUT / 'decision' / 'decision.json').read_text()) if (OUT / 'decision' / 'decision.json').exists() else {}
print((OUT / 'decision' / 'e1_report.md').read_text() if (OUT / 'decision' / 'e1_report.md').exists() else 'no report')
'''

SUMMARY = r'''
size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e9
(OUT / 'summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round(elapsed_h(), 3), 'size_GB': round(size, 3),
                                              'e1_decision': dec.get('decision'), 'paired_with_g2_round0': OURS is not None}, indent=1))
print('codes', CODES, '| session', round(elapsed_h(), 2), 'h')
print('E1 DECISION:', dec.get('decision'))
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP, OFFICIAL_SPLIT, FETCH, EVAL, DECIDE, SUMMARY]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# dmgcd - experiment E1 (protocol 1.1): published BRIGHT UNet on the dmgcd official test tiles\n",
            "Accelerator: GPU T4, Internet: On. Inputs: dmgcd-code (protocol 1.1), bright-tiles-512-v1, bright-tiles-512-v1-buffer418, ",
            "optionally the G2 session output. Inference only (~0.5 h); the pre-registered decision is written to /kaggle/working/e1."]},
        *[code(c) for c in CELLS],
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_e1.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
