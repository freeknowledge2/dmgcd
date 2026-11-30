"""Build dmgcd_stage5.ipynb: Stage 5 evaluation of the Stage 4 runs on Kaggle 2xT4 (Save & Run All).

Inputs: dmgcd-code (with the Stage 5 modules: dmgcd.eval, calibration, error_analysis, stress, codec_check),
bright-tiles-512-v1, the output of notebook19ae978b67 version 2 (runs/A_r34_s{0,1,2}, B_s{0,1,2}, A_noshift_s0
with best.pt and last.pt). GPU T4 x2, internet on (pip install of the package).

Nothing is trained. Every step writes to /kaggle/working/stage5/<step>; dmgcd.eval skips splits whose results
are fresh, so a re-run after a session kill continues where it stopped. Two processes run in parallel (one per
GPU): A runs on cuda:0, B runs on cuda:1.

Cells:
  1. setup: code copy + pip, input discovery (tiles, runs of notebook19ae978b67), helpers;
  2. prewarm of val_iid, test_iid, ood_test (cold Kaggle reads);
  3. eval best.pt, all seeds: A_r34 | B (+ A_noshift) on val_iid, test_iid, ood_test -> summary_seeds.csv;
  4. eval last.pt, all seeds (Stage 4: the val_iid selection is noisy, both are reported);
  5. calibration (fit val_iid) of every A_r34 / B seed, then eval with the temperature on test_iid, ood_test;
  6. eval with TTA (A_r34 | B, all seeds, test_iid + ood_test);
  7. error galleries of A_r34_s0 and B_s0 on ood_test and test_iid (top 30);
  8. stress curves: A_r34 s0-s2 + A_noshift_s0 | B s0-s2 on test_iid, ood_test (1500 tiles each);
  9. codec check (NOT_APPLICABLE expected: the tiles are PNG);
 10. summary (key tables printed, sizes).

Usage: python tools/kaggle/make_nb_stage5.py [--out <file.ipynb>]
"""
import json
import sys
from pathlib import Path

SETUP = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
W = Path('/kaggle/working')
OUT = W / 'stage5'
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
for mod in ('eval.py', 'calibration.py', 'error_analysis.py', 'stress.py', 'codec_check.py', 'tolerant.py', 'components.py'):
    assert (REPO / 'src' / 'dmgcd' / mod).exists(), f'dmgcd-code input lacks src/dmgcd/{mod}: upload the Stage 5 version'
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
RUNS = sorted({Path(f).parent.parent for f in glob.glob('/kaggle/input/**/runs/*/best.pt', recursive=True)
               if (Path(f).parent / 'last.pt').exists()})
assert len(RUNS) == 1, f'expected one runs/ directory with checkpoints among the inputs, found {RUNS}'
RUNS = RUNS[0]
NAMES = sorted(d.name for d in RUNS.iterdir() if (d / 'best.pt').exists())
print('code', src, '| tiles', TILES, '| runs', RUNS, NAMES)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
A = [n for n in NAMES if n.startswith('A_r34_s')]
B = [n for n in NAMES if n.startswith('B_s')]
NOSHIFT = [n for n in NAMES if n.startswith('A_noshift_s')]
COMMON = ['--tiles-root', str(TILES), '--num-workers', '2', '--procs-per-node', '2']
CODES = {}

def elapsed_h():
    return (time.time() - T0) / 3600.0

def start(name, args, gpu):
    """Start ``python -m <args>`` on one GPU; output -> stage5/logs/<name>.log."""
    (OUT / 'logs').mkdir(exist_ok=True)
    fh = open(OUT / 'logs' / f'{name}.log', 'w', encoding='utf-8')
    p = subprocess.Popen([sys.executable, '-m', *args, '--device', f'cuda:{gpu}'], cwd=REPO, env=ENV, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return name, p, fh, time.time()

def wait(*procs):
    """Wait for started processes; print the tail of each log."""
    for name, p, fh, t0 in procs:
        code = p.wait()
        fh.close()
        CODES[name] = code
        tail = (OUT / 'logs' / f'{name}.log').read_text(encoding='utf-8', errors='replace').splitlines()[-14:]
        print(f'===== {name}: exit={code} ({(time.time() - t0) / 60:.1f} min, session {elapsed_h():.2f} h)')
        print('\n'.join(tail))

def chain(name, steps, gpu):
    """Run several CLI steps one after another on one GPU (one background shell; a failing step does not stop the
    next one — each step writes its own report.json and the log shows every exit)."""
    (OUT / 'logs').mkdir(exist_ok=True)
    fh = open(OUT / 'logs' / f'{name}.log', 'w', encoding='utf-8')
    cmd = '; '.join(' '.join([sys.executable, '-m', *s, '--device', f'cuda:{gpu}']) for s in steps)
    p = subprocess.Popen(['bash', '-c', cmd], cwd=REPO, env=ENV, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return name, p, fh, time.time()
'''

PREWARM = r'''
p = subprocess.run([sys.executable, '-m', 'dmgcd.data.prewarm', '--tiles', str(TILES), '--out', str(OUT / 'prewarm'),
                    '--splits', 'val_iid,test_iid,ood_test', '--threads', '64'], cwd=REPO, env=ENV, capture_output=True, text=True)
CODES['prewarm'] = p.returncode
print(p.returncode, p.stdout[-1500:], p.stderr[-1500:])
'''

EVAL_BEST = r'''
ev = lambda model, extra: ['dmgcd.eval', '--all-seeds', str(RUNS), '--model', model, '--splits', 'val_iid,test_iid,ood_test',
                           '--out', str(OUT / 'eval'), *COMMON, *extra]
wait(chain('eval_best_A', [ev('A_r34', []), ev('A_noshift', [])], 0), start('eval_best_B', ev('B', []), 1))
'''

EVAL_LAST = r'''
evl = lambda model: ['dmgcd.eval', '--all-seeds', str(RUNS), '--model', model, '--splits', 'val_iid,test_iid,ood_test',
                     '--checkpoint', 'last', '--out', str(OUT / 'eval'), *COMMON]
wait(chain('eval_last_A', [evl('A_r34'), evl('A_noshift')], 0), start('eval_last_B', evl('B'), 1))
'''

CALIB = r'''
def cal_steps(names):
    steps = []
    for n in names:
        steps.append(['dmgcd.calibration', '--run-dir', str(RUNS / n), '--fit-split', 'val_iid', '--eval-splits', 'test_iid,ood_test',
                      '--out', str(OUT / 'calibration'), *COMMON])
        steps.append(['dmgcd.eval', '--run-dir', str(RUNS / n), '--splits', 'test_iid,ood_test', '--temperature',
                      str(OUT / 'calibration' / n / 'temperature.json'), '--out', str(OUT / 'eval_cal'), *COMMON])
    return steps
wait(chain('calib_A', cal_steps(A), 0), chain('calib_B', cal_steps(B), 1))
for n in A + B:
    f = OUT / 'calibration' / n / 'calibration.json'
    if f.exists():
        c = json.loads(f.read_text())
        t = c['temperature']
        e = {s: {h: (round(c['metrics'][s][h]['before']['ECE'], 4), round(c['metrics'][s][h]['after']['ECE'], 4)) for h in ('dmg', 'loc')} for s in c['metrics']}
        print(n, 'T_dmg', round(t['T_dmg'], 3), 'T_loc', round(t['T_loc'], 3), 'ECE before/after', e)
'''

TTA = r'''
evt = lambda model: ['dmgcd.eval', '--all-seeds', str(RUNS), '--model', model, '--splits', 'test_iid,ood_test', '--tta',
                     '--out', str(OUT / 'eval_tta'), *COMMON]
wait(start('tta_A', evt('A_r34'), 0), start('tta_B', evt('B'), 1))
'''

GALLERY = r'''
def gal_steps(n):
    temp = OUT / 'calibration' / n / 'temperature.json'
    t_args = ['--temperature', str(temp)] if temp.exists() else []   # missing when the calibration stopped (exit 8)
    return [['dmgcd.error_analysis', '--run-dir', str(RUNS / n), '--split', s, '--eval-dir', str(OUT / 'eval' / n), '--top-k', '30',
             *t_args, '--tiles-root', str(TILES), '--num-workers', '2', '--out', str(OUT / 'gallery' / n / s)] for s in ('ood_test', 'test_iid')]
wait(chain('gallery_A', gal_steps('A_r34_s0'), 0), chain('gallery_B', gal_steps('B_s0'), 1))
'''

STRESS = r'''
st = lambda names, out: ['dmgcd.stress', '--runs', ','.join(str(RUNS / n) for n in names), '--splits', 'test_iid,ood_test',
                         '--max-tiles', '1500', '--out', str(OUT / out), *COMMON]
wait(start('stress_A', st(A + NOSHIFT, 'stress_A'), 0), start('stress_B', st(B, 'stress_B'), 1))
'''

CODEC = r'''
wait(start('codec_check', ['dmgcd.codec_check', '--run-dir', str(RUNS / A[0]), '--config', 'configs/data_bright.yaml',
                           '--tiles-root', str(TILES), '--out', str(OUT / 'codec_check')], 0))
'''

SUMMARY = r'''
import pandas as pd
pd.set_option('display.width', 200)
for model in ('A_r34', 'B', 'A_noshift'):
    for name in ('summary_seeds.csv', 'summary_seeds_last.csv'):
        f = OUT / 'eval' / model / name
        if f.exists():
            t = pd.read_csv(f)
            print(f'===== {model} {name}')
            print(t[t['metric'].isin(['score', 'F1_dmg', 'F1_r3_building', 'component_F1_building'])][['split', 'metric', 'n', 'mean', 'sd', 'per_seed']].to_string(index=False))
for model in ('A_r34', 'B'):
    f = OUT / 'eval_tta' / model / 'summary_seeds.csv'
    if f.exists():
        t = pd.read_csv(f)
        print(f'===== TTA {model}')
        print(t[t['metric'] == 'score'][['split', 'n', 'mean', 'sd', 'per_seed']].to_string(index=False))
for n in A[:1] + B[:1]:
    f = OUT / 'eval' / n / 'ood_test' / 'metrics_per_event.csv'
    if f.exists():
        print(f'===== {n} ood_test per event')
        print(pd.read_csv(f)[['event', 'n_tiles', 'score', 'score_ci_low', 'score_ci_high', 'F1_dmg', 'F1_r3_building', 'component_F1_building']].to_string(index=False))
for out in ('stress_A', 'stress_B'):
    f = OUT / out / 'report.json'
    if f.exists():
        rep = json.loads(f.read_text())
        shift = rep.get('details', {}).get('shift', {})
        print(f'===== {out}: status {rep["status"]}')
        for model, per in shift.get('per_model', {}).items():
            print(' ', model, {s: (round(v['score_0px'], 4), round(v['score_4px'], 4), round(v['drop_mean'], 4)) for s, v in per.items()})
        for c in shift.get('comparison', []):
            print(' ', c['verdict'])
f = OUT / 'codec_check' / 'report.json'
if f.exists():
    print('codec_check:', json.loads(f.read_text())['status'])
size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e9
(OUT / 'summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round(elapsed_h(), 3), 'size_GB': round(size, 3)}, indent=1))
print('codes', CODES, '| session', round(elapsed_h(), 2), 'h | stage5 output', round(size, 3), 'GB')
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP, PREWARM, EVAL_BEST, EVAL_LAST, CALIB, TTA, GALLERY, STRESS, CODEC, SUMMARY]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# dmgcd - Stage 5: evaluation, calibration, error gallery, stress curves, codec check (2xT4)\n",
            "Accelerator: GPU T4 x2, Internet: On. Inputs: dmgcd-code (Stage 5), bright-tiles-512-v1, notebook19ae978b67 v2 output (runs with checkpoints). ",
            "No training. Outputs in /kaggle/working/stage5."]},
        *[code(c) for c in CELLS],
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_stage5.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
