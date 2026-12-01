"""Build dmgcd_g1.ipynb: research gate G1 (optical-only control) on Kaggle 2xT4 (Save & Run All), see RESEARCH_PROTOCOL.md.

Inputs: dmgcd-code (with dmgcd.gates, dmgcd.research_metrics and input_mode), bright-tiles-512-v1, the output of
notebook19ae978b67 version 2 (runs/A_r34_s{0,1,2}, B_s{0,1,2}, A_noshift_s0 with per_tile_counts*.parquet) and - only
when a previous G1 session was cut - the output of that session (runs/A_optical_only_s{0,1} with last.pt).
GPU T4 x2, internet on (pip install, timm ResNet-34 ImageNet weights).

Cells:
  1. setup: code copy + pip, input discovery, session clock, helpers; the tiles must be mounted at train_A.yaml's path;
  2. G0 baseline on CPU: python -m dmgcd.gates g0 on the Stage 4 runs (last.pt primary, best.pt auxiliary);
  3. SAR scale probe on CPU (300 train tiles) -> which sar_aug_mode is physical (input for G2);
  4. prewarm of train, val_iid, test_iid, ood_test (cold Kaggle reads);
  5. training: configs/train_A_optical_only.yaml, seeds 0 and 1 in parallel (one per GPU, ~3.1 h each), resume auto;
  6. evaluate_run (best + last; val_iid, test_iid, ood_test) of both optical-only runs, one per GPU;
  7. G1 decision: python -m dmgcd.gates g1 (A_r34 s0/s1 vs optical-only s0/s1, last.pt) -> PASS / STOP_I2 /
     INCONCLUSIVE, plus G0 tables with the optical-only model;
  8. summary (exit codes, session time, decision).

Expected GPU time ~3.5 h. Nothing of the Stage 4 runs is retrained or modified.

Usage: python tools/kaggle/make_nb_g1.py [--out <file.ipynb>]
"""
import json
import sys
from pathlib import Path

SETUP = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
SESSION_H = 11.25
W = Path('/kaggle/working')
OUT = W / 'g1'
RUNS = W / 'runs'
OUT.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
for mod in ('gates.py', 'research_metrics.py', 'data/sar_scale_probe.py'):
    assert (REPO / 'src' / 'dmgcd' / mod).exists(), f'dmgcd-code input lacks src/dmgcd/{mod}: upload the research-protocol version'
assert (REPO / 'configs' / 'train_A_optical_only.yaml').exists(), 'dmgcd-code input lacks configs/train_A_optical_only.yaml'
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
import yaml
want_tiles = yaml.safe_load((REPO / 'configs' / 'train_A.yaml').read_text())['tiles_root']
assert str(TILES) == want_tiles, f'tiles mounted at {TILES}, train_A.yaml expects {want_tiles}'
STAGE4 = sorted({Path(f).parent.parent for f in glob.glob('/kaggle/input/**/runs/A_r34_s0/per_tile_counts_last.parquet', recursive=True)})
assert len(STAGE4) == 1, f'expected one Stage 4 runs/ directory with per_tile_counts_last.parquet among the inputs, found {STAGE4}'
STAGE4 = STAGE4[0]
SAR_RUNS = [STAGE4 / f'A_r34_s{s}' for s in (0, 1)]
OPT_RUNS = [RUNS / f'A_optical_only_s{s}' for s in (0, 1)]
print('code', src, '| tiles', TILES, '| stage4 runs', STAGE4, sorted(d.name for d in STAGE4.iterdir() if d.is_dir()))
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

def start(name, args, gpu):
    """Start ``python -m <args>`` on one GPU in the background; output -> g1/logs/<name>.log."""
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
'''

G0 = r'''
run('g0_stage4', ['dmgcd.gates', 'g0', '--runs-root', str(STAGE4), '--models', 'A_r34,B,A_noshift', '--out', str(OUT / 'g0_stage4')])
f = OUT / 'g0_stage4' / 'g0_report.md'
if f.exists():
    print(f.read_text()[:8000])
'''

PROBE = r'''
run('sar_scale_probe', ['dmgcd.data.sar_scale_probe', '--tiles', str(TILES), '--split', 'train', '--max-tiles', '300', '--out', str(OUT / 'sar_scale')])
'''

PREWARM = r'''
run('prewarm', ['dmgcd.data.prewarm', '--tiles', str(TILES), '--out', str(OUT / 'prewarm'), '--splits', 'train,val_iid,test_iid,ood_test',
                '--threads', '64'])
'''

TRAIN = r'''
def previous(name):
    """A cut G1 session's run directory among the inputs (has last.pt but no completed final_report.json)."""
    for f in sorted(glob.glob(f'/kaggle/input/**/runs/{name}/last.pt', recursive=True)):
        return Path(f).parent
    return None

budget = round(SESSION_H - elapsed_h() - 0.75, 2)        # 0.75 h kept for evaluation and the decision
jobs = []
for seed, rd in zip((0, 1), OPT_RUNS):
    done = (rd / 'final_report.json').exists() and json.loads((rd / 'final_report.json').read_text()).get('status') == 'completed'
    if done:
        print(rd.name, 'already completed')
        continue
    spec = f'--config configs/train_A_optical_only.yaml --run-dir {rd} --seed {seed} --time-budget-h {budget}'
    prev = previous(rd.name)
    spec += f' --resume-from-input {prev}' if prev is not None and not (rd / 'last.pt').exists() else ' --resume auto'
    jobs.append(spec)
print('training budget', budget, 'h; jobs', jobs)
if len(jobs) == 2:
    run('train_optical_only', ['dmgcd.launch_two', '--job', jobs[0], '--job', jobs[1], '--out', str(OUT / 'launch'), '--poll-s', '30'])
elif len(jobs) == 1:
    run('train_optical_only', ['dmgcd.train', *jobs[0].split(), '--device', 'cuda:0', '--num-workers', '2', '--procs-per-node', '1'])
for rd in OPT_RUNS:
    f = rd / 'final_report.json'
    print(rd.name, json.loads(f.read_text()).get('status') if f.exists() else 'no final_report.json')
'''

EVAL = r'''
ready = [rd for rd in OPT_RUNS if (rd / 'final_report.json').exists() and json.loads((rd / 'final_report.json').read_text()).get('status') == 'completed']
ev = lambda rd: ['dmgcd.evaluate_run', '--run-dir', str(rd), '--checkpoints', 'best,last', '--splits', 'val_iid,test_iid,ood_test',
                 '--num-workers', '2', '--procs-per-node', '2']
wait(*[start(f'eval_{rd.name}', ev(rd), gpu) for gpu, rd in enumerate(ready)])
'''

DECIDE = r'''
if all((rd / 'per_tile_counts_last.parquet').exists() for rd in OPT_RUNS):
    run('g1', ['dmgcd.gates', 'g1', '--sar', ','.join(map(str, SAR_RUNS)), '--optical', ','.join(map(str, OPT_RUNS)), '--checkpoint', 'last',
               '--out', str(OUT / 'decision')])
    run('g0_with_optical', ['dmgcd.gates', 'g0', '--runs', 'A_r34=' + ','.join(map(str, SAR_RUNS)), '--runs', 'A_optical_only=' + ','.join(map(str, OPT_RUNS)),
                            '--out', str(OUT / 'g0_with_optical')])
    print((OUT / 'decision' / 'g1_report.md').read_text())
else:
    print('G1 not decided: optical-only runs not completed/evaluated in this session; re-run the notebook with this output as an input')
'''

SUMMARY = r'''
dec = OUT / 'decision' / 'decision.json'
decision = json.loads(dec.read_text())['decision'] if dec.exists() else 'NOT_DECIDED'
probe = OUT / 'sar_scale' / 'sar_scale.json'
verdict = json.loads(probe.read_text())['verdict'] if probe.exists() else 'n/a'
size = sum(p.stat().st_size for p in W.rglob('*') if p.is_file()) / 1e9
(OUT / 'summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round(elapsed_h(), 3), 'size_GB': round(size, 3), 'g1_decision': decision,
                                              'sar_scale_verdict': verdict}, indent=1))
print('codes', CODES, '| session', round(elapsed_h(), 2), 'h | output', round(size, 3), 'GB')
print('SAR scale (heuristic):', verdict)
print('G1 DECISION:', decision)
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP, G0, PROBE, PREWARM, TRAIN, EVAL, DECIDE, SUMMARY]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# dmgcd - research gate G1: optical-only control vs optical+SAR (2xT4)\n",
            "Accelerator: GPU T4 x2, Internet: On. Inputs: dmgcd-code (research protocol), bright-tiles-512-v1, notebook19ae978b67 v2 output. ",
            "Trains configs/train_A_optical_only.yaml (seeds 0, 1), evaluates, and writes the pre-registered decision to /kaggle/working/g1/decision."]},
        *[code(c) for c in CELLS],
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_g1.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
