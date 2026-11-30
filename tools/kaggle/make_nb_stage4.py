"""Build dmgcd_stage4.ipynb: Stage 4 run matrix on Kaggle 2xT4 (Save & Run All), guarded by pre-flight checks.

Inputs: dmgcd-code (with dmgcd.run_matrix.discover_state_inputs, i.e. newer than ab08ed9), bright-tiles-512-v1, the output of notebook0ff482273e version 6 (runs/A_r34_s0,
A_r34_s1) and - from the 2nd session on - the output of the previous Stage 4 session (runs/ + matrix_state.json).
GPU T4 x2, internet on (timm ConvNeXt-Tiny / ResNet-34 weights).

Cells:
  1. setup: code copy + pip, input discovery (tiles, v6 runs, previous matrix state), session clock, live logger;
  2. prewarm of train, val_iid, test_iid, ood_test (64 threads; cold Kaggle reads would starve training and eval);
  3. model_b_gate -> reports/model_b.json (model, batch, ddp, memory probes 8/6/4 per process);
  4. Model B measurement: two parallel --smoke runs (200 it, 2 procs x 2 workers = the real matrix setup) with the
     gate's batch/ddp: it/s, img/s, max_mem_GB, non-finite steps, checkpoint size -> estimated hours per B run;
     skipped in later sessions (Model B is frozen in matrix_state.json) unless MEASURE_B = True;
  5. run_matrix --dry-run with --state-from-input: A_r34_s0/s1 must be "reused" (equal config_hash, phase eval),
     no job failed, the rest queued for training;
  6. GO / NO-GO gate (blocking): dry-run as above, B smoke completed without NaN/Inf and max_mem < 15 GB, tiles
     mounted at the path of train_A.yaml, enough disk -> stage4/preflight.json; NO-GO skips cells 7-8;
  7. run_matrix (session budget = 11.25 h - time already used), progress lines printed every 15 min;
  8. aggregate (whatever is evaluated so far) -> stage4/results;
  9. summary (matrix_report.md, results_table.md, decision.json) - checkpoints stay in /kaggle/working/runs for
     the next session (--state-from-input) and Stage 5.

Usage: python tools/kaggle/make_nb_stage4.py [--measure-b] [--out <file.ipynb>]   (--measure-b forces cell 4 also in later
sessions; default output: dmgcd_stage4.ipynb next to this script)
"""
import json
import sys
from pathlib import Path

MEASURE_B = "--measure-b" in sys.argv

SETUP = r'''
import glob, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

T0 = time.time()                       # session clock: Kaggle stops a session after 12 h
SESSION_H = 11.25                       # matrix budget measured from the notebook start (AGENTS.md default)
W = Path('/kaggle/working')
OUT = W / 'stage4'
RUNS = W / 'runs'
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
print('code from', src, '| Stage 4 modules present:', (REPO / 'src' / 'dmgcd' / 'run_matrix.py').exists())
print('TILES', TILES)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)

def full_run_dir(name):
    """Input directories that hold a complete run <name> (checkpoints included; trainA/runs copies have no .pt)."""
    hits = []
    for f in glob.glob(f'/kaggle/input/**/{name}/final_report.json', recursive=True):
        d = Path(f).parent
        if (d / 'last.pt').exists() and (d / 'best.pt').exists():
            hits.append(d.parent)
    return sorted(set(hits))

# previous session output: the runs/ directory (matrix_state.json next to the run dirs); the stage4/ copy of the
# state has no run dirs and would make import_state fail, so discover_state_inputs leaves it out
sys.path.insert(0, str(REPO / 'src'))   # the editable install is not visible to this already running kernel
from dmgcd.run_matrix import discover_state_inputs
PREV = discover_state_inputs(Path('/kaggle/input'))
V6 = full_run_dir('A_r34_s0')
INPUTS = [*PREV, *[d for d in V6 if d not in PREV]]   # previous matrix session first, then version #6
print('previous matrix state:', [str(p) for p in PREV])
print('v6 runs:', [str(p) for p in V6])
print('--state-from-input:', [str(p) for p in INPUTS])
FIRST_SESSION = not PREV
V6_HASH = {}
for s in (0, 1):
    for d in V6:
        f = d / f'A_r34_s{s}' / 'final_report.json'
        if f.exists():
            V6_HASH[f'A_r34_s{s}'] = json.loads(f.read_text())['config_hash']
print('v6 config_hash:', V6_HASH)

def elapsed_h():
    return (time.time() - T0) / 3600.0

def run(name, cmd, stream=False):
    """Run a command in the repo; full output -> stage4/<name>.log; stream=True prints it live."""
    t0 = time.time()
    log = OUT / f'{name}.log'
    with open(log, 'w', encoding='utf-8') as fh:
        p = subprocess.Popen(cmd, cwd=REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line)
            if stream:
                print(line, end='', flush=True)
        code = p.wait()
    print(f'===== {name}: exit={code} ({(time.time() - t0) / 60:.1f} min)')
    if not stream:
        print(''.join(log.read_text(encoding='utf-8').splitlines(keepends=True)[-25:]))
    return code

class Progress(threading.Thread):
    """Every `every` s print the newest 'step ... loss' and 'eval step' lines of each run's log.txt."""
    def __init__(self, root, every=900):
        super().__init__(daemon=True)
        self.root, self.every, self.stop = Path(root), every, threading.Event()
    def run(self):
        while not self.stop.wait(self.every):
            lines = [f'--- progress {time.strftime("%H:%M:%S")} (session {elapsed_h():.2f} h)']
            for log in sorted(self.root.glob('*/log.txt')):
                if time.time() - log.stat().st_mtime > 2 * self.every:
                    continue
                txt = log.read_text(encoding='utf-8', errors='replace').splitlines()
                step = next((l for l in reversed(txt) if ' loss ' in l and 'step ' in l), '')
                ev = next((l for l in reversed(txt) if 'eval step' in l), '')
                lines.append(f'{log.parent.name}: {step[-110:]} | {ev[-90:]}')
            print('\n'.join(lines), flush=True)

def train_records(run_dir):
    f = Path(run_dir) / 'metrics.jsonl'
    recs = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return [r for r in recs if r['type'] == 'train']

def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None
'''

PREWARM = r'''
CODES = {}
CODES['prewarm'] = run('prewarm', [sys.executable, '-m', 'dmgcd.data.prewarm', '--tiles', str(TILES), '--out', str(OUT / 'prewarm'),
                                   '--splits', 'train,val_iid,test_iid,ood_test', '--threads', '64'])
'''

GATE = r'''
CODES['model_b_gate'] = run('model_b_gate', [sys.executable, '-m', 'dmgcd.model_b_gate', '--out', str(REPO / 'reports')])
MODEL_B = json.loads((REPO / 'reports' / 'model_b.json').read_text()) if (REPO / 'reports' / 'model_b.json').exists() else {}
if MODEL_B:
    shutil.copy2(REPO / 'reports' / 'model_b.json', OUT / 'model_b.json')
print(json.dumps({k: MODEL_B.get(k) for k in ('model', 'config', 'reason', 'batch_size', 'ddp', 'overrides')}, indent=1))
for p in MODEL_B.get('batch_probe', {}).get('probes', []):
    print(f"  probe batch {p['batch']}: ok={p['ok']} max_mem={p.get('max_mem_gb')} GB")
'''

MEASURE = r'''
MEASURE_B = __MEASURE_B__ or FIRST_SESSION
B_STATS = {}
SMOKE = W / 'smokeB'
if MEASURE_B and MODEL_B:
    shutil.rmtree(SMOKE, ignore_errors=True)
    ov = [x for o in MODEL_B.get('overrides', []) for x in ('--override', o)]
    common = ['--config', MODEL_B['config'], '--smoke', '--resume', 'auto', '--time-budget-h', '0.75', *ov]
    t_b = time.time()
    if MODEL_B.get('ddp'):   # one DDP smoke on both GPUs (the way the matrix runs a ddp job)
        CODES['smokeB'] = run('smokeB', [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '-m', 'dmgcd.train',
                                         *common, '--run-dir', str(SMOKE / 's0'), '--seed', '0', '--device', 'cuda:0',
                                         '--num-workers', '2', '--procs-per-node', '2'])
        dirs = [SMOKE / 's0']
    else:                    # two parallel smokes, 2 procs x 2 workers on 4 CPUs = the real matrix setup
        jobs = []
        for s in (0, 1):
            jobs += ['--job', ' '.join([*common, '--run-dir', str(SMOKE / f's{s}'), '--seed', str(s)])]
        CODES['smokeB'] = run('smokeB', [sys.executable, '-m', 'dmgcd.launch_two', *jobs, '--out', str(OUT / 'smokeB_launch'), '--poll-s', '10'])
        dirs = [SMOKE / 's0', SMOKE / 's1']
    per = {}
    for d in dirs:
        tr = train_records(d)[1:]   # first window: allocation + cuDNN autotuning
        fr = json.loads((d / 'final_report.json').read_text()) if (d / 'final_report.json').exists() else {}
        ck = d / 'last.pt'
        per[d.name] = {'status': fr.get('status'), 'step': fr.get('step'), 'non_finite_total': fr.get('non_finite_total'),
                       'skipped_ratio': fr.get('skipped_ratio'), 'it_s_median': median([r['it_s'] for r in tr]),
                       'img_s_median': median([r['img_s'] for r in tr]), 'data_wait_median': median([r['data_wait_frac'] for r in tr]),
                       'max_mem_GB': max([r['max_mem_GB'] for r in tr], default=None),
                       'ckpt_GB': round(ck.stat().st_size / 1e9, 3) if ck.exists() else None}
    its = [v['it_s_median'] for v in per.values() if v['it_s_median']]
    it_s = min(its) if its else None
    max_iters = 25000
    est_h = None if not it_s else max_iters / it_s / 3600.0 * 1.06   # + ~25 evaluations on val_iid
    B_STATS = {'model': MODEL_B.get('model'), 'batch_size': MODEL_B.get('batch_size'), 'ddp': MODEL_B.get('ddp'), 'per_run': per,
               'it_s_parallel': it_s, 'est_h_per_B_run': est_h, 'smoke_wall_min': round((time.time() - t_b) / 60, 1)}
    for d in dirs:   # keep logs/metrics, drop the smoke checkpoints (disk and output size)
        for ck in d.glob('*.pt'):
            ck.unlink()
    (OUT / 'b_measurement.json').write_text(json.dumps(B_STATS, indent=1))
    print(json.dumps(B_STATS, indent=1))
else:
    print('Model B measurement skipped (later session: Model B is frozen in matrix_state.json)')
'''

DRYRUN = r'''
sfi = [x for p in INPUTS for x in ('--state-from-input', str(p))]
CODES['dry_run'] = run('run_matrix_dry', [sys.executable, '-m', 'dmgcd.run_matrix', '--matrix', 'configs/matrix.yaml',
                                          '--runs-root', str(RUNS), *sfi, '--dry-run'])
DRY = json.loads((RUNS / 'report_run_matrix.json').read_text()) if (RUNS / 'report_run_matrix.json').exists() else {}
JOBS = DRY.get('details', {}).get('state', {}).get('jobs', {})
for n, js in JOBS.items():
    print(f"{n:<14} {js['status']:<8} {js['phase']:<5} {str(js.get('action')):<8} {str(js.get('config_hash'))[:12]} {js.get('reason', '')[:90]}")
print('imported:', DRY.get('details', {}).get('imported'))
'''

CHECKS = r'''
import yaml
FAIL, WARN = [], []
# 0. the uploaded dmgcd-code holds Stage 4 (>= ab08ed9)
for mod in ('run_matrix.py', 'evaluate_run.py', 'aggregate.py', 'model_b_gate.py', 'models/crossattn_unet.py'):
    if not (REPO / 'src' / 'dmgcd' / mod).exists():
        FAIL.append(f'dmgcd-code input lacks src/dmgcd/{mod}: upload a version >= ab08ed9')
# 1. tiles mounted where train_A.yaml (and the checkpoints of v6) expect them
want_tiles = yaml.safe_load((REPO / 'configs' / 'train_A.yaml').read_text())['tiles_root']
if str(TILES) != want_tiles:
    FAIL.append(f'tiles mounted at {TILES}, train_A.yaml / v6 checkpoints expect {want_tiles}')
# 2. dry-run: A_r34_s0/s1 reused (equal config_hash), nothing failed, the rest queued
if CODES.get('dry_run') != 0:
    FAIL.append(f"run_matrix --dry-run exit {CODES.get('dry_run')}")
for n in ('A_r34_s0', 'A_r34_s1'):
    js = JOBS.get(n, {})
    if js.get('action') != 'reused' or js.get('phase') != 'eval' or js.get('status') not in ('pending', 'done'):
        FAIL.append(f"{n}: expected reused/eval, got {js.get('status')}/{js.get('phase')}/{js.get('action')} ({js.get('reason')})")
    if n in V6_HASH and js.get('config_hash') != V6_HASH[n]:
        FAIL.append(f"{n}: matrix config_hash {js.get('config_hash')} != v6 final_report {V6_HASH[n]}")
    if FIRST_SESSION and n not in V6_HASH:
        FAIL.append(f'{n}: version #6 run not found among the inputs (add the notebook0ff482273e v6 output)')
failed = [n for n, js in JOBS.items() if js.get('status') == 'failed']
if failed:
    FAIL.append(f'failed jobs in the dry run: {failed}')
# 3. Model B measured and healthy (first session)
if MEASURE_B:
    if CODES.get('smokeB') != 0:
        FAIL.append(f"Model B smoke exit {CODES.get('smokeB')}")
    for d, v in B_STATS.get('per_run', {}).items():
        if v['status'] != 'completed':
            FAIL.append(f'smoke {d}: status {v["status"]}')
        if v['non_finite_total']:
            FAIL.append(f'smoke {d}: {v["non_finite_total"]} non-finite steps')
        if v['max_mem_GB'] is None or v['max_mem_GB'] >= 15.0:
            FAIL.append(f'smoke {d}: max_mem {v["max_mem_GB"]} GB (limit 15)')
        if v['data_wait_median'] is not None and v['data_wait_median'] > 0.2:
            WARN.append(f'smoke {d}: data_wait {v["data_wait_median"]:.0%} - Model B loader-bound')
# 4. disk: what the remaining runs will write (2 checkpoints each) must fit next to what is there
used = sum(f.stat().st_size for f in W.rglob('*') if f.is_file()) / 1e9
b_ck = (B_STATS.get('per_run', {}).get('s0', {}) or {}).get('ckpt_GB') or 0.9
todo = {n: js for n, js in JOBS.items() if js.get('phase') == 'train' and js.get('status') in ('pending', 'partial')}
need = sum(2 * (b_ck if n.startswith('B_') else 0.56) for n in todo)
free = shutil.disk_usage(W).free / 1e9
if used + need > 19.0 or need > free - 1.0:
    FAIL.append(f'disk: used {used:.1f} GB + needed {need:.1f} GB (free {free:.1f} GB) exceeds the /kaggle/working budget')
# 5. time estimate (informative): jobs start in matrix order on the first free GPU (as run_matrix does);
#    A from version #6 (3.45 h incl. evals), B from the smoke measurement (7 h if not measured)
est = {n: (B_STATS.get('est_h_per_B_run') or 7.0) if n.startswith('B_') else 3.6 for n in todo}
budget_h = SESSION_H - elapsed_h()
slots, finish = [0.0, 0.0], {}
for n, h in est.items():
    i = slots.index(min(slots)); slots[i] += h; finish[n] = slots[i]
fits = [n for n, t in finish.items() if t <= budget_h]
WARN.append(f'session budget left {budget_h:.2f} h; estimated finish this session: {fits or "none"}; '
            f'the rest continues next session (partial -> resume). Estimates h: { {n: round(h, 2) for n, h in est.items()} }')
GO = not FAIL
PREFLIGHT = {'GO': GO, 'fail': FAIL, 'warn': WARN, 'model_b': {k: MODEL_B.get(k) for k in ('model', 'batch_size', 'ddp', 'overrides', 'reason')},
             'b_measurement': B_STATS, 'dry_run': {n: {k: js.get(k) for k in ('status', 'phase', 'action', 'config_hash', 'reason')} for n, js in JOBS.items()},
             'disk': {'used_GB': round(used, 2), 'need_GB': round(need, 2), 'free_GB': round(free, 2)}, 'elapsed_h': round(elapsed_h(), 3)}
(OUT / 'preflight.json').write_text(json.dumps(PREFLIGHT, indent=1, default=str))
print('GO' if GO else 'NO-GO', '\n  FAIL: ' + '\n  FAIL: '.join(FAIL) if FAIL else '')
print('  WARN: ' + '\n  WARN: '.join(WARN))
'''

MATRIX = r'''
if GO:
    budget = max(0.1, SESSION_H - elapsed_h())
    prog = Progress(RUNS, every=900)
    prog.start()
    CODES['run_matrix'] = run('run_matrix', [sys.executable, '-m', 'dmgcd.run_matrix', '--matrix', 'configs/matrix.yaml', '--runs-root', str(RUNS),
                                             '--time-budget-h', f'{budget:.3f}', '--poll-s', '60'], stream=True)
    prog.stop.set()
else:
    print('NO-GO: full matrix not started; see stage4/preflight.json')
'''

AGGREGATE = r'''
if any(RUNS.glob('*/eval_summary.json')):
    CODES['aggregate'] = run('aggregate', [sys.executable, '-m', 'dmgcd.aggregate', '--runs-root', str(RUNS), '--out', str(OUT / 'results')])
else:
    print('nothing evaluated yet')
'''

SUMMARY = r'''
for f in ('matrix_state.json', 'matrix_report.md'):
    if (RUNS / f).exists():
        shutil.copy2(RUNS / f, OUT / f)
print((RUNS / 'matrix_report.md').read_text() if (RUNS / 'matrix_report.md').exists() else 'no matrix report')
for f in ('results_table.md', 'decision.json'):
    p = OUT / 'results' / f
    if p.exists():
        print(f'===== {f}\n' + p.read_text())
sizes = {d.name: round(sum(f.stat().st_size for f in d.rglob('*') if f.is_file()) / 1e9, 2) for d in RUNS.iterdir() if d.is_dir()}
print('run dir sizes GB:', sizes, '| total', round(sum(sizes.values()), 2))
(OUT / 'summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round(elapsed_h(), 3), 'sizes_GB': sizes, 'GO': GO}, indent=1))
print('codes', CODES, '| session', round(elapsed_h(), 2), 'h')
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP, PREWARM, GATE, MEASURE.replace("__MEASURE_B__", str(MEASURE_B)), DRYRUN, CHECKS, MATRIX, AGGREGATE, SUMMARY]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# dmgcd - Stage 4: Model B gate + measurement, dry-run check, run matrix (2xT4)\n",
            "Accelerator: GPU T4 x2, Internet: On. Inputs: dmgcd-code (>= ab08ed9), bright-tiles-512-v1, notebook0ff482273e v6 output, ",
            "previous Stage 4 output (2nd session on). The full matrix starts only after the GO/NO-GO cell (stage4/preflight.json)."]},
        *[code(c) for c in CELLS],
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_stage4.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
