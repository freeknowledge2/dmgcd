"""Build dmgcd_g2.ipynb: research gate G2 (calibration on the official BRIGHT split) on Kaggle 2xT4, see RESEARCH_PROTOCOL.md.

Inputs: dmgcd-code (with dmgcd.gates, dmgcd.data.official_split, dmgcd.data.merge_tiles and the
train_A_bright_official*.yaml configs), bright-tiles-512-v1 (frozen) and bright-tiles-512-v1-buffer418 (the 418 images of
the dmgcd 60 m buffer zone, tiled with dmgcd.data.tiling --raw-ids; the official lists use them); only when a previous G2 session was cut, also the output of that session (runs/A_official*_s0 with
last.pt). GPU T4 x2, internet on (pip install, timm ResNet-34 ImageNet weights).

Cells:
  1. setup: code copy + pip, input discovery, session clock, helpers;
  2. python -m dmgcd.data.merge_tiles (main + buffer418 -> /kaggle/working/tiles_official, symlinks) and
     python -m dmgcd.data.official_split on the merged manifest (min coverage 0.9, asserted per split)
     -> /kaggle/working/official/manifest_tiles_official.parquet + coverage.json (copied to g2/);
  3. SAR scale probe (CPU) -> radiometry of the single diagnostic arm (none, or physical_db when DB_LIKE);
  4. prewarm of the official train, val_iid, test_iid tiles;
  5. training in parallel: round 0 = configs/train_A_bright_official.yaml (seed 0, unchanged pipeline) on GPU 0 and the
     diagnostic arm (train_A_bright_official_sar_none.yaml or ..._sar_db.yaml, seed 0) on GPU 1, ~3.3 h;
  6. evaluate_run (best + last; val_iid, test_iid of the official split), one run per GPU;
  7. G2 decision: python -m dmgcd.gates g2 --round 0 on round 0 (last.pt); only if REPAIR / BORDERLINE, --round 1 on the
     diagnostic arm (the protocol's single diagnostic round); otherwise the arm is reported for information only;
  8. summary (exit codes, session time, decision).

Expected GPU session ~3.6 h.

Usage: python tools/kaggle/make_nb_g2.py [--out <file.ipynb>]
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
OUT = W / 'g2'
OFFICIAL = W / 'official'
MERGED = W / 'tiles_official'
RUNS = W / 'runs'
OUT.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
for mod in ('gates.py', 'research_metrics.py', 'data/sar_scale_probe.py', 'data/official_split.py', 'data/merge_tiles.py'):
    assert (REPO / 'src' / 'dmgcd' / mod).exists(), f'dmgcd-code input lacks src/dmgcd/{mod}: upload the research-protocol version'
for cfg in ('train_A_bright_official.yaml', 'train_A_bright_official_sar_none.yaml', 'train_A_bright_official_sar_db.yaml'):
    assert (REPO / 'configs' / cfg).exists(), f'dmgcd-code input lacks configs/{cfg}'
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
supp = sorted(glob.glob('/kaggle/input/**/tiles_buffer418/manifest_tiles.parquet', recursive=True))
assert supp, 'bright-tiles-512-v1-buffer418 is not mounted (add it as an input)'
SUPP = Path(supp[0]).parent
import yaml
want_tiles = yaml.safe_load((REPO / 'configs' / 'train_A.yaml').read_text())['tiles_root']
assert str(TILES) == want_tiles, f'tiles mounted at {TILES}, train_A.yaml expects {want_tiles}'
off_cfg = yaml.safe_load((REPO / 'configs' / 'train_A_bright_official.yaml').read_text())
assert off_cfg['manifest'] == str(OFFICIAL / 'manifest_tiles_official.parquet'), f"train_A_bright_official.yaml expects the manifest at {off_cfg['manifest']}"
assert off_cfg['tiles_root'] == str(MERGED), f"train_A_bright_official.yaml expects the tiles at {off_cfg['tiles_root']}"
ROUND0 = RUNS / 'A_official_s0'
DIAG_CONFIG = {'none': 'train_A_bright_official_sar_none.yaml', 'physical_db': 'train_A_bright_official_sar_db.yaml'}
print('code', src, '| tiles', TILES, '| buffer418', SUPP)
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
    """Start ``python -m <args>`` on one GPU in the background; output -> g2/logs/<name>.log."""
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


OFFICIAL_SPLIT = r'''
if not (MERGED / 'merge_report.json').exists():
    run('merge_tiles', ['dmgcd.data.merge_tiles', '--main', str(TILES), '--extra', str(SUPP), '--out', str(MERGED)])
merge = json.loads((MERGED / 'merge_report.json').read_text())
for s in merge['sources']:
    print('source', s['root'], s['n_tiles'], 'tiles', s['n_raw'], 'raw', s['tiles_per_split'])
shutil.copy(MERGED / 'merge_report.json', OUT / 'merge_report.json')
run('official_split', ['dmgcd.data.official_split', '--manifest', str(MERGED / 'manifest_tiles.parquet'), '--min-coverage', '0.9', '--out', str(OFFICIAL)])
cov = json.loads((OFFICIAL / 'coverage.json').read_text())
shutil.copy(OFFICIAL / 'coverage.json', OUT / 'coverage.json')
for s, v in cov['per_split'].items():
    print(f"{s:9s} tiles {v['n_tiles']:6d}  coverage {v['coverage']:.1%} of {v['listed_in_tiled_events']} listed images in tiled events")
print('events not tiled (restricted):', cov['restricted_events_not_tiled'], '| discard tiles', cov['n_tiles_discard'])
assert all(v['coverage'] >= 0.9 for v in cov['per_split'].values()), 'official split coverage below 0.9'
assert (OFFICIAL / 'manifest_tiles_official.parquet').exists()
'''

PROBE = r'''
run('sar_scale_probe', ['dmgcd.data.sar_scale_probe', '--tiles', str(TILES), '--split', 'train', '--max-tiles', '300', '--out', str(OUT / 'sar_scale')])
probe = json.loads((OUT / 'sar_scale' / 'sar_scale.json').read_text())
# the probe picks the radiometry of the single pre-registered diagnostic arm (legacy recommended -> no SAR augmentation)
diag_mode = probe['recommended_sar_aug_mode'] if probe['recommended_sar_aug_mode'] in DIAG_CONFIG else 'none'
DIAG = RUNS / f'A_official_sar_{diag_mode}_s0'
print('probe verdict', probe['verdict'], '-> diagnostic arm', DIAG_CONFIG[diag_mode], '->', DIAG.name)
'''

PREWARM = r'''
run('prewarm', ['dmgcd.data.prewarm', '--tiles', str(MERGED), '--manifest', str(OFFICIAL / 'manifest_tiles_official.parquet'),
                '--out', str(OUT / 'prewarm'), '--splits', 'train,val_iid,test_iid', '--threads', '64'])
'''

TRAIN = r'''
def previous(name):
    """A cut G2 session's run directory among the inputs (has last.pt)."""
    for f in sorted(glob.glob(f'/kaggle/input/**/runs/{name}/last.pt', recursive=True)):
        return Path(f).parent
    return None

def completed(rd):
    f = rd / 'final_report.json'
    return f.exists() and json.loads(f.read_text()).get('status') == 'completed'

# Round 0 (pre-registered: train_A_bright_official.yaml, 1 seed, unchanged pipeline) on GPU 0. The diagnostic arm runs
# at the same time on GPU 1 (no extra session time); it is used for the decision only if round 0 is REPAIR / BORDERLINE.
budget = round(SESSION_H - elapsed_h() - 0.75, 2)
jobs = []
for cfg, rd in (('train_A_bright_official.yaml', ROUND0), (DIAG_CONFIG[diag_mode], DIAG)):
    if completed(rd):
        print(rd.name, 'already completed')
        continue
    spec = f'--config configs/{cfg} --run-dir {rd} --seed 0 --time-budget-h {budget}'
    prev = previous(rd.name)
    spec += f' --resume-from-input {prev}' if prev is not None and not (rd / 'last.pt').exists() else ' --resume auto'
    jobs.append(spec)
print('training budget', budget, 'h; jobs', jobs)
if len(jobs) == 2:
    run('train_official', ['dmgcd.launch_two', '--job', jobs[0], '--job', jobs[1], '--out', str(OUT / 'launch'), '--poll-s', '30'])
elif len(jobs) == 1:
    run('train_official', ['dmgcd.train', *jobs[0].split(), '--device', 'cuda:0', '--num-workers', '2', '--procs-per-node', '1'])
for rd in (ROUND0, DIAG):
    f = rd / 'final_report.json'
    print(rd.name, json.loads(f.read_text()).get('status') if f.exists() else 'no final_report.json')
'''

EVAL = r'''
ready = [rd for rd in (ROUND0, DIAG) if completed(rd)]
ev = lambda rd: ['dmgcd.evaluate_run', '--run-dir', str(rd), '--checkpoints', 'best,last', '--splits', 'val_iid,test_iid',
                 '--num-workers', '2', '--procs-per-node', '2']
wait(*[start(f'eval_{rd.name}', ev(rd), gpu) for gpu, rd in enumerate(ready)])
'''

DECIDE = r'''
def g2(rd, round_, name):
    if not (rd / 'per_tile_counts_last.parquet').exists():
        print(name, ': no per_tile_counts_last.parquet for', rd.name)
        return None
    run(name, ['dmgcd.gates', 'g2', '--run', str(rd), '--round', str(round_), '--checkpoint', 'last', '--out', str(OUT / name)])
    f = OUT / name / 'decision.json'
    if not f.exists():
        return None
    print((OUT / name / 'g2_report.md').read_text())
    return json.loads(f.read_text())['decision']

r0 = g2(ROUND0, 0, 'decision_round0')
final = r0 or 'NOT_DECIDED'
if r0 in ('REPAIR', 'BORDERLINE'):
    r1 = g2(DIAG, 1, 'decision_round1')
    final = r1 or 'NOT_DECIDED'
    print('round 0', r0, '-> single diagnostic round', DIAG.name, '->', final,
          '(protocol: DamageLoss weights and pre/post normalisation still have to be reviewed by hand)')
elif r0 is not None:
    g2(DIAG, 0, 'diag_info_only')     # reported for information, not part of the decision
'''

SUMMARY = r'''
size = sum(p.stat().st_size for p in W.rglob('*') if p.is_file()) / 1e9
(OUT / 'summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round(elapsed_h(), 3), 'size_GB': round(size, 3), 'g2_round0': r0,
                                              'g2_decision': final, 'diagnostic_arm': DIAG.name, 'sar_scale_verdict': probe['verdict']}, indent=1))
print('codes', CODES, '| session', round(elapsed_h(), 2), 'h | output', round(size, 3), 'GB')
print('G2 round 0:', r0)
print('G2 DECISION:', final)
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP, OFFICIAL_SPLIT, PROBE, PREWARM, TRAIN, EVAL, DECIDE, SUMMARY]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# dmgcd - research gate G2: calibration on the official BRIGHT standard split (2xT4)\n",
            "Accelerator: GPU T4 x2, Internet: On. Inputs: dmgcd-code (research protocol), bright-tiles-512-v1. ",
            "Relabels the tiles with the official split, trains round 0 (configs/train_A_bright_official.yaml, seed 0) and the single ",
            "diagnostic arm in parallel, evaluates last.pt on the official test split and writes the pre-registered decision to /kaggle/working/g2."]},
        *[code(c) for c in CELLS],
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_g2.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
