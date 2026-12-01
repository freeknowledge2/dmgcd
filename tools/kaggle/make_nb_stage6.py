"""Build dmgcd_stage6.ipynb: Stage 6 packaging + inference demo on Kaggle (T4, Save & Run All).

Inputs: dmgcd-code (with dmgcd.package / model_card / infer / data.extract_raw_pair), bright-tiles-512-v1, the output
of notebook19ae978b67 v2 (runs with checkpoints + stage4/results), the output of notebookc6323b3522 v1 (stage5/:
eval, calibration, stress, gallery). GPU T4 x2 (the ablation uses both), internet on (BRIGHT archives for the demo pair).

Cells:
  1. setup: code copy + pip, input discovery;
  2. package (research track) -> /kaggle/working/artifacts/<name>/ + <name>.zip (verified inside the CLI);
  3. package with --track commercial -> must fail with exit 4 (license gate);
  4. SAR input ablation of all 7 runs (dmgcd.stress --families post_ablation; A on cuda:0, B on cuda:1);
  5. extract one ood_test raw pair (noto-earthquake preferred) from the BRIGHT archives -> demo_pair/{pre,post,target}.tif;
  6. infer on the pair with the package (probabilities, GeoJSON); agreement with target.tif warped onto the pre grid, and a
     consistency check against the stored tiles of the same image through the evaluation pipeline (RunModel);
  7. summary: report lines, MODEL_CARD.md, sizes.

Usage: python tools/kaggle/make_nb_stage6.py [--out <file.ipynb>] [--commit <sha>]
"""
import json
import subprocess
import sys
from pathlib import Path


def _commit() -> str:
    if "--commit" in sys.argv:
        return sys.argv[sys.argv.index("--commit") + 1]
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    return out.stdout.strip() or "unknown-commit"


SETUP = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
W = Path('/kaggle/working')
REPO = Path('/tmp/dmgcd')
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/dmgcd/pyproject.toml', recursive=True))[0])
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(src, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '.[dev,geo]', '-q'], cwd=REPO, check=True)
ENV = {**os.environ, 'DMGCD_ROOT': str(REPO), 'PYTHONUNBUFFERED': '1'}
for mod in ('package.py', 'model_card.py', 'infer.py', 'data/extract_raw_pair.py', 'templates/MODEL_CARD.template.md'):
    assert (REPO / 'src' / 'dmgcd' / mod).exists(), f'dmgcd-code input lacks src/dmgcd/{mod}: upload the Stage 6 version'
COMMIT = '__COMMIT__'
TILES = Path(sorted(glob.glob('/kaggle/input/**/tiles/manifest_tiles.parquet', recursive=True))[0]).parent
RUNS = sorted({Path(f).parent.parent for f in glob.glob('/kaggle/input/**/runs/*/best.pt', recursive=True) if (Path(f).parent / 'last.pt').exists()})
assert len(RUNS) == 1, RUNS
RUNS = RUNS[0]
S4 = Path(sorted(glob.glob('/kaggle/input/**/stage4/results/decision.json', recursive=True))[0]).parent
S5 = Path(sorted(glob.glob('/kaggle/input/**/stage5/summary.json', recursive=True))[0]).parent
print('commit', COMMIT, '| tiles', TILES, '| runs', RUNS, '| stage4', S4, '| stage5', S5)
print('tiles meta:', sorted(p.name for p in (TILES / 'meta').iterdir()) if (TILES / 'meta').is_dir() else 'none',
      '| excluded.csv at root:', (TILES / 'excluded.csv').exists())
CODES = {}

def run(name, args):
    t = time.time()
    p = subprocess.run([sys.executable, '-m', *args], cwd=REPO, env=ENV, capture_output=True, text=True)
    CODES[name] = p.returncode
    print(f'===== {name}: exit={p.returncode} ({(time.time() - t) / 60:.1f} min)')
    print((p.stdout + p.stderr)[-3500:])
    return p.returncode

PKG_ARGS = ['--decision', str(S4 / 'decision.json'), '--runs-root', str(RUNS), '--results-table', str(S4 / 'results_table.csv'),
            '--eval-dir', str(S5 / 'eval'), '--calibration-dir', str(S5 / 'calibration'),
            '--stress', f"{S5 / 'stress_A' / 'stress.csv'},{S5 / 'stress_B' / 'stress.csv'}", '--gallery-dir', str(S5 / 'gallery'),
            '--tiles-root', str(TILES), '--data-config', 'configs/data_bright.yaml', '--code-commit', COMMIT]
'''

PACKAGE = r'''
run('package', ['dmgcd.package', *PKG_ARGS, '--out', str(W / 'artifacts')])
REP = json.loads((W / 'artifacts' / 'report.json').read_text())
ART = Path(REP['details']['package_dir']) if REP['status'] == 'OK' else None
print(json.dumps({k: REP['details'].get(k) for k in ('name', 'run', 'seed', 'val_iid_score', 'track_tag', 'size_GB', 'verification')}, indent=1))
'''

COMMERCIAL = r'''
code = run('package_commercial', ['dmgcd.package', *PKG_ARGS, '--out', str(W / 'artifacts_c'), '--track', 'commercial'])
print('expected exit 4 (license gate):', 'OK' if code == 4 else f'UNEXPECTED {code}')
'''

EXTRACT = r'''
import pandas as pd
meta = TILES / 'meta'
sp = pd.read_parquet(meta / 'splits.parquet')
ood = sp[sp['split'] == 'ood_test'].sort_values('raw_id')
noto = ood[ood['raw_id'].str.startswith('noto-earthquake')]
RAW = 'noto-earthquake_00000010' if (ood['raw_id'] == 'noto-earthquake_00000010').any() else (noto if len(noto) else ood)['raw_id'].iloc[0]
print('demo raw id:', RAW)
run('extract_raw_pair', ['dmgcd.data.extract_raw_pair', '--config', 'configs/data_bright.yaml', '--raw-id', RAW, '--meta-dir', str(meta),
                         '--out', str(W / 'demo_pair')])
'''

INFER = r'''
import traceback
import numpy as np, rasterio, torch, pandas as pd
sys.path.insert(0, str(REPO / 'src'))   # the editable install is not visible to this running kernel
from dmgcd.metrics import metrics_from_confusion

def conf_metrics(pred, gt):
    ok = (pred != 255) & (gt != 255)
    conf = np.bincount(gt[ok].astype(np.int64) * 4 + pred[ok].astype(np.int64), minlength=16).reshape(4, 4)
    m = metrics_from_confusion(torch.as_tensor(conf))
    return conf, {k: m[k] for k in ('score', 'F1_loc', 'F1_dmg')}

if ART is not None and (W / 'demo_pair' / 'pre.tif').exists():
    run('infer', ['dmgcd.infer', '--pre', str(W / 'demo_pair' / 'pre.tif'), '--post', str(W / 'demo_pair' / 'post.tif'), '--artifact', str(ART),
                  '--out', str(W / 'infer_demo'), '--write-probs', '--vectorize', '--device', 'cuda:0'])
    print((W / 'infer_demo' / 'summary.json').read_text()[:1500])
    AGREE = {'raw_id': RAW}
    try:
        from rasterio.vrt import WarpedVRT
        from rasterio.enums import Resampling
        with rasterio.open(W / 'infer_demo' / 'damage_class.tif') as p, rasterio.open(W / 'demo_pair' / 'target.tif') as t:
            pred = p.read(1)
            print('target grid:', t.crs, t.transform, t.shape, '| pre grid:', p.crs, p.transform, p.shape)
            with WarpedVRT(t, crs=p.crs, transform=p.transform, width=p.width, height=p.height, resampling=Resampling.nearest, nodata=255) as v:
                gt = v.read(1)
            q_inf = rasterio.open(W / 'infer_demo' / 'prob_building.tif').read(1)
        conf, m = conf_metrics(pred, gt)
        print('infer vs target.tif (target warped onto the pre grid, nearest):', {k: round(v, 4) for k, v in m.items()})
        print(conf)
        AGREE['infer_vs_target'] = {'confusion': conf.tolist(), **m}
        # consistency: the stored tiles of the same raw image through the evaluation pipeline (RunModel, best.pt of the packaged run)
        from dmgcd.inference import RunModel, predict_from_probs
        rm = RunModel(RUNS / REP['details']['run'], 'best', 'cuda:0', tiles_root=TILES, num_workers=0)
        man = pd.read_parquet(TILES / 'manifest_tiles.parquet')
        rows = man[man['raw_id'] == RAW].set_index('tile_id')
        same = tot = 0
        dq = []
        conf_t = np.zeros((4, 4), np.int64)
        with torch.inference_mode():
            for raw in rm.loader(rows['split'].iloc[0], tile_ids=list(rows.index)):
                b = rm.to_unit(raw)
                q, s = rm.probs(*rm.normalize(b['pre'], b['post']))
                pt = predict_from_probs(q, s).cpu().numpy()
                mt = b['mask'].cpu().numpy()
                for i, tid in enumerate(raw['meta']['tile_id']):
                    r, c = int(rows.loc[tid, 'row']), int(rows.loc[tid, 'col'])
                    y0, x0 = r * 512, c * 512
                    h, w = min(512, pred.shape[0] - y0), min(512, pred.shape[1] - x0)
                    a, g = pred[y0:y0 + h, x0:x0 + w], pt[i, :h, :w]
                    valid = (a != 255) & (mt[i, :h, :w] != 255)
                    same += int((a[valid] == g[valid]).sum()); tot += int(valid.sum())
                    dq.append(float(np.abs(q_inf[y0:y0 + h, x0:x0 + w][valid] / 254.0 - q[i, :h, :w].cpu().numpy()[valid]).mean()))
                    conf_t += np.bincount(mt[i][mt[i] != 255].astype(np.int64) * 4 + pt[i][mt[i] != 255].astype(np.int64), minlength=16).reshape(4, 4)
        mt_ = metrics_from_confusion(torch.as_tensor(conf_t))
        AGREE['tiles_eval_pipeline'] = {'n_tiles': int(len(rows)), 'class_agreement_infer_vs_tiles': same / max(tot, 1),
                                        'mean_abs_dq_building': float(np.mean(dq)) if dq else None, 'confusion': conf_t.tolist(),
                                        **{k: mt_[k] for k in ('score', 'F1_loc', 'F1_dmg')}}
        print('tiles via evaluation pipeline:', json.dumps(AGREE['tiles_eval_pipeline'], indent=1))
    except Exception:
        traceback.print_exc()
        AGREE['error'] = traceback.format_exc()[-2000:]
    (W / 'infer_demo' / 'agreement.json').write_text(json.dumps(AGREE, indent=1, default=str))
else:
    print('infer skipped: package or demo pair missing', ART, (W / 'demo_pair' / 'pre.tif').exists())
'''

ABLATION = r'''
# SAR input ablation (dmgcd.stress --families post_ablation): A runs on cuda:0, B runs on cuda:1, in parallel
names = sorted(d.name for d in RUNS.iterdir() if (d / 'best.pt').exists())
groups = {'A': [n for n in names if n.startswith('A_')], 'B': [n for n in names if n.startswith('B_')]}
procs = {}
for (g, ns), gpu in zip(groups.items(), (0, 1)):
    cmd = [sys.executable, '-m', 'dmgcd.stress', '--runs', ','.join(str(RUNS / n) for n in ns), '--splits', 'test_iid,ood_test',
           '--max-tiles', '1500', '--families', 'post_ablation', '--tiles-root', str(TILES), '--num-workers', '2', '--procs-per-node', '2',
           '--device', f'cuda:{gpu}', '--out', str(W / 'sar_ablation' / g)]
    procs[g] = (subprocess.Popen(cmd, cwd=REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), time.time())
for g, (p, t) in procs.items():
    out = p.communicate()[0]
    CODES[f'sar_ablation_{g}'] = p.returncode
    print(f'===== sar_ablation_{g}: exit={p.returncode} ({(time.time() - t) / 60:.1f} min)')
    print(out[-2500:])
for g in procs:
    f = W / 'sar_ablation' / g / 'report.json'
    if f.exists():
        for model, per in json.loads(f.read_text())['details'].get('sar_ablation', {}).items():
            for split, v in per.items():
                print(model, split, {k: (round(x['score'], 4), round(x['F1_loc'], 4), round(x['F1_dmg'], 4)) for k, x in v.items()})
'''

SUMMARY = r'''
if ART is not None:
    print((ART / 'MODEL_CARD.md').read_text()[:6000])
size = sum(p.stat().st_size for p in W.rglob('*') if p.is_file()) / 1e9
(W / 'stage6_summary.json').write_text(json.dumps({'codes': CODES, 'elapsed_h': round((time.time() - T0) / 3600, 3), 'size_GB': round(size, 3)}, indent=1))
print('codes', CODES, '| session', round((time.time() - T0) / 3600, 2), 'h | output', round(size, 3), 'GB')
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [SETUP.replace("__COMMIT__", _commit()), PACKAGE, COMMERCIAL, ABLATION, EXTRACT, INFER, SUMMARY]

nb = {
    "cells": [{"cell_type": "markdown", "metadata": {}, "source": [
        "# dmgcd - Stage 6: package (research), commercial gate, demo inference on an OOD pair, SAR input ablation\n",
        "Accelerator: GPU T4 x2, Internet: On. Inputs: dmgcd-code (Stage 6), bright-tiles-512-v1, notebook19ae978b67 v2 output, notebookc6323b3522 v1 output."]},
        *[code(c) for c in CELLS]],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).with_name("dmgcd_stage6.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out)
