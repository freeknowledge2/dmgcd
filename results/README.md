# results/ — light result files of the research gates G0–G2

Copied unchanged from the Kaggle outputs (downloaded with `kaggle kernels output --file-pattern` json/md/csv); no
checkpoints, tiles or per-tile parquet files. Paths inside the files are Kaggle paths (`/kaggle/...`).

| folder | content | Kaggle kernel |
|---|---|---|
| `g0/g0_stage4/` | G0 baseline (A_r34 ×3, B ×3, A_noshift ×1, Stage-4 runs, dmgcd split): macro / per-event / pooled tables, bootstrap comparisons | `dmgcd-g1` |
| `g0/g0_with_optical/` | the same tables including the optical-only runs | `dmgcd-g1` |
| `g1/` | G1 decision (SAR vs optical-only, `decision.json`, `g1_report.md`), session summary, SAR-scale probe | `dmgcd-g1` |
| `g2/` | G2 decisions round 0 / round 1, official-split coverage, tile merge report, session summary, SAR-scale probe, per-run final reports and eval summaries (best = `eval_summary.json`, last = `eval_summary_last.json`) | `dmgcd-g2` v3 |
| `g2_coverage_diagnosis/` | why the official lists were < 90 % covered before the supplement (CPU diagnosis, `--min-coverage 0`) | `dmgcd-g2-coverage` |
| `buffer418/` | tiling report and pixel-statistics check of the 418 buffer images (`bright-tiles-512-v1-buffer418`) | `dmgcd-tile-buffer418` |

Figures in `docs/figures/` are generated from these files by `python tools/generate_github_figures.py`.
