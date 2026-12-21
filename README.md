[English summary](docs/SUMMARY_EN.md) · [Revised report v1.1](https://doi.org/10.5281/zenodo.25449170) · [Original report v1](https://doi.org/10.5281/zenodo.25422875) · [Corrections](docs/CORRECTIONS.md)

# dmgcd — building damage from optical (pre) + SAR (post) imagery: a closed study with documented decision rules

**Status: closed (2026-12-02).** The research programme ended at gate G2 with the outcome **STOP_I3**:
on the official BRIGHT split the IoU of the *damaged* class stayed below the project's own stopping threshold (0.25), so the
pipeline is not developed further. G0 and part of G1 use runs that were finished before the rules were written, so the study as
a whole was not pre-registered; see [`docs/CORRECTIONS.md`](docs/CORRECTIONS.md) for this and other corrections.
All numbers below are read from the light result files in
[`results/`](results/); the figures are regenerated from them by [`tools/generate_github_figures.py`](tools/generate_github_figures.py).

See the [paired event comparisons](docs/CORRECTIONS.md#exploratory-paired-comparisons-across-events) for exact tests and reproduction instructions.

## TL;DR (for non-specialists)

- **Task.** After a disaster we want a per-pixel map of buildings: *intact*, *damaged* or *destroyed*. The input is a
  normal (optical) satellite image taken **before** the event and a **radar (SAR)** image taken **after** it.
  Radar sees through clouds, smoke and at night, so it is often the first post-event image available.
- **Question.** Does the post-event SAR image actually help, in particular on **disasters the model has never seen**?
- **Data.** [BRIGHT](https://huggingface.co/datasets/Kullervo/BRIGHT) (14 events worldwide; 3 restricted events are not
  used). Models are trained on Kaggle (2× T4), evaluated on a spatially separated split and on the official BRIGHT split.
- **Answer.**
  - On **events seen in training** (test_iid) the model with SAR scored higher: +0.141 F1 for "any damage", 95% CI
    [0.072; 0.216]. Most of this comes from one event (la_palma-volcano, +0.522).
  - On three **unseen events** (ood_test) the difference was +0.008, CI [−0.068; 0.070]. That is compatible with a
    useful gain and with a loss, so it does not show that SAR has no effect.
  - On the official BRIGHT split the pipeline localises buildings well (F1_loc 0.883, mIoU 0.615), but the *damaged*
    class stays at IoU 0.204 (0.209 after the single allowed diagnostic round), below the project threshold of 0.25
    → **STOP_I3**.

## Key takeaways

| | result | source |
|---|---|---|
| G0 baseline (dmgcd split, A_r34, n=3, last.pt) | F1_any_damage test_iid 0.197 ± 0.024, ood_test 0.158 ± 0.026 | `results/g0/g0_stage4/g0_report.md` |
| G0: A_r34 vs B (cross-attention) on ood_test | ΔF1_any_damage +0.129, 95% CI [0.056; 0.187] → keep A_r34 | `results/g0/g0_stage4/g0_baseline.json` |
| G1: SAR vs optical-only (test_iid) | Δ +0.141 [0.072; 0.216], P(Δ>0) = 1.00 → **PASS** | `results/g1/decision.json` |
| G1: SAR vs optical-only (ood_test) | Δ +0.008 [−0.068; 0.070], P(Δ>0) = 0.52 | `results/g1/decision.json` |
| G2 round 0 (official BRIGHT test, last.pt) | IoU_damaged 0.204, mIoU 0.615 → REPAIR | `results/g2/decision_round0/decision.json` |
| G2 round 1 (SAR augmentation off) | IoU_damaged 0.209, mIoU 0.620 → **STOP_I3** | `results/g2/decision_round1/decision.json` |

![Gate flow](docs/figures/fig4_gates_decision_flow.png)

## Results in detail

### How to read the metrics

- **F1_any_damage**: binary F1 on building pixels, "damaged or destroyed" vs "intact". A damaged pixel
  predicted as background counts as a miss. The primary metric of G0/G1 (macro mean over events, `last.pt`, no checkpoint
  selection on validation).
- **F1_destroyed**: F1 of the *destroyed* class. **F1_loc**: building vs background F1.
- **IoU per class / mIoU_official**: the official BRIGHT metrics over 4 classes (background, intact, damaged,
  destroyed); **F1_clf_official**: the BRIGHT damage-classification F1. Used by G2.
- **Δ and 95% CI**: paired bootstrap over scenes (clustered by `raw_id`, 1000 resamples), for fixed events and fixed training
  runs; it does not cover variation between disasters. P(Δ>0) is the share of positive bootstrap differences, not the
  probability that SAR helps.
- **test_iid** = events seen in training (different areas), **ood_test** = 3 events never seen in training
  (bata-explosion, marshall-wildfire, noto-earthquake).

### G0 — baseline on the dmgcd split (retrospective)

![G0](docs/figures/fig1_g0_baseline_iid_vs_ood.png)

| model | F1_any_damage test_iid | F1_any_damage ood_test | F1_destroyed test_iid | F1_destroyed ood_test | mIoU test_iid | mIoU ood_test |
|---|---|---|---|---|---|---|
| A_r34 (n=3) | 0.197 ± 0.024 | 0.158 ± 0.026 | 0.366 ± 0.062 | 0.141 ± 0.053 | 0.445 ± 0.005 | 0.378 ± 0.011 |
| B cross-attn (n=3) | 0.194 ± 0.050 | 0.029 ± 0.020 | 0.371 ± 0.076 | 0.019 ± 0.014 | 0.458 ± 0.011 | 0.372 ± 0.006 |
| A_noshift (n=1) | 0.200 | 0.131 | 0.391 | 0.099 | 0.446 | 0.380 |

Macro mean over events ± SD over seeds, `last.pt` ([`g0_report.md`](results/g0/g0_stage4/g0_report.md)).
A_r34 − B on ood_test: ΔF1_any_damage = +0.129, 95% CI [0.056; 0.187], P(Δ>0) = 1.00.

### G1 — does post-event SAR help? (A_r34 vs the same model with the SAR input replaced by a constant)

![G1](docs/figures/fig2_g1_sar_vs_optical_ci.png)

| split | metric | SAR | optical-only | Δ | 95% CI | P(Δ>0) |
|---|---|---|---|---|---|---|
| test_iid | F1_any_damage | 0.186 | 0.045 | +0.141 | [0.072; 0.216] | 1.00 |
| test_iid | F1_destroyed | 0.337 | 0.061 | +0.276 | [0.140; 0.402] | 1.00 |
| ood_test | F1_any_damage | 0.143 | 0.135 | +0.008 | [−0.068; 0.070] | 0.52 |
| ood_test | F1_destroyed | 0.116 | 0.110 | +0.006 | [−0.058; 0.060] | 0.50 |

Seeds 0 and 1, `last.pt`. Rule: PASS if Δ ≥ 0.02 and the CI lower bound > 0 on at least one split → **PASS**
(test_iid only). Per event (F1_any_damage): la_palma-volcano +0.522, turkey-earthquake +0.040, morocco-earthquake
+0.002, haiti-earthquake 0.000; OOD: bata-explosion −0.045, marshall-wildfire +0.036, noto-earthquake +0.035.
Without la_palma the unweighted mean of the IID per-event Δ is +0.014 (a derived value, computed in the figure script;
it is not a gate statistic).

F1_destroyed on test_iid averages two events only (la_palma-volcano +0.526, turkey-earthquake +0.026); the other two have fewer than
10,000 destroyed pixels.

For scale: marking every building pixel as damaged gives a macro F1_any_damage of 0.074 on test_iid and 0.184 on ood_test. On
ood_test both models score below that (added 2026-12-19, not part of the protocol).

### G2 — calibration on the official BRIGHT standard split

![G2](docs/figures/fig3_g2_bright_official_calibration.png)

| run | checkpoint | IoU bg | IoU intact | IoU damaged | IoU destroyed | mIoU | F1_loc | F1_clf | F1_any_damage |
|---|---|---|---|---|---|---|---|---|---|
| round 0 (legacy SAR aug) | last | 0.959 | 0.739 | **0.204** | 0.558 | 0.615 | 0.883 | 0.577 | 0.662 |
| round 0 (legacy SAR aug) | best | 0.960 | 0.739 | 0.213 | 0.557 | 0.617 | 0.883 | 0.587 | 0.663 |
| round 1 (SAR aug none) | last | 0.960 | 0.741 | **0.209** | 0.572 | 0.620 | 0.885 | 0.587 | 0.666 |
| round 1 (SAR aug none) | best | 0.960 | 0.737 | 0.225 | 0.563 | 0.621 | 0.883 | 0.608 | 0.672 |

Official test split (`test_iid` after relabelling), 25 000 iterations, 1 seed; decisions use `last.pt`
([round 0](results/g2/decision_round0/g2_report.md), [round 1](results/g2/decision_round1/g2_report.md)).
Rules: PASS needs IoU_damaged ≥ 0.30 and mIoU ≥ 0.60; IoU_damaged < 0.25 → REPAIR, and still < 0.25 after the single
diagnostic round → STOP_I3. The SAR-scale probe returned UNDETERMINED, so the diagnostic arm used `sar_aug_mode: none`.

Coverage of the official lists on the tiled events: train 2332/2332, val 366/366, test 697/697 images (100%);
9328 / 1464 / 2788 tiles ([`coverage.json`](results/g2/coverage.json)). The official lists hold 2918 / 450 / 878
images; the rest belong to the three restricted events (mexico-hurricane, myanmar-hurricane, ukraine-conflict),
which are not used.

## Method

### Data split (and the buffer418 supplement)

- **dmgcd split** (G0/G1): images are grouped into spatial blocks of 2 km (overlapping footprints merged) and
  assigned per event to train / val_iid / test_iid (0.70 / 0.15 / 0.15); val/test images closer than **60 m** to a
  train image of the same event are discarded. Three whole events form `ood_test`. 9 leakage checks pass
  (`dmgcd.data.check_splits`). Tiles: 512 px, PNG shards (`bright-tiles-512-v1`).
- **Official BRIGHT split** (G2): the 60 m buffer had removed 418 images that the official lists use (coverage was
  86.7–88% < 0.9). They were tiled with the *same* Stage-1 configuration (`dmgcd.data.tiling --raw-ids`) into a
  separate dataset `bright-tiles-512-v1-buffer418` (418 images, 1672 tiles, 0 excluded, grid shift 0 px), and merged
  at run time with `dmgcd.data.merge_tiles` (symlinks; normalisation stats and split metadata of the main set).
  The main tile set and its manifest are unchanged, so G0/G1 stay reproducible.
  Diagnosis files: [`results/g2_coverage_diagnosis/`](results/g2_coverage_diagnosis/), tiling report:
  [`results/buffer418/`](results/buffer418/).

### Models

- **A — `PseudoSiameseUNet`** (`src/dmgcd/models/siamese_unet.py`, config `configs/train_A.yaml`): two separate
  ResNet-34 encoders (optical pre RGB, SAR post 1 band), per-scale concatenation fusion, GroupNorm U-Net decoder,
  two heads (building localisation + damage classes); FP16, batch 8, 25 000 iterations.
- **B — `CrossAttnUNet`** (`src/dmgcd/models/crossattn_unet.py`, `configs/train_B_crossattn.yaml`): fallback for
  ChangeMamba (whose kernels did not compile on Kaggle). Two ConvNeXt-Tiny encoders plus stride-2 stem skips;
  concatenation fusion at 1/2–1/8 and bidirectional cross-attention (optical ↔ SAR) at 1/16 and 1/32; same decoder
  and heads as A.
- **Optical-only control** (G1): A with the post input replaced by a constant in training and evaluation
  (`input_mode: optical_only`).

### Research protocol

The gates, thresholds and decision rules are in [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) (in Polish; thresholds also in
`dmgcd.gates.G1` / `G2`, guarded by tests). By the Git dates they were written before the G1 and G2 decisions were computed, but
after the runs that G0 analyses and G1 reuses as its SAR arm. Full report:
[`docs/RAPORT_G0_G2_STOP_I3.md`](docs/RAPORT_G0_G2_STOP_I3.md); the audit that set up the gates:
[`docs/AUDYT_PROJEKTU.md`](docs/AUDYT_PROJEKTU.md) (both in Polish). Source note: on 2026-12-03 the wording of the
report was proof-read (numbers and conclusions unchanged), so its sha256 changed from `e1e749fa…ac36e` (original) to
`72b80dc2…8fd23f`.

## Limitations and open questions

- **DamageLoss weights and pre/post normalisation were not reviewed by hand.** The protocol lists this review in the
  diagnostic round, but it was not automated and not done; they remain possible causes of the low *damaged* IoU. An AI-assisted
  reading of the code from 2026-12-19 is in [`docs/CORRECTIONS.md`](docs/CORRECTIONS.md), section 5; it does not replace
  that review.
- **No comparison with the official BRIGHT / ChangeMamba code** was run. Repeating G1 (optical-only vs SAR) on that
  code is the natural next step if a literature-comparable answer is wanted.
- **The IID gain of SAR is driven by one event** (la_palma-volcano); the remaining IID events average +0.014.
- **G1 reused the Stage-4 runs on the dmgcd split** (A_r34 seeds 0, 1) against newly trained optical-only runs; the
  G0/G1 numbers are therefore not comparable with BRIGHT SOTA numbers, which use the official split.
- The *damaged* class has the smallest support (5.4 M GT pixels in the official test vs 7.9 M for *destroyed*).
- OOD is 3 events, with opposite signs (−0.045, +0.036, +0.035); dropping one of the two positive ones turns the mean negative.
- G2 covers 11 of 14 events and 697 of 878 official test images with one seed. No reference model was run on the same images.

## Reproducibility

Kaggle runs used the Kaggle CLI only (`kaggle datasets version`, `kaggle kernels push/status/output`); notebooks are
generated, not hand-edited. Session times: G1 3.633 h, G2 3.475 h on 2× T4.

```bash
pip install -e ".[dev,geo]"
python -m pytest -m "not gpu and not kaggle and not network" -q   # CPU test suite
python -m pyflakes src tools tests

# data (Stage 1) and the buffer418 supplement
python -m dmgcd.data.tiling --config configs/data_bright.yaml --meta <tiles>/meta --out <out> --raw-ids buffer418_raw_ids.txt
python -m dmgcd.data.merge_tiles --main <bright-tiles-512-v1>/tiles --extra <buffer418>/tiles_buffer418 --out /kaggle/working/tiles_official
python -m dmgcd.data.official_split --manifest /kaggle/working/tiles_official/manifest_tiles.parquet --out /kaggle/working/official

# evaluation and gates
python -m dmgcd.evaluate_run --run-dir <run> --checkpoints best,last --splits val_iid,test_iid
python -m dmgcd.gates g0 --runs-root <stage4>/runs --models A_r34,B,A_noshift --out <dir>
python -m dmgcd.gates g1 --sar <A_r34_s0>,<A_r34_s1> --optical <A_optical_only_s0>,<A_optical_only_s1> --checkpoint last --out <dir>
python -m dmgcd.gates g2 --run <run> --round 0 --checkpoint last --out <dir>

# Kaggle notebooks
python tools/kaggle/make_nb_g1.py --out dmgcd_g1.ipynb
python tools/kaggle/make_nb_g2.py --out dmgcd_g2.ipynb

# figures in this README (reads results/ only)
python tools/generate_github_figures.py
```

Tests on 2026-12-20 (Windows 11, Python 3.13, CPU): **535 passed, 1 skipped** (POSIX signals), 7 deselected by
`-m "not gpu and not kaggle and not network"`.

## Data and licences

BRIGHT: optical imagery and labels are CC-BY-NC-4.0 for most events (Maxar Open Data), SAR CC-BY-4.0; see
[`LICENSES.md`](LICENSES.md) (generated from `configs/data_registry.yaml`). Models trained on BRIGHT are treated as
non-commercial. The dataset page also names CC-BY-SA-4.0 in its metadata; this conflict is unresolved. The restricted events (mexico-hurricane, myanmar-hurricane, ukraine-conflict) are excluded from all
runs. No imagery, tiles or weights are stored in this repository.

## Repository layout

- `src/dmgcd/` — data pipeline (inventory, splits, tiling, shards), models, training, evaluation, gates.
- `configs/` — data, training and augmentation configs (baseline configs frozen by hash tests).
- `tools/kaggle/` — notebook generators; `tools/generate_github_figures.py` — README figures.
- `results/` — light result files (JSON/CSV/MD) of G0–G2; `docs/` — report, audit, figures.
- `AGENTS.md` / `CLAUDE.md` — working instructions for coding agents (kept as used during the project).

## Licence and copyright

Copyright © 2026 freeknowledge2. **All rights reserved.** This is proprietary software, not open source: no
permission is granted to copy, modify, distribute or use it commercially without the owner's prior written consent.
See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Third-party data, weights and code keep their own licences
(see [`LICENSES.md`](LICENSES.md) above).

The technical report, version 1.1 ([`docs/REPORT_EN.pdf`](docs/REPORT_EN.pdf)), is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code remains all rights reserved.

## Podsumowanie (PL)

Projekt sprawdzał, czy obraz SAR wykonany po katastrofie pomaga w ocenie uszkodzeń budynków, gdy model dostaje
także zdjęcie optyczne sprzed zdarzenia (dane BRIGHT). Przebieg zgodnie z protokołem:

- bramka G0 wskazała model A_r34;
- bramka G1 zakończyła się wynikiem PASS: na zdarzeniach znanych z treningu model z SAR miał wyższy wynik (+0,141 F1,
  głównie dzięki zdarzeniu la_palma), a na trzech nowych zdarzeniach różnica wyniosła +0,008 z przedziałem od −0,068 do
  +0,070, więc dane nie rozstrzygają, czy SAR tam pomaga, czy szkodzi;
- bramka G2 na oficjalnym splicie BRIGHT dała IoU klasy „uszkodzony” 0,204, a po jedynej rundzie diagnostycznej
  0,209, czyli mniej niż próg projektu 0,25. Oznacza to decyzję **STOP_I3**.

Badanie jako całość nie było prerejestrowane: G0 i część G1 korzystają z wcześniejszych runów (sprostowania:
[`docs/CORRECTIONS.md`](docs/CORRECTIONS.md)). Własny potok nie jest dalej rozwijany. Otwarte pozostają dwie sprawy:
ręczny przegląd wag DamageLoss i normalizacji pre/post oraz powtórzenie G1 na oficjalnym kodzie BRIGHT/ChangeMamba. Szczegóły:
[`docs/RAPORT_G0_G2_STOP_I3.md`](docs/RAPORT_G0_G2_STOP_I3.md) (3 grudnia 2026 r. poprawiono w nim wyłącznie
język, liczby i wnioski pozostały bez zmian).
