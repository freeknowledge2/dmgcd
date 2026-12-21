# Corrections and clarifications (2026-12-19, extended 2026-12-20)

This file corrects how the study was described. It changes no measurement, no threshold and no recorded decision: G1 = PASS,
G2 round 0 = REPAIR, G2 round 1 = STOP_I3. These documents are kept as they were written: `RESEARCH_PROTOCOL.md`,
`docs/AUDYT_PROJEKTU.md`, `docs/RAPORT_G0_G2_STOP_I3.md` and everything in `results/`.

`docs/REPORT_EN.pdf` now holds the revised report, [version 1.1](https://doi.org/10.5281/zenodo.25449170).
[Version 1](https://doi.org/10.5281/zenodo.25422875) remains available on Zenodo and in the Git history.

KnowledgeDock directed the project and oversaw testing. The checks below used published result files. Claude Code made the first pass. Codex repeated the G1 event
contrasts and the G2 metrics, also with functions written by a local Qwen3-4B model. No training run was repeated. A human
review of these corrections is still open.

## 1. Order of events

| Time | Event | What the date rests on |
|---|---|---|
| before 2026-12-01 | Stage-4 training runs: A_r34 (3 seeds), B (3 seeds), A_noshift | the audit and G0 refer to them as finished |
| 2026-12-01 | project audit; discusses earlier results and proposes gates | date written in the document; committed 2026-12-03 (`c860bfc`) |
| 2026-12-01 19:58:59 +01:00 | first known version of the protocol, `30dc7d9` | Git; three more commits carry the same second, so they were written together |
| 2026-12-01 23:32:38 UTC | G1 decision | `results/g1/decision.json`; the session lasted 3.6 h |
| 2026-12-02 08:47 and 15:14 +01:00 | protocol edits on how G2 is run (`248816a`, `f022887`) | Git |
| 2026-12-02 20:43 UTC | G2 decisions | `results/g2/`; the session lasted 3.5 h |
| 2026-12-15 | protocol 1.1 adds E1 (`160fd04`), after the G2 result was known | Git; no E1 result is in the repository |

By these dates the G1 and G2 rules were written before the G1 and G2 decisions were computed. Git dates are set by the author's
computer and no independent timestamp is available. The study as a whole was not pre-registered:

- G0 is a retrospective analysis of finished runs.
- The SAR arm of G1 reuses two of those runs (A_r34, seeds 0 and 1). Their results were known when the G1 rule was written.
  Only the optical-only runs were new.

Current descriptions therefore no longer use "pre-registered". Version 1 of the report keeps its original title.

## 2. The G1 rule in the audit and in the protocol differ

| Source | Stop | Continue |
|---|---|---|
| Audit, G1 (a) and (b) | Δ < 0.02 on OOD **or** the CI covers 0 on OOD and test | Δ ≥ 0.02 with CI > 0 on at least one split |
| Protocol, G1 | Δ(OOD) < 0.02 **and** no split with a CI lower bound > 0 | the same, and PASS is checked first |

With the G1 result (OOD +0.008; IID +0.141, CI [0.072; 0.216]) both audit rules hold at once, so the audit gives no unique answer.
The protocol gives PASS, and that is what the code computes and `decision.json` stores. The decision stands. A reader who holds the
first audit rule would have stopped here.

## 3. What G1 supports

- PASS on one split was enough, and that split was IID. PASS does not mean that SAR helped on unseen events.
- The intervals come from resampling scenes within fixed events and fixed training runs (two seeds). They leave out the variation
  between disasters and most of the variation between training runs.
- OOD: +0.008, CI [−0.068; 0.070]. The interval contains losses and gains several times larger than the 0.02 threshold. It shows
  neither a benefit nor the absence of an effect, and it is not evidence of equivalence.
- IID and OOD were not compared with each other. "The gain vanishes on new disasters" was not tested.
- The sign of the OOD mean depends on single events. Leaving out bata-explosion gives +0.035, marshall-wildfire −0.005,
  noto-earthquake −0.005. On `best.pt` it is −0.005.
- Leaving out la_palma-volcano lowers the IID mean from +0.141 to +0.014.
- F1_destroyed on test_iid (+0.276) averages two events only, la_palma-volcano (+0.526) and turkey-earthquake (+0.026). The other two
  fall below the minimum number of destroyed pixels.
- A rule that marks every building pixel as damaged has a macro F1_any_damage of 0.074 on test_iid and 0.184 on ood_test.
  On ood_test both models score lower (SAR 0.143, optical only 0.135). On test_iid only the SAR model scores higher (0.186, against 0.045 for optical only).
  This comparison was added after the results were known.

## 4. What G2 supports

- One seed per round, on 11 of the 14 BRIGHT events and 697 of the 878 official test images.
- IoU_damaged 0.204 and 0.209 are below 0.25, so STOP_I3 follows from the protocol. The 0.25 and 0.30 thresholds are project rules
  derived from literature results on 14 events. No reference model was run on the same 11 events, so this is not a comparison with
  the literature.
- The result depends on the mix of events: leaving out turkey-earthquake gives 0.283 and 0.272, above 0.25.

## 5. The manual review in the G2 diagnostic round was not done

The protocol required a manual review of the `DamageLoss` weights and of the pre/post normalisation before round 1. It was not done
before the study was closed. That departure from the protocol stays open. The notes below come from a later reading of the code
by an AI assistant and do not replace the review.

| Topic | Code | Recorded for the published runs |
|---|---|---|
| Class weights | `losses.compute_class_weights`: f^−0.5 from training pixels, mean 1, clipped to [0.5, 10] | Stage 3 (`configs/stage_records/stage3-t4.yaml`): 0.5 / 1.546 / 1.082. The lower clip is active: without it the intact class would get about 0.37, so damaged:intact is 3.1 instead of about 4.2. **G2 weights: not published.** |
| Sampler | `configs/aug.yaml`: tile weight = base + a constant when the tile has damaged or destroyed pixels | the sampler does not separate damaged from destroyed |
| Order of transforms | uint8 / 255 → augmentation → normalisation; evaluation skips the augmentation | `GpuPairAugment.forward`, same function for training and evaluation |
| Pre image | ImageNet mean and SD | `use_imagenet_norm: true` |
| Post image | mean and SD from `stats.json` | G2 used the statistics of the dmgcd training split, not of the official split |
| SAR units | `legacy` augmentation assumes linear amplitude | probe: UNDETERMINED (median skewness 0.53, events from −0.29 to 1.03) |
| Optical-only input | post set to zero after normalisation | `models/registry.py`, training and evaluation |
| Prediction | building where sigmoid ≥ 0.5, then the arg max of the damage head | `eval.py`, `evaluate_run.py` |

No contradiction between training and evaluation was found in the code. That does not show that these settings are good, nor that they
explain the low IoU_damaged. Answering that needs the G2 `class_weights.json` and controlled runs.

## 6. Changes in the code

- `dmgcd.gates` refuses to decide on missing, non-numeric, NaN, infinite or out-of-range input (`DataIntegrityError`, exit code 3).
  Before, `decide_g2` with a NaN IoU in round 1 returned PASS_WITH_CAVEAT, which allows G3, and an undefined OOD result in G1 was
  recorded as STOP_I2. A test that expected the latter was replaced.
- E1 keeps its decision codes. Its texts no longer name a cause ("not attainable", "the gap is in the dmgcd pipeline", "both
  contribute"), because one reference model on one test set cannot show it. Protocol 1.1 still contains the original wording.
- The bootstrap reports how many replicates were requested, valid, incomplete (fewer events than the point estimate) and undefined.
  The estimator is the same. For the published G1 intervals these counts are unknown: they need the per-scene confusion counts
  (`per_tile_counts_last.parquet` with `event`, `raw_id` and the 16 count columns `c_00` to `c_33`), which were not published.
- The official split lists are checked byte by byte. A Windows checkout made before `.gitattributes` was changed keeps CRLF line
  endings and fails that check; the error message now says so. Make a fresh checkout and leave the recorded hashes as they are.
  An ID repeated within one list is now an error as well.
- The stored decisions and the bootstrap numbers of the old and new code are identical on the same input.

## 7. Number corrections

| Where | Was | Correct | Source |
|---|---|---|---|
| README, RAPORT: G2 round 1, best, F1_any_damage | 0.673 | 0.672 | 0.672479 in `results/g2/runs/` |
| RAPORT: G2 round 0, last, background IoU | 0,960 | 0,959 | 0.95947 in `results/g2/decision_round0/decision.json` |

No decision depends on either number.

## Exploratory paired comparisons across events

Run the following command at the repository root with Python 3.10+ and pytest. It prints event differences,
leave-one-event-out results, exact tail counts and SHA-256 digests of the six input files.

```sh
python -m pytest -q -s tests/test_event_comparisons.py
```

| Comparison | Events | Difference | Two-sided tail | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1, test_iid, any-damage F1 | 4 | +0.14115 | 4/16 | 0.2500 | 0.75 |
| G1, ood_test, any-damage F1 | 3 | +0.00846 | 8/8 | 1.0000 | 1.00 |
| G2, pooled damaged-class IoU | 11 | +0.00457 | 1900/2048 | 0.9277 | 1.00 |

G1 subtracts optical-only F1 from SAR F1 within seed and event, then averages over seeds and events.
G2 subtracts round 0 from round 1. For each assignment the test swaps whole confusion matrices within
events and recomputes IoU from pooled counts. Averaging event IoUs would change the estimand.

Each test enumerates every possible within-event swap and counts absolute differences at least as large as observed.
The p-values assume that all these assignments are equally likely under the null. The events were selected,
and each comparison shares trained models across events. Exchangeability is an assumption. With only three
held-out events, even perfect agreement in direction gives a two-sided p-value of at least 0.25.

The Holm adjustment covers these three exploratory comparisons only. They were chosen after the results were
known. They do not establish equivalence or change the original decisions. The scene bootstrap answers a
different question because it keeps the events fixed.
