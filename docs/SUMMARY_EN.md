# dmgcd: summary in English

[Report v1.1](https://doi.org/10.5281/zenodo.25449170) revises the interpretation of [version 1](https://doi.org/10.5281/zenodo.25422875) and adds [exploratory event comparisons](CORRECTIONS.md#exploratory-paired-comparisons-across-events). The archived measurements and decisions are unchanged.

**Question.** Does adding post-event SAR to pre-event optical imagery improve building-damage mapping (intact / damaged / destroyed) on the BRIGHT dataset?

**Method.** Decisions followed written rules with numeric thresholds (gates G0-G2). By the Git dates the rules were written before the G1 and G2 decisions were computed. G0 analysed finished runs, and G1 reused two of them as its SAR arm, so the study as a whole was not pre-registered. Details: [CORRECTIONS.md](CORRECTIONS.md).

**Results.**
- On disasters seen in training, the model with SAR had a higher F1 for "any damage" (+0.141, 95% CI 0.072 to 0.216), but most of the gain came from one event (la_palma-volcano).
- On three disasters the model never saw, the difference was +0.008 (95% CI -0.068 to 0.070). The interval includes both a useful gain and a loss, so this is neither evidence of a benefit nor evidence of no effect.
- On the official BRIGHT split, building detection was good (F1 0.883), but IoU for the damaged class stayed around 0.21, below the project threshold of 0.25 (one seed, 11 of 14 events, 697 of 878 official test images).

**Outcome.** The programme was closed on 2026-12-02 with a negative result (label STOP_I3). The damaged-class IoU stayed below the stopping threshold, so development was stopped. The manual review of loss weights and normalisation planned for the last diagnostic round was not done, and the cause of the low IoU is unknown.

**Why publish it.** The per-event results show how much of an average gain can come from a single event, and how little three unseen events can settle.

**Reproducibility.** The CPU tests need no data, weights or GPU. No imagery, tiles or weights are stored in the repository, and the training runs were not repeated. Most optical BRIGHT imagery is CC-BY-NC-4.0. The research protocol and main report are in Polish.

**Licence.** Code: all rights reserved (see LICENSE). Technical report: CC BY 4.0.
