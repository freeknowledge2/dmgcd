# dmgcd: summary in English

**Question.** Does adding post-event SAR to pre-event optical imagery improve building-damage mapping (intact / damaged / destroyed) on the BRIGHT dataset?

**Method.** The programme was pre-registered: success thresholds (gates G0-G2) were fixed before the results were known.

**Results.**
- On disasters seen in training, SAR improved F1 for "any damage" by +0.141, but most of the gain came from one event (la_palma-volcano).
- On disasters the model never saw, the SAR gain was +0.008, with a confidence interval spanning zero.
- On the official BRIGHT split, building detection was good (F1 0.883), but IoU for the damaged class stayed around 0.21, below the pre-registered threshold of 0.25.

**Outcome.** The programme was closed on 2026-12-02 with a negative result (label STOP_I3). The pipeline did not reach literature-level performance on the damaged class, so development was stopped.

**Why publish it.** Pre-registered negative results are rare. The seen-versus-unseen split shows how a headline gain can come from a single event and vanish on new disasters.

**Reproducibility.** 464 CPU tests pass. No data or weights are stored in the repo. Most optical BRIGHT imagery is CC-BY-NC-4.0. The research protocol and main report are in Polish.

**Licence.** All rights reserved (see LICENSE).
