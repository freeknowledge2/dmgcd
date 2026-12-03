# G0: linia bazowa w protokole badawczym 1.0 (2026-12-01)

Makro po zdarzeniach (średnia ± SD po seedach). `last` jest punktem raportowania naukowego, `best` jest pomocniczy.

## F1_any_damage

| model | split | last | best |
|---|---|---|---|
| A_noshift | test_iid | 0.200 ± nan (n=1) | 0.230 ± nan (n=1) |
| A_noshift | ood_test | 0.131 ± nan (n=1) | 0.161 ± nan (n=1) |
| A_r34 | test_iid | 0.197 ± 0.024 (n=3) | 0.201 ± 0.035 (n=3) |
| A_r34 | ood_test | 0.158 ± 0.026 (n=3) | 0.149 ± 0.036 (n=3) |
| B | test_iid | 0.194 ± 0.050 (n=3) | 0.194 ± 0.026 (n=3) |
| B | ood_test | 0.029 ± 0.020 (n=3) | 0.037 ± 0.013 (n=3) |

## F1_destroyed

| model | split | last | best |
|---|---|---|---|
| A_noshift | test_iid | 0.391 ± nan (n=1) | 0.450 ± nan (n=1) |
| A_noshift | ood_test | 0.099 ± nan (n=1) | 0.158 ± nan (n=1) |
| A_r34 | test_iid | 0.366 ± 0.062 (n=3) | 0.375 ± 0.082 (n=3) |
| A_r34 | ood_test | 0.141 ± 0.053 (n=3) | 0.138 ± 0.045 (n=3) |
| B | test_iid | 0.371 ± 0.076 (n=3) | 0.388 ± 0.053 (n=3) |
| B | ood_test | 0.019 ± 0.014 (n=3) | 0.023 ± 0.006 (n=3) |

## F1_damaged_aux

| model | split | last | best |
|---|---|---|---|
| A_noshift | test_iid | 0.009 ± nan (n=1) | 0.009 ± nan (n=1) |
| A_noshift | ood_test | 0.042 ± nan (n=1) | 0.042 ± nan (n=1) |
| A_r34 | test_iid | 0.020 ± 0.003 (n=3) | 0.019 ± 0.006 (n=3) |
| A_r34 | ood_test | 0.032 ± 0.002 (n=3) | 0.028 ± 0.025 (n=3) |
| B | test_iid | 0.006 ± 0.004 (n=3) | 0.007 ± 0.007 (n=3) |
| B | ood_test | 0.011 ± 0.010 (n=3) | 0.008 ± 0.006 (n=3) |

## mIoU_official

| model | split | last | best |
|---|---|---|---|
| A_noshift | test_iid | 0.446 ± nan (n=1) | 0.446 ± nan (n=1) |
| A_noshift | ood_test | 0.380 ± nan (n=1) | 0.380 ± nan (n=1) |
| A_r34 | test_iid | 0.445 ± 0.005 (n=3) | 0.439 ± 0.008 (n=3) |
| A_r34 | ood_test | 0.378 ± 0.011 (n=3) | 0.377 ± 0.013 (n=3) |
| B | test_iid | 0.458 ± 0.011 (n=3) | 0.453 ± 0.005 (n=3) |
| B | ood_test | 0.372 ± 0.006 (n=3) | 0.369 ± 0.005 (n=3) |

## IoU_damaged

| model | split | last | best |
|---|---|---|---|
| A_noshift | test_iid | 0.007 ± nan (n=1) | 0.003 ± nan (n=1) |
| A_noshift | ood_test | 0.017 ± nan (n=1) | 0.016 ± nan (n=1) |
| A_r34 | test_iid | 0.004 ± 0.001 (n=3) | 0.004 ± 0.001 (n=3) |
| A_r34 | ood_test | 0.010 ± 0.002 (n=3) | 0.011 ± 0.009 (n=3) |
| B | test_iid | 0.001 ± 0.001 (n=3) | 0.001 ± 0.001 (n=3) |
| B | ood_test | 0.005 ± 0.005 (n=3) | 0.004 ± 0.002 (n=3) |

## Per zdarzenie (last, średnia po seedach)

| model | split | event | F1_any_damage | F1_destroyed | F1_damaged_aux | F1_loc | px_gt_any_damage |
|---|---|---|---|---|---|---|---|
| A_noshift | ood_test | bata-explosion | 0.001 | 0.000 | 0.002 | 0.700 | 551890 |
| A_noshift | ood_test | marshall-wildfire | 0.217 | 0.210 | 0.075 | 0.710 | 396710 |
| A_noshift | ood_test | noto-earthquake | 0.176 | 0.086 | 0.048 | 0.689 | 700086 |
| A_noshift | test_iid | beirut-explosion | nan | nan | nan | 0.860 | 0 |
| A_noshift | test_iid | congo-volcano | 0.000 | 0.000 | nan | 0.797 | 564 |
| A_noshift | test_iid | haiti-earthquake | 0.000 | 0.000 | 0.000 | 0.825 | 18948 |
| A_noshift | test_iid | la_palma-volcano | 0.679 | 0.681 | 0.095 | 0.934 | 509528 |
| A_noshift | test_iid | libya-flood | nan | nan | nan | 0.841 | 0 |
| A_noshift | test_iid | morocco-earthquake | 0.000 | 0.000 | 0.000 | 0.836 | 30302 |
| A_noshift | test_iid | turkey-earthquake | 0.119 | 0.101 | 0.028 | 0.900 | 1482789 |
| A_r34 | ood_test | bata-explosion | 0.005 | 0.010 | 0.000 | 0.722 | 551890 |
| A_r34 | ood_test | marshall-wildfire | 0.225 | 0.230 | 0.041 | 0.712 | 396710 |
| A_r34 | ood_test | noto-earthquake | 0.244 | 0.183 | 0.055 | 0.612 | 700086 |
| A_r34 | test_iid | beirut-explosion | nan | nan | nan | 0.862 | 0 |
| A_r34 | test_iid | congo-volcano | 0.165 | 0.167 | nan | 0.793 | 564 |
| A_r34 | test_iid | haiti-earthquake | 0.000 | 0.000 | 0.000 | 0.827 | 18948 |
| A_r34 | test_iid | la_palma-volcano | 0.660 | 0.662 | 0.001 | 0.936 | 509528 |
| A_r34 | test_iid | libya-flood | nan | nan | nan | 0.835 | 0 |
| A_r34 | test_iid | morocco-earthquake | 0.002 | 0.000 | 0.000 | 0.771 | 30302 |
| A_r34 | test_iid | turkey-earthquake | 0.127 | 0.069 | 0.059 | 0.898 | 1482789 |
| B | ood_test | bata-explosion | 0.000 | 0.000 | 0.000 | 0.736 | 551890 |
| B | ood_test | marshall-wildfire | 0.075 | 0.046 | 0.028 | 0.742 | 396710 |
| B | ood_test | noto-earthquake | 0.011 | 0.012 | 0.003 | 0.677 | 700086 |
| B | test_iid | beirut-explosion | nan | nan | nan | 0.893 | 0 |
| B | test_iid | congo-volcano | 0.079 | 0.182 | nan | 0.834 | 564 |
| B | test_iid | haiti-earthquake | 0.000 | 0.000 | 0.000 | 0.822 | 18948 |
| B | test_iid | la_palma-volcano | 0.685 | 0.687 | 0.000 | 0.947 | 509528 |
| B | test_iid | libya-flood | nan | nan | nan | 0.851 | 0 |
| B | test_iid | morocco-earthquake | 0.025 | 0.042 | 0.000 | 0.874 | 30302 |
| B | test_iid | turkey-earthquake | 0.065 | 0.054 | 0.018 | 0.919 | 1482789 |

## Porównania (sparowany bootstrap po scenach w obrębie zdarzeń, Δ = x − y)

| x − y | checkpoint | split | metric | Δ | 95% CI | P(Δ>0) |
|---|---|---|---|---|---|---|
| A_r34 − B | last | test_iid | F1_any_damage | 0.004 | [-0.044; 0.034] | 0.52 |
| A_r34 − B | last | test_iid | F1_destroyed | -0.005 | [-0.100; 0.054] | 0.45 |
| A_r34 − A_noshift | last | test_iid | F1_any_damage | -0.003 | [-0.031; 0.014] | 0.39 |
| A_r34 − A_noshift | last | test_iid | F1_destroyed | -0.026 | [-0.095; 0.013] | 0.12 |
| A_r34 − B | last | ood_test | F1_any_damage | 0.129 | [0.056; 0.187] | 1.00 |
| A_r34 − B | last | ood_test | F1_destroyed | 0.122 | [0.048; 0.168] | 1.00 |
| A_r34 − A_noshift | last | ood_test | F1_any_damage | 0.027 | [-0.013; 0.059] | 0.88 |
| A_r34 − A_noshift | last | ood_test | F1_destroyed | 0.042 | [-0.028; 0.091] | 0.86 |
| A_r34 − B | best | test_iid | F1_any_damage | 0.007 | [-0.009; 0.034] | 0.79 |
| A_r34 − B | best | test_iid | F1_destroyed | -0.013 | [-0.046; 0.045] | 0.34 |
| A_r34 − A_noshift | best | test_iid | F1_any_damage | -0.029 | [-0.069; 0.019] | 0.16 |
| A_r34 − A_noshift | best | test_iid | F1_destroyed | -0.075 | [-0.169; 0.035] | 0.11 |
| A_r34 − B | best | ood_test | F1_any_damage | 0.111 | [0.029; 0.176] | 1.00 |
| A_r34 − B | best | ood_test | F1_destroyed | 0.115 | [0.038; 0.169] | 1.00 |
| A_r34 − A_noshift | best | ood_test | F1_any_damage | -0.012 | [-0.027; 0.008] | 0.12 |
| A_r34 − A_noshift | best | ood_test | F1_destroyed | -0.021 | [-0.045; 0.010] | 0.10 |

## Ostrzeżenia o liczebności

- A_noshift/best/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/best/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/best/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/best/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/best/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_noshift/best/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_noshift/best/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- A_noshift/last/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/last/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/last/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/last/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_noshift/last/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_noshift/last/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_noshift/last/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- A_r34/best/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_r34/best/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_r34/best/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_r34/best/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_r34/best/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_r34/best/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_r34/best/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- A_r34/last/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_r34/last/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_r34/last/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_r34/last/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_r34/last/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_r34/last/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_r34/last/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- B/best/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- B/best/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- B/best/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- B/best/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- B/best/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- B/best/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- B/best/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- B/last/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- B/last/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- B/last/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- B/last/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- B/last/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- B/last/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- B/last/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
