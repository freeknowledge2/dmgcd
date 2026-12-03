# G0: linia bazowa w protokole badawczym 1.0 (2026-12-01)

Makro po zdarzeniach (średnia ± SD po seedach). `last` jest punktem raportowania naukowego, `best` jest pomocniczy.

## F1_any_damage

| model | split | last | best |
|---|---|---|---|
| A_optical_only | test_iid | 0.045 ± 0.014 (n=2) | 0.045 ± 0.001 (n=2) |
| A_optical_only | ood_test | 0.135 ± 0.015 (n=2) | 0.139 ± 0.009 (n=2) |
| A_r34 | test_iid | 0.186 ± 0.020 (n=2) | 0.184 ± 0.024 (n=2) |
| A_r34 | ood_test | 0.143 ± 0.001 (n=2) | 0.133 ± 0.034 (n=2) |

## F1_destroyed

| model | split | last | best |
|---|---|---|---|
| A_optical_only | test_iid | 0.061 ± 0.033 (n=2) | 0.068 ± 0.023 (n=2) |
| A_optical_only | ood_test | 0.110 ± 0.036 (n=2) | 0.131 ± 0.008 (n=2) |
| A_r34 | test_iid | 0.337 ± 0.053 (n=2) | 0.337 ± 0.070 (n=2) |
| A_r34 | ood_test | 0.116 ± 0.042 (n=2) | 0.112 ± 0.003 (n=2) |

## F1_damaged_aux

| model | split | last | best |
|---|---|---|---|
| A_optical_only | test_iid | 0.022 ± 0.004 (n=2) | 0.018 ± 0.008 (n=2) |
| A_optical_only | ood_test | 0.027 ± 0.006 (n=2) | 0.032 ± 0.023 (n=2) |
| A_r34 | test_iid | 0.019 ± 0.003 (n=2) | 0.016 ± 0.006 (n=2) |
| A_r34 | ood_test | 0.033 ± 0.001 (n=2) | 0.027 ± 0.035 (n=2) |

## mIoU_official

| model | split | last | best |
|---|---|---|---|
| A_optical_only | test_iid | 0.418 ± 0.000 (n=2) | 0.405 ± 0.011 (n=2) |
| A_optical_only | ood_test | 0.315 ± 0.001 (n=2) | 0.330 ± 0.008 (n=2) |
| A_r34 | test_iid | 0.445 ± 0.007 (n=2) | 0.435 ± 0.003 (n=2) |
| A_r34 | ood_test | 0.376 ± 0.014 (n=2) | 0.370 ± 0.001 (n=2) |

## IoU_damaged

| model | split | last | best |
|---|---|---|---|
| A_optical_only | test_iid | 0.005 ± 0.001 (n=2) | 0.004 ± 0.002 (n=2) |
| A_optical_only | ood_test | 0.006 ± 0.001 (n=2) | 0.013 ± 0.009 (n=2) |
| A_r34 | test_iid | 0.004 ± 0.001 (n=2) | 0.004 ± 0.001 (n=2) |
| A_r34 | ood_test | 0.011 ± 0.002 (n=2) | 0.009 ± 0.012 (n=2) |

## Per zdarzenie (last, średnia po seedach)

| model | split | event | F1_any_damage | F1_destroyed | F1_damaged_aux | F1_loc | px_gt_any_damage |
|---|---|---|---|---|---|---|---|
| A_optical_only | ood_test | bata-explosion | 0.047 | 0.022 | 0.013 | 0.704 | 551890 |
| A_optical_only | ood_test | marshall-wildfire | 0.157 | 0.151 | 0.016 | 0.671 | 396710 |
| A_optical_only | ood_test | noto-earthquake | 0.199 | 0.156 | 0.052 | 0.342 | 700086 |
| A_optical_only | test_iid | beirut-explosion | nan | nan | nan | 0.865 | 0 |
| A_optical_only | test_iid | congo-volcano | 0.003 | 0.003 | nan | 0.789 | 564 |
| A_optical_only | test_iid | haiti-earthquake | 0.000 | 0.000 | 0.000 | 0.812 | 18948 |
| A_optical_only | test_iid | la_palma-volcano | 0.093 | 0.093 | 0.000 | 0.927 | 509528 |
| A_optical_only | test_iid | libya-flood | nan | nan | nan | 0.839 | 0 |
| A_optical_only | test_iid | morocco-earthquake | 0.001 | 0.000 | 0.001 | 0.826 | 30302 |
| A_optical_only | test_iid | turkey-earthquake | 0.086 | 0.030 | 0.065 | 0.899 | 1482789 |
| A_r34 | ood_test | bata-explosion | 0.002 | 0.002 | 0.000 | 0.724 | 551890 |
| A_r34 | ood_test | marshall-wildfire | 0.193 | 0.184 | 0.049 | 0.709 | 396710 |
| A_r34 | ood_test | noto-earthquake | 0.235 | 0.161 | 0.052 | 0.608 | 700086 |
| A_r34 | test_iid | beirut-explosion | nan | nan | nan | 0.861 | 0 |
| A_r34 | test_iid | congo-volcano | 0.248 | 0.250 | nan | 0.787 | 564 |
| A_r34 | test_iid | haiti-earthquake | 0.000 | 0.000 | 0.000 | 0.826 | 18948 |
| A_r34 | test_iid | la_palma-volcano | 0.616 | 0.618 | 0.000 | 0.937 | 509528 |
| A_r34 | test_iid | libya-flood | nan | nan | nan | 0.841 | 0 |
| A_r34 | test_iid | morocco-earthquake | 0.003 | 0.000 | 0.000 | 0.777 | 30302 |
| A_r34 | test_iid | turkey-earthquake | 0.127 | 0.056 | 0.056 | 0.898 | 1482789 |

## Porównania (sparowany bootstrap po scenach w obrębie zdarzeń, Δ = x − y)

| x − y | checkpoint | split | metric | Δ | 95% CI | P(Δ>0) |
|---|---|---|---|---|---|---|
| A_r34 − A_optical_only | last | test_iid | F1_any_damage | 0.141 | [0.072; 0.216] | 1.00 |
| A_r34 − A_optical_only | last | test_iid | F1_destroyed | 0.276 | [0.140; 0.402] | 1.00 |
| A_r34 − A_optical_only | last | ood_test | F1_any_damage | 0.008 | [-0.068; 0.070] | 0.52 |
| A_r34 − A_optical_only | last | ood_test | F1_destroyed | 0.006 | [-0.058; 0.060] | 0.50 |
| A_r34 − A_optical_only | best | test_iid | F1_any_damage | 0.138 | [0.049; 0.238] | 1.00 |
| A_r34 − A_optical_only | best | test_iid | F1_destroyed | 0.269 | [0.084; 0.418] | 1.00 |
| A_r34 − A_optical_only | best | ood_test | F1_any_damage | -0.005 | [-0.081; 0.052] | 0.35 |
| A_r34 − A_optical_only | best | ood_test | F1_destroyed | -0.019 | [-0.080; 0.041] | 0.21 |

## Ostrzeżenia o liczebności

- A_optical_only/best/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/best/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/best/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/best/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/best/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_optical_only/best/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_optical_only/best/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
- A_optical_only/last/ood_test: px_gt_damaged: event bata-explosion holds 57.7% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/last/test_iid: px_gt_damaged: event turkey-earthquake holds 96.2% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/last/test_iid: px_gt_destroyed: event la_palma-volcano holds 60.9% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/last/test_iid: px_gt_any_damage: event turkey-earthquake holds 72.6% of the split's GT pixels (pooled value = mostly this event)
- A_optical_only/last/test_iid: F1_any_damage: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, libya-flood
- A_optical_only/last/test_iid: F1_destroyed: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, haiti-earthquake, libya-flood, morocco-earthquake
- A_optical_only/last/test_iid: F1_damaged_aux: excluded from the macro mean for < 10000 GT pixels: beirut-explosion, congo-volcano, la_palma-volcano, libya-flood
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
