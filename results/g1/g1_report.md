# G1: optical+SAR − optical-only (last.pt)

**Decyzja: PASS**

- test_iid: ΔF1_any_damage = 0.141 (95% CI [0.072; 0.216], P(Δ>0) = 1.00, events ['haiti-earthquake', 'la_palma-volcano', 'morocco-earthquake', 'turkey-earthquake'])
- ood_test: ΔF1_any_damage = 0.008 (95% CI [-0.068; 0.070], P(Δ>0) = 0.52, events ['bata-explosion', 'marshall-wildfire', 'noto-earthquake'])
- PASS: Δ ≥ 0.02 and CI lower bound > 0 on ['test_iid']

| split | metric | SAR | optical | Δ | 95% CI | P(Δ>0) | Δ per zdarzenie |
|---|---|---|---|---|---|---|---|
| test_iid | F1_any_damage | 0.186 | 0.045 | 0.141 | [0.072; 0.216] | 1.00 | haiti-earthquake: 0.000, la_palma-volcano: 0.522, morocco-earthquake: 0.002, turkey-earthquake: 0.040 |
| test_iid | F1_destroyed | 0.337 | 0.061 | 0.276 | [0.140; 0.402] | 1.00 | la_palma-volcano: 0.526, turkey-earthquake: 0.026 |
| ood_test | F1_any_damage | 0.143 | 0.135 | 0.008 | [-0.068; 0.070] | 0.52 | bata-explosion: -0.045, marshall-wildfire: 0.036, noto-earthquake: 0.035 |
| ood_test | F1_destroyed | 0.116 | 0.110 | 0.006 | [-0.058; 0.060] | 0.50 | bata-explosion: -0.020, marshall-wildfire: 0.033, noto-earthquake: 0.005 |
