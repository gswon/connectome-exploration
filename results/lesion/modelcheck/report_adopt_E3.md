# Adoption review E3 (decision 1 gates; frozen contract R0a)

## Gate 1: stability (10 s, last second, 60 seeds)

| dt | model | protocol | n | (a) PN > 20 | (b) LN-exc > 20 | (c) AL type > 40 | any event | 95% upper | late PN / LN-exc Hz | DLMn > 20 (Hz) | FR1 > 20 (Hz) | SLP314 > 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | intact | B0_blank | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 0 (0) | 0 (0) | 0 |
| 0.5 | intact | B0_DM1_pulse | 60 | 60 | 60 | 60 | 60 | 1.000 | 76.9 / 134.6 | 60 (147) | 60 (218) | 60 |
| 0.5 | intact | B0_food_pulse | 60 | 60 | 60 | 60 | 60 | 1.000 | 77.1 / 134.6 | 60 (147) | 60 (218) | 60 |
| 0.5 | intact | B1_blank | 60 | 60 | — | — | 60 | 1.000 | 78.5 / 135.5 | 60 (148) | 60 (218) | 60 |
| 0.5 | intact | B6_blank | 60 | 60 | — | — | 60 | 1.000 | 83.4 / 138.9 | 60 (147) | 60 (218) | 60 |
| 0.5 | intact | B6_off | 60 | 60 | 60 | 60 | 60 | 1.000 | 76.9 / 134.6 | 60 (147) | 60 (218) | 60 |
| 0.5 | refitv2_N1_r3_mu | B0_blank | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 0 (0) | 0 (0) | 0 |
| 0.5 | refitv2_N1_r3_mu | B0_DM1_pulse | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 12 (27) | 10 (33) | 0 |
| 0.5 | refitv2_N1_r3_mu | B0_food_pulse | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 25 (56) | 31 (103) | 2 |
| 0.5 | refitv2_N1_r3_mu | B1_blank | 60 | 0 | — | — | 0 | 0.049 | 0.2 / 0.1 | 1 (2) | 1 (3) | 0 |
| 0.5 | refitv2_N1_r3_mu | B6_blank | 60 | 0 | — | — | 0 | 0.049 | 2.6 / 16.4 | 60 (132) | 60 (198) | 21 |
| 0.5 | refitv2_N1_r3_mu | B6_off | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 46 (102) | 44 (143) | 3 |
| 0.5 | refitv2_none_mu | B0_blank | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 0 (0) | 0 (0) | 0 |
| 0.5 | refitv2_none_mu | B0_DM1_pulse | 60 | 60 | 60 | 60 | 60 | 1.000 | 58.1 / 116.7 | 60 (90) | 60 (182) | 0 |
| 0.5 | refitv2_none_mu | B0_food_pulse | 60 | 60 | 60 | 60 | 60 | 1.000 | 58.5 / 116.7 | 60 (90) | 60 (182) | 0 |
| 0.5 | refitv2_none_mu | B1_blank | 60 | 59 | — | — | 59 | 0.999 | 58.4 / 115.1 | 59 (91) | 59 (179) | 0 |
| 0.5 | refitv2_none_mu | B6_blank | 60 | 60 | — | — | 60 | 1.000 | 64.1 / 119.7 | 60 (96) | 60 (182) | 0 |
| 0.5 | refitv2_none_mu | B6_off | 60 | 60 | 60 | 60 | 60 | 1.000 | 57.9 / 116.6 | 60 (91) | 60 (182) | 0 |
| 0.25 | refitv2_N1_r3_mu | B0_blank | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 0 (0) | 0 (0) | 0 |
| 0.25 | refitv2_N1_r3_mu | B0_DM1_pulse | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 2 (4) | 2 (7) | 0 |
| 0.25 | refitv2_N1_r3_mu | B0_food_pulse | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 10 (22) | 20 (70) | 0 |
| 0.25 | refitv2_N1_r3_mu | B1_blank | 60 | 0 | — | — | 0 | 0.049 | 0.1 / 0.0 | 0 (0) | 0 (0) | 0 |
| 0.25 | refitv2_N1_r3_mu | B6_blank | 60 | 0 | — | — | 0 | 0.049 | 2.5 / 16.2 | 60 (132) | 60 (209) | 10 |
| 0.25 | refitv2_N1_r3_mu | B6_off | 60 | 0 | 0 | 0 | 0 | 0.049 | 0.0 / 0.0 | 40 (89) | 30 (101) | 2 |

Gate 1 (refitv2_N1_r3_mu, every protocol at dt 0.5 and 0.25, 0/60 events): **PASS**

## Gate 2: response floors (B0, 12 seeds, paired blank-subtracted; lower 95% bound must exceed the floor)

| dt | model | test | rise [95% CI] | floor | pass |
|---|---|---|---|---|---|
| 0.5 | intact | sugar100→MN9 | 16.1 [7.2, 25.0] | 10 | **no** |
| 0.5 | intact | loom100→DNp01 | 216.7 [214.5, 218.9] | 20 | yes |
| 0.5 | intact | dng100→leg | 7.3 [6.7, 8.0] | 5 | yes |
| 0.5 | intact | mdn100→leg_T3 | 11.4 [10.4, 12.5] | 5 | yes |
| 0.5 | intact | DM1+15→DM1_lPN | 187.2 [186.8, 187.7] | 10 | yes |
| 0.5 | intact | MDN T3 − T1 | 6.1 [5.7, 6.4] | 0.5 × intact 6.1 = 3.0 | yes |
| 0.5 | refitv2_N1_r3_mu | sugar100→MN9 | 29.2 [25.2, 33.2] | 10 | yes |
| 0.5 | refitv2_N1_r3_mu | loom100→DNp01 | 204.4 [204.1, 204.6] | 20 | yes |
| 0.5 | refitv2_N1_r3_mu | dng100→leg | 4.6 [4.4, 4.9] | 5 | **no** |
| 0.5 | refitv2_N1_r3_mu | mdn100→leg_T3 | 6.1 [5.9, 6.3] | 5 | yes |
| 0.5 | refitv2_N1_r3_mu | DM1+15→DM1_lPN | 71.7 [70.7, 72.6] | 10 | yes |
| 0.5 | refitv2_N1_r3_mu | MDN T3 − T1 | 5.1 [4.8, 5.4] | 0.5 × intact 6.1 = 3.0 | yes |
| 0.5 | refitv2_none_mu | sugar100→MN9 | 26.1 [23.8, 28.4] | 10 | yes |
| 0.5 | refitv2_none_mu | loom100→DNp01 | 181.8 [181.7, 182.0] | 20 | yes |
| 0.5 | refitv2_none_mu | dng100→leg | 3.5 [3.2, 3.8] | 5 | **no** |
| 0.5 | refitv2_none_mu | mdn100→leg_T3 | 5.8 [5.5, 6.1] | 5 | yes |
| 0.5 | refitv2_none_mu | DM1+15→DM1_lPN | 146.3 [145.7, 147.0] | 10 | yes |
| 0.5 | refitv2_none_mu | MDN T3 − T1 | 5.7 [5.4, 6.0] | 0.5 × intact 6.1 = 3.0 | yes |
| 0.25 | intact | sugar100→MN9 | 16.6 [7.8, 25.4] | 10 | **no** |
| 0.25 | intact | loom100→DNp01 | 229.6 [228.4, 230.9] | 20 | yes |
| 0.25 | intact | dng100→leg | 7.3 [6.7, 7.9] | 5 | yes |
| 0.25 | intact | mdn100→leg_T3 | 10.2 [8.6, 11.9] | 5 | yes |
| 0.25 | intact | DM1+15→DM1_lPN | 198.1 [197.5, 198.7] | 10 | yes |
| 0.25 | intact | MDN T3 − T1 | 6.4 [6.0, 6.8] | 0.5 × intact 6.4 = 3.2 | yes |
| 0.25 | refitv2_N1_r3_mu | sugar100→MN9 | 28.5 [26.3, 30.7] | 10 | yes |
| 0.25 | refitv2_N1_r3_mu | loom100→DNp01 | 206.3 [206.2, 206.5] | 20 | yes |
| 0.25 | refitv2_N1_r3_mu | dng100→leg | 4.3 [4.1, 4.5] | 5 | **no** |
| 0.25 | refitv2_N1_r3_mu | mdn100→leg_T3 | 5.6 [5.3, 5.8] | 5 | yes |
| 0.25 | refitv2_N1_r3_mu | DM1+15→DM1_lPN | 71.0 [70.0, 72.1] | 10 | yes |
| 0.25 | refitv2_N1_r3_mu | MDN T3 − T1 | 5.0 [4.6, 5.3] | 0.5 × intact 6.4 = 3.2 | yes |

Gate 2 (refitv2_N1_r3_mu, dt 0.5 and 0.25): **FAIL**

## Gate 3: selectivity (A2b gate, B0, 12 seeds; both frozen cue/doses must pass)

| model | cue | own rise (each) | 95% lower (own mean) | largest other PN (rise) | share others > 5 Hz | brain-wide extra | pass |
|---|---|---|---|---|---|---|---|
| intact | VA2+11 | VA2_adPN 124.5 | 123.1 | VP2_adPN (214.0) | 80% | 577800 | **no** |
| intact | GEOSMIN+15 | DA2_lPN 39.2 | 37.6 | DA1_lPN (0.0) | 0% | 809 | yes |
| refitv2_N1_r3_mu | VA2+11 | VA2_adPN 59.9 | 59.1 | DA1_lPN (0.0) | 0% | 3127 | yes |
| refitv2_N1_r3_mu | GEOSMIN+15 | DA2_lPN 43.7 | 42.4 | DA1_lPN (0.0) | 0% | 1137 | yes |
| refitv2_none_mu | VA2+11 | VA2_adPN 83.2 | 81.9 | VP2_adPN (174.2) | 78% | 328802 | **no** |
| refitv2_none_mu | GEOSMIN+15 | DA2_lPN 40.0 | 38.5 | DA1_lPN (0.0) | 0% | 951 | yes |

Gate 3 (refitv2_N1_r3_mu): **PASS**

## Gate 4: KC code (B0, +15 Hz/ORN, 400 ms, 12 seeds; responder = count − blank > 3√(blank+1))

| model | food-like responders % [CI] | odour B % | odour C % | Jaccard food–B | food–C | B–C | APL rise (food) | pass |
|---|---|---|---|---|---|---|---|---|
| intact | 19.00 [18.80, 19.19] | 16.24 | 15.03 | 0.79 | 0.76 | 0.88 | 423 | **no** |
| refitv2_N1_r3_mu | 2.36 [2.07, 2.65] | 0.57 | 0.25 | 0.00 | 0.00 | 0.00 | 108 | **no** |
| refitv2_none_mu | 14.41 [14.13, 14.69] | 12.12 | 10.69 | 0.68 | 0.67 | 0.81 | 371 | **no** |

Gate 4 (refitv2_N1_r3_mu): **FAIL** (Jaccard gated on the 12-seed mean; a seed with an empty union fails the gate)

## Gate 5: lesions (ORN 6 Hz, loom_both, 12 seeds; evoked = loom − blank, paired vs L0)

| model | L0 GF / DNX evoked | lesion | GF change % [CI] | DNX change % [CI] | pass |
|---|---|---|---|---|---|
| intact | 209 / 157 | L3 | -28.8 [-29.5, -28.0] | -0.5 [-0.8, -0.2] | yes |
| intact | 209 / 157 | L4 | -0.4 [-0.6, -0.2] | -96.8 [-97.1, -96.5] | yes |
| refitv2_N1_r3_mu | 204 / 157 | L3 | -35.4 [-36.2, -34.6] | -0.5 [-0.7, -0.4] | yes |
| refitv2_N1_r3_mu | 204 / 157 | L4 | -0.1 [-0.3, 0.1] | -98.8 [-99.1, -98.5] | yes |
| refitv2_none_mu | 179 / 132 | L3 | -33.2 [-33.8, -32.6] | -0.6 [-0.9, -0.4] | yes |
| refitv2_none_mu | 179 / 132 | L4 | -0.1 [-0.3, 0.1] | -97.9 [-98.1, -97.7] | yes |

Gate 5 (refitv2_N1_r3_mu): **PASS**

## Defect ledger (B0, dt 0.5, paired blank-subtracted Hz; not gated)

| model | legsugar→MDN | labellar sugar→PPL1 | labellar sugar→PAM | bitter→MN9 |
|---|---|---|---|---|
| intact | 33.8 [31.6, 36.1] | 35.1 [23.1, 47.1] | 0.3 [0.2, 0.4] | 0.0 [-0.1, 0.1] |
| refitv2_N1_r3_mu | 29.2 [23.4, 35.1] | 3.8 [1.7, 6.0] | 0.0 [-0.0, 0.0] | 0.0 [0.0, 0.0] |
| refitv2_none_mu | 35.7 [33.0, 38.4] | 0.0 [-0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

DLMn / FR1 / SLP314 late activity per protocol: gate 1 table. Flow→GF: E1/E2 (calibration flowGF, spikes per GF neuron per 400 ms; Hz = /0.4).
Hunger: not rerun in R1; F/F2 (report_F.md, report_F2.md) found no MN9 or PAM change under AKHR 12 Hz for intact and the N1 v2 refits (r3 included).

## Verdict for decision 1 (refitv2_N1_r3_mu): **FAIL: 2_floors, 4_kc**

