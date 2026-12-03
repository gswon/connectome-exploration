# Model check S2 (background 0 Hz, 5 seeds; intact = calibrated model under the same protocol)

| setting | selective appetitive (doses) | selective aversive (doses) | sugar→MN9 | loom→GF | DNg100→leg | MDN T3 (T3−T1) | KC / MBON / PPL1 to DM1+15 | blank PN / MN9 | preserved | candidate |
|---|---|---|---|---|---|---|---|---|---|---|
| intact | none | GEOSMIN [8, 11, 15, 19, 25] | 21.1 | 214.7 | 7.6 | 9.0 (5.9) | 6.1 / 54.4 / 88.5 | 0.0 / 0.0 | yes | no |
| gE0.25_gO1 | none | CO2 [6]; GEOSMIN [8, 11, 15, 19, 25] | 21.1 | 219.0 | 7.6 | 9.0 (5.9) | 0.0✗ / 3.8✗ / 7.4 | 0.0 / 0.0 | no | no |
| gE0.25_gO1.5 | none | CO2 [3]; GEOSMIN [6, 8, 11, 15, 19, 25] | 21.1 | 219.0 | 7.6 | 9.0 (5.9) | 0.1✗ / 3.3✗ / 5.7 | 0.0 / 0.0 | no | no |
| gE0.25_gO2 | none | CO2 [2]; GEOSMIN [4, 6, 8, 11, 15, 19] | 21.1 | 219.0 | 7.6 | 9.0 (5.9) | 0.2✗ / 4.5✗ / 7.3 | 0.0 / 0.0 | no | no |
| gE0.1_gO1 | DM1 [11, 15, 19, 25]; VA2 [6, 11, 15, 19, 25]; DM1VA2 [15, 19] | CO2 [6, 8, 11, 25]; GEOSMIN [8, 11, 15, 19, 25] | 21.1 | 219.1 | 7.6 | 9.0 (5.9) | 0.0✗ / 0.0✗ / 0.0 | 0.0 / 0.0 | no | no |
| gE0.25_gO3 | none | GEOSMIN [3, 4, 6, 8, 11, 15] | 21.1 | 219.0 | 7.6 | 9.0 (5.9) | 0.3✗ / 5.8✗ / 11.2 | 0.0 / 0.0 | no | no |
| gE0.1_gO1.5 | DM1 [8, 11, 15, 19, 25]; VA2 [4, 6, 8, 11, 15, 19, 25]; DM1VA2 [8, 11, 15] | CO2 [3, 4, 6, 15]; GEOSMIN [6, 8, 11, 15, 19, 25] | 21.1 | 219.1 | 7.6 | 9.0 (5.9) | 0.0✗ / 0.0✗ / 0.0 | 0.0 / 0.0 | no | no |
| gE0.1_gO2 | DM1 [6, 8, 11, 15]; VA2 [3, 4, 6, 8, 11, 15, 19, 25]; DM1VA2 [6, 8] | CO2 [2, 6, 11]; GEOSMIN [4, 6, 8, 11, 15, 19, 25] | 21.1 | 219.1 | 7.6 | 9.0 (5.9) | 0.1✗ / 0.1✗ / 0.0 | 0.0 / 0.0 | no | no |
| gE0_gO1 | DM1 [19, 25]; VA2 [6, 15, 19, 25]; DM1VA2 [19, 25] | CO2 [6, 8]; GEOSMIN [8, 11, 15, 19, 25] | 21.1 | 219.2 | 7.6 | 9.0 (5.9) | 0.0✗ / 0.0✗ / 0.0 | 0.0 / 0.0 | no | no |

## Why cues fail the gate (best dose per cue: own rise, largest other PN type and its rise)

| setting | cue | dose | own rise | largest other PN (rise) | share of others > 5 Hz | brain-wide extra |
|---|---|---|---|---|---|---|
| intact | DM1 | +1 | DM1_lPN 111 | VP2_adPN (143) | 80% | 378934 |
| intact | VA2 | +1 | VA2_adPN 12 | VP2_adPN (36) | 74% | 95597 |
| intact | CO2 | +3 | V_ilPN 5, V_l2PN 4 | DA1_lPN (0) | 0% | 135 |
| intact | GEOSMIN | +25 | DA2_lPN 66 | DA1_lPN (0) | 0% | 1738 |
| gE0.25_gO1 | DM1 | +25 | DM1_lPN 118 | V_ilPN (12) | 4% | 139587 |
| gE0.25_gO1 | VA2 | +4 | VA2_adPN 8 | VC5_lvPN (4) | 0% | 133752 |
| gE0.25_gO1 | CO2 | +6 | V_ilPN 25, V_l2PN 17 | VC5_lvPN (0) | 0% | 28914 |
| gE0.25_gO1 | GEOSMIN | +25 | DA2_lPN 66 | DA1_lPN (0) | 0% | 1739 |
| gE0.25_gO1.5 | DM1 | +25 | DM1_lPN 153 | V_ilPN (11) | 4% | 118428 |
| gE0.25_gO1.5 | VA2 | +25 | VA2_adPN 150 | V_ilPN (30) | 2% | 181433 |
| gE0.25_gO1.5 | CO2 | +3 | V_ilPN 13, V_l2PN 12 | DA1_lPN (0) | 0% | 424 |
| gE0.25_gO1.5 | GEOSMIN | +25 | DA2_lPN 89 | DC1_adPN (0) | 0% | 2856 |
| gE0.25_gO2 | DM1 | +25 | DM1_lPN 174 | VL1_vPN (11) | 4% | 121381 |
| gE0.25_gO2 | VA2 | +25 | VA2_adPN 171 | V_ilPN (29) | 4% | 157103 |
| gE0.25_gO2 | CO2 | +2 | V_ilPN 12, V_l2PN 11 | DA1_lPN (0) | 0% | 370 |
| gE0.25_gO2 | GEOSMIN | +19 | DA2_lPN 90 | DC1_adPN (1) | 0% | 2896 |
| gE0.1_gO1 | DM1 | +25 | DM1_lPN 79 | DA1_lPN (0) | 0% | 38156 |
| gE0.1_gO1 | VA2 | +25 | VA2_adPN 84 | DA1_lPN (0) | 0% | 37325 |
| gE0.1_gO1 | CO2 | +25 | V_ilPN 30, V_l2PN 20 | DA1_lPN (0) | 0% | 46792 |
| gE0.1_gO1 | GEOSMIN | +25 | DA2_lPN 66 | DA1_lPN (0) | 0% | 1740 |
| gE0.25_gO3 | DM1 | +25 | DM1_lPN 195 | VL1_vPN (11) | 2% | 141454 |
| gE0.25_gO3 | VA2 | +25 | VA2_adPN 193 | V_ilPN (27) | 4% | 146161 |
| gE0.25_gO3 | CO2 | +25 | V_ilPN 173, V_l2PN 100 | VP2_adPN (0) | 0% | 197731 |
| gE0.25_gO3 | GEOSMIN | +11 | DA2_lPN 81 | DC1_adPN (1) | 0% | 2422 |
| gE0.1_gO1.5 | DM1 | +25 | DM1_lPN 126 | DA1_lPN (0) | 0% | 47357 |
| gE0.1_gO1.5 | VA2 | +25 | VA2_adPN 131 | DA1_lPN (0) | 0% | 41283 |
| gE0.1_gO1.5 | CO2 | +15 | V_ilPN 27, V_l2PN 19 | DA1_lPN (0) | 0% | 34768 |
| gE0.1_gO1.5 | GEOSMIN | +25 | DA2_lPN 89 | DC1_adPN (0) | 0% | 2855 |
| gE0.1_gO2 | DM1 | +15 | DM1_lPN 102 | DA1_lPN (0) | 0% | 39854 |
| gE0.1_gO2 | VA2 | +25 | VA2_adPN 160 | DA1_lPN (0) | 0% | 43585 |
| gE0.1_gO2 | CO2 | +11 | V_ilPN 29, V_l2PN 18 | DA1_lPN (0) | 0% | 45091 |
| gE0.1_gO2 | GEOSMIN | +25 | DA2_lPN 101 | DC1_adPN (1) | 0% | 47289 |
| gE0_gO1 | DM1 | +25 | DM1_lPN 46 | DA1_lPN (0) | 0% | 36251 |
| gE0_gO1 | VA2 | +25 | VA2_adPN 62 | DA1_lPN (0) | 0% | 36045 |
| gE0_gO1 | CO2 | +6 | V_ilPN 14, V_l2PN 13 | DA1_lPN (0) | 0% | 4042 |
| gE0_gO1 | GEOSMIN | +25 | DA2_lPN 66 | DA1_lPN (0) | 0% | 1741 |
