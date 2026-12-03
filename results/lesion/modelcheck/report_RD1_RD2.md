# Refit models: RD1 stability (200 records) and RD2 battery

| model | bg | challenge | PN ignited/n | last-s PN Hz | last-s KC Hz | last-s PPL1 Hz | LN-exc persistent/n | last-s LN-exc | last-s CX | last-s DLMn | last-s FR1 | last-s SLP314 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0 | B0_blank | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| intact | 0 | B0_DM1_pulse | 10/10 | 83.3 | 5.69 | 87.2 | 10/10 | 147.5 | 19.5 | 155 | 230 | 65 |
| intact | 0 | B0_food_pulse | 10/10 | 83.3 | 5.69 | 87.3 | 10/10 | 147.7 | 20.0 | 155 | 231 | 66 |
| intact | 0 | B0_food_sustained | 10/10 | 85.5 | 7.13 | 96.1 | 10/10 | 149.2 | 20.2 | 155 | 231 | 67 |
| intact | 1 | B1_blank | 10/10 | 84.2 | 5.92 | 89.1 | 10/10 | 148.3 | 19.6 | 156 | 230 | 66 |
| intact | 1 | B1_off | 9/10 | 74.9 | 5.11 | 78.2 | 9/10 | 132.9 | 18.2 | 139 | 208 | 59 |
| intact | 1 | B1_food_sustained | 10/10 | 86.4 | 7.52 | 98.8 | 10/10 | 149.8 | 19.8 | 156 | 231 | 67 |
| intact | 6 | B6_blank | 10/10 | 88.9 | 7.72 | 100.1 | 10/10 | 152.0 | 19.9 | 156 | 231 | 66 |
| intact | 6 | B6_off | 10/10 | 83.1 | 5.63 | 87.1 | 10/10 | 147.5 | 20.3 | 156 | 231 | 66 |
| intact | 6 | B6_food_sustained | 10/10 | 90.8 | 9.69 | 107.6 | 10/10 | 153.3 | 20.4 | 156 | 231 | 69 |
| refitv2_N1_mu | 0 | B0_blank | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 0 | B0_DM1_pulse | 0/10 | 0.0 | 0.00 | 1.9 | 0/10 | 0.0 | 0.4 | 40 | 46 | 0 |
| refitv2_N1_mu | 0 | B0_food_pulse | 0/10 | 0.0 | 0.00 | 8.7 | 0/10 | 0.0 | 1.8 | 66 | 206 | 0 |
| refitv2_N1_mu | 0 | B0_food_sustained | 0/10 | 1.0 | 0.42 | 11.9 | 10/10 | 25.8 | 2.3 | 125 | 228 | 0 |
| refitv2_N1_mu | 1 | B1_blank | 0/10 | 0.1 | 0.00 | 0.0 | 0/10 | 0.2 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 1 | B1_off | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 1 | B1_food_sustained | 0/10 | 1.1 | 0.44 | 12.7 | 10/10 | 25.7 | 2.3 | 124 | 228 | 0 |
| refitv2_N1_mu | 6 | B6_blank | 0/10 | 2.2 | 0.08 | 10.0 | 5/10 | 20.1 | 2.1 | 128 | 228 | 0 |
| refitv2_N1_mu | 6 | B6_off | 0/10 | 0.0 | 0.00 | 7.8 | 0/10 | 0.0 | 1.6 | 92 | 183 | 0 |
| refitv2_N1_mu | 6 | B6_food_sustained | 0/10 | 2.2 | 0.55 | 11.8 | 10/10 | 25.0 | 2.2 | 124 | 228 | 9 |

## R2 battery (340 records; rises over own blank, 10 seeds)

| model | sugar→MN9 | sugar→MDN | leg sugar→MDN | bitter→MN9 | loom→GF | loom→DNp02/04/11 | DNg100→leg | MDN→T3−T1 | food: late PN / KC resp / KC eff | k16 KC resp | KC overlap k4,k16 | food MBON / PPL1 / PAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 29.4 | 3.8 | 30.9 | 0.0 | 227 | 176 | 7.6 | 6.4 | 85.4 / 16.8% / 0.130 | 16.0% | 0.90, 0.86 | 59.3 / 95.3 / 6.28 |
| refitv2_N1_mu | 21.9 | 1.4 | 34.9 | 0.0 | 245 | 182 | 4.3 | 4.3 | 1.1 / 3.5% / 0.035 | 1.5% | 0.00, 0.10 | 5.4 / 11.7 / 0.10 |
