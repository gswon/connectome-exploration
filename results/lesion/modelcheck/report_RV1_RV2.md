# Refit models: RV1 stability (200 records) and RV2 battery

| model | bg | challenge | PN ignited/n | last-s PN Hz | last-s KC Hz | last-s PPL1 Hz | LN-exc persistent/n | last-s LN-exc | last-s CX | last-s DLMn | last-s FR1 | last-s SLP314 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0 | B0_blank | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| intact | 0 | B0_DM1_pulse | 10/10 | 76.9 | 5.51 | 86.4 | 10/10 | 134.5 | 20.0 | 147 | 218 | 64 |
| intact | 0 | B0_food_pulse | 10/10 | 77.1 | 5.73 | 88.4 | 10/10 | 134.6 | 19.8 | 148 | 218 | 64 |
| intact | 0 | B0_food_sustained | 10/10 | 79.4 | 8.15 | 99.8 | 10/10 | 135.9 | 20.2 | 146 | 218 | 66 |
| intact | 1 | B1_blank | 10/10 | 78.4 | 6.24 | 91.7 | 10/10 | 135.4 | 20.2 | 148 | 218 | 65 |
| intact | 1 | B1_off | 10/10 | 77.2 | 5.62 | 86.7 | 10/10 | 134.6 | 20.0 | 148 | 218 | 64 |
| intact | 1 | B1_food_sustained | 10/10 | 80.6 | 8.48 | 100.5 | 10/10 | 136.5 | 20.3 | 147 | 218 | 67 |
| intact | 6 | B6_blank | 10/10 | 83.5 | 9.14 | 102.8 | 10/10 | 138.9 | 20.0 | 149 | 217 | 66 |
| intact | 6 | B6_off | 10/10 | 77.1 | 5.85 | 89.9 | 10/10 | 134.7 | 19.3 | 147 | 216 | 64 |
| intact | 6 | B6_food_sustained | 10/10 | 85.6 | 11.36 | 108.5 | 10/10 | 140.3 | 20.6 | 147 | 218 | 68 |
| refitv2_N1_mu | 0 | B0_blank | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 0 | B0_DM1_pulse | 0/10 | 0.0 | 0.00 | 8.7 | 0/10 | 0.0 | 1.8 | 120 | 200 | 0 |
| refitv2_N1_mu | 0 | B0_food_pulse | 0/10 | 0.0 | 0.00 | 7.8 | 0/10 | 0.0 | 1.6 | 80 | 178 | 0 |
| refitv2_N1_mu | 0 | B0_food_sustained | 0/10 | 1.1 | 0.44 | 12.8 | 10/10 | 26.2 | 2.4 | 122 | 222 | 0 |
| refitv2_N1_mu | 1 | B1_blank | 0/10 | 0.1 | 0.00 | 0.0 | 0/10 | 0.8 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 1 | B1_off | 0/10 | 0.0 | 0.00 | 0.0 | 0/10 | 0.0 | 0.0 | 0 | 0 | 0 |
| refitv2_N1_mu | 1 | B1_food_sustained | 0/10 | 1.1 | 0.47 | 13.0 | 10/10 | 26.1 | 2.3 | 124 | 222 | 0 |
| refitv2_N1_mu | 6 | B6_blank | 0/10 | 2.3 | 0.11 | 10.5 | 9/10 | 21.5 | 2.2 | 127 | 222 | 20 |
| refitv2_N1_mu | 6 | B6_off | 0/10 | 0.0 | 0.01 | 9.6 | 0/10 | 0.0 | 2.0 | 133 | 222 | 10 |
| refitv2_N1_mu | 6 | B6_food_sustained | 0/10 | 2.2 | 0.62 | 12.0 | 10/10 | 25.3 | 2.4 | 125 | 222 | 40 |

## R2 battery (340 records; rises over own blank, 10 seeds)

| model | sugar→MN9 | sugar→MDN | leg sugar→MDN | bitter→MN9 | loom→GF | loom→DNp02/04/11 | DNg100→leg | MDN→T3−T1 | food: late PN / KC resp / KC eff | k16 KC resp | KC overlap k4,k16 | food MBON / PPL1 / PAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 13.0 | 9.8 | 30.9 | 0.0 | 214 | 167 | 7.3 | 6.3 | 79.5 / 19.9% / 0.154 | 18.6% | 0.89, 0.86 | 63.8 / 98.0 / 6.75 |
| refitv2_N1_mu | 24.9 | 2.4 | 25.1 | 0.0 | 247 | 182 | 4.4 | 4.5 | 1.1 / 3.6% / 0.036 | 1.8% | 0.00, 0.11 | 5.8 / 12.2 / 0.12 |
