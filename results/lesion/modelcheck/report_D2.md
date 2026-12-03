# D2: persistent PPL1 activity in refit models (3 s windows; last second = 2-3 s)

| model | cut | protocol | last-s PPL1 Hz | last-s MBON Hz | last-s KC Hz | last-s PN Hz | top PPL1 types | top MBON types |
|---|---|---|---|---|---|---|---|---|
| refitC_mu | none | bg1_blank | 25.4 | 7.3 | 0.06 | 0.1 | PPL102 95, PPL101 42, PPL108 29 | MBON30 151, MBON11 64, MBON33 19 |
| refitC_mu | none | bg0_DM1_pulse | 30.6 | 8.6 | 0.09 | 0.1 | PPL102 105, PPL101 55, PPL108 35 | MBON30 150, MBON11 83, MBON33 24 |
| refitC_mu | in_from_MBON | bg1_blank | 37.9 | 9.7 | 0.01 | 0.1 | PPL102 115, PPL101 89, PPL108 41 | MBON30 149, MBON11 120, MBON33 26 |
| refitC_mu | in_from_MBON | bg0_DM1_pulse | 41.3 | 11.8 | 0.10 | 0.1 | PPL102 116, PPL101 102, PPL106 38 | MBON30 142, MBON11 133, MBON33 37 |
| refitC_mu | in_from_DAN | bg1_blank | 18.3 | 5.5 | 0.01 | 0.1 | PPL102 78, PPL108 23, PPL101 22 | MBON30 157, MBON11 35, MBON14 14 |
| refitC_mu | in_from_DAN | bg0_DM1_pulse | 25.7 | 7.4 | 0.05 | 0.1 | PPL102 95, PPL101 38, PPL108 32 | MBON30 154, MBON11 63, MBON14 23 |
| refitC_mu | in_from_KC | bg1_blank | 22.5 | 6.4 | 0.01 | 0.1 | PPL102 88, PPL101 36, PPL108 25 | MBON30 155, MBON11 54, MBON14 16 |
| refitC_mu | in_from_KC | bg0_DM1_pulse | 25.8 | 7.7 | 0.12 | 0.0 | PPL102 94, PPL101 42, PPL108 33 | MBON30 148, MBON11 68, MBON14 21 |
| refitC_mu | in_from_other | bg1_blank | 0.0 | 4.0 | 0.01 | 0.1 | PPL101 0, PPL102 0, PPL103 0 | MBON30 159, MBON34 7, MBON32 6 |
| refitC_mu | in_from_other | bg0_DM1_pulse | 0.0 | 4.3 | 0.00 | 0.1 | PPL101 0, PPL102 0, PPL103 0 | MBON30 160, MBON34 9, MBON32 9 |
| refitC_mu | out_to_MBON | bg1_blank | 28.1 | 4.2 | 0.00 | 0.1 | PPL102 95, PPL101 51, PPL106 39 | MBON30 155, MBON33 8, MBON34 7 |
| refitC_mu | out_to_MBON | bg0_DM1_pulse | 29.6 | 4.3 | 0.01 | 0.1 | PPL102 97, PPL101 56, PPL106 41 | MBON30 155, MBON33 9, MBON34 7 |
| refitC_mu | out_all | bg1_blank | 26.6 | 4.1 | 0.01 | 0.1 | PPL102 89, PPL101 45, PPL106 42 | MBON30 160, MBON32 8, MBON34 8 |
| refitC_mu | out_all | bg0_DM1_pulse | 24.9 | 4.2 | 0.00 | 0.1 | PPL102 88, PPL101 39, PPL106 38 | MBON30 160, MBON32 8, MBON34 7 |
| refitM_mu | none | bg1_blank | 30.5 | 9.3 | 0.05 | 0.1 | PPL102 101, PPL101 63, PPL106 27 | MBON30 126, MBON11 87, MBON33 33 |
| refitM_mu | none | bg0_DM1_pulse | 27.4 | 8.0 | 0.05 | 0.0 | PPL102 98, PPL101 50, PPL106 23 | MBON30 128, MBON11 75, MBON33 20 |
| refitM_mu | in_from_MBON | bg1_blank | 35.3 | 9.9 | 0.00 | 0.1 | PPL102 105, PPL101 83, PPL108 29 | MBON30 126, MBON11 110, MBON33 25 |
| refitM_mu | in_from_MBON | bg0_DM1_pulse | 45.0 | 14.0 | 0.14 | 0.0 | PPL102 115, PPL101 111, PPL107 45 | MBON11 132, MBON30 116, MBON33 48 |
| refitM_mu | in_from_DAN | bg1_blank | 29.2 | 9.3 | 0.04 | 0.1 | PPL102 96, PPL101 60, PPL107 29 | MBON30 127, MBON11 86, MBON33 30 |
| refitM_mu | in_from_DAN | bg0_DM1_pulse | 24.7 | 7.2 | 0.00 | 0.1 | PPL102 89, PPL101 38, PPL108 26 | MBON30 133, MBON11 58, MBON33 22 |
| refitM_mu | in_from_KC | bg1_blank | 27.2 | 7.8 | 0.05 | 0.1 | PPL102 95, PPL101 50, PPL107 23 | MBON30 128, MBON11 70, MBON33 22 |
| refitM_mu | in_from_KC | bg0_DM1_pulse | 31.7 | 9.4 | 0.09 | 0.0 | PPL102 102, PPL101 66, PPL107 28 | MBON30 125, MBON11 94, MBON33 29 |
| refitM_mu | in_from_other | bg1_blank | 0.0 | 3.7 | 0.00 | 0.1 | PPL102 0, PPL101 0, PPL103 0 | MBON30 139, MBON32 7, MBON34 7 |
| refitM_mu | in_from_other | bg0_DM1_pulse | 0.0 | 3.7 | 0.00 | 0.1 | PPL101 0, PPL102 0, PPL103 0 | MBON30 138, MBON34 7, MBON32 7 |
| refitM_mu | out_to_MBON | bg1_blank | 30.2 | 4.2 | 0.00 | 0.1 | PPL102 100, PPL101 60, PPL106 40 | MBON30 132, MBON34 9, MBON09 8 |
| refitM_mu | out_to_MBON | bg0_DM1_pulse | 33.1 | 4.6 | 0.02 | 0.0 | PPL102 104, PPL101 67, PPL106 44 | MBON30 130, MBON09 11, MBON34 11 |
| refitM_mu | out_all | bg1_blank | 23.1 | 3.5 | 0.00 | 0.1 | PPL102 79, PPL106 37, PPL101 35 | MBON30 138, MBON32 6, MBON34 6 |
| refitM_mu | out_all | bg0_DM1_pulse | 23.1 | 3.7 | 0.00 | 0.1 | PPL102 78, PPL106 34, PPL101 34 | MBON30 138, MBON34 7, MBON32 7 |
