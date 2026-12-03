# Held-out check: v2 refit restarts (final mu of each search), seeds 2000-2011

| config | v1 | v2 | v2 Δ vs intact [CI] | noPersist | late cells food / bg | noMDN | noFalseAlarm | kcSparse | sugar | loom |
|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0.696 | 0.628 | — | 0.00 | 10056 / 9954 | 0.95 | 1.00 | 0.81 | 0.47 | 0.87 |
| refitv2_N1_mu | 0.685 | 0.701 | +0.073 [+0.040, +0.106] | 0.85 | 295 / 315 | 0.00 | 0.50 | 0.57 | 0.45 | 0.88 |
| refitv2_N1_r2_mu | 0.639 | 0.669 | +0.041 [+0.015, +0.068] | 0.95 | 97 / 89 | 0.00 | 0.04 | 0.42 | 0.50 | 0.77 |
| refitv2_N1_r3_mu | 0.685 | 0.696 | +0.068 [+0.041, +0.095] | 0.79 | 157 / 675 | 0.05 | 0.25 | 0.47 | 0.56 | 0.87 |
| refitv2_none_mu | 0.759 | 0.685 | +0.057 [+0.041, +0.073] | 0.00 | 6614 / 6588 | 0.80 | 0.96 | 0.87 | 0.53 | 0.90 |
| refitv2_none_r2_mu | 0.759 | 0.685 | +0.057 [+0.036, +0.078] | 0.00 | 6076 / 6122 | 0.95 | 1.00 | 0.91 | 0.49 | 0.86 |
| refitv2_none_r3_mu | 0.749 | 0.676 | +0.048 [+0.029, +0.068] | 0.00 | 6796 / 6668 | 0.98 | 0.92 | 0.79 | 0.55 | 0.93 |

Mean over searches, N1 (3) minus intact-gain control (3), v2: +0.007 [-0.006, +0.019]; per-search means N1 [np.float64(0.701), np.float64(0.669), np.float64(0.696)], control [np.float64(0.685), np.float64(0.685), np.float64(0.676)]

Mean over searches, N1 (3) minus intact-gain control (3), v1: -0.086 [-0.100, -0.072]; per-search means N1 [np.float64(0.685), np.float64(0.639), np.float64(0.685)], control [np.float64(0.759), np.float64(0.759), np.float64(0.749)]
