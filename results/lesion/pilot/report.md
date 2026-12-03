# Lesion pilot: statistics

Source: `results/lesion/pilot/pilot.ndjson`, 200 records.

## Lesions

| id | what | edges | synapses |
|---|---|---|---|
| L0 | none (native) | 0 | 0 |
| L1 | LPLC2 -> GF | 172 | 4816 |
| L2 | LC4 -> GF | 126 | 6362 |
| L3 | LPLC2 + LC4 -> GF | 298 | 11178 |
| L4 | LPLC2 + LC4 -> DNp02/DNp04/DNp11 | 528 | 22781 |
| L5 | all GF output edges (GF silenced as a source) | 118 | 1516 |

## loom_both (10 seeds, mean ± SD; % change paired by seed)

| lesion | GF Hz/cell | GF % | GF d | GF latency ms (shift) | DNp02/04/11 Hz/cell | DN % | DN latency ms (shift) | TTM/DLM evoked Hz/cell | neurons moved >5 Hz |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 209.0 ± 0.7 | 0.0 | 0.0 | 6.0 (0.0) | 156.7 ± 0.4 | 0.0 | 6.1 (0.0) | -1.0 | 0 |
| L1 | 196.9 ± 0.7 | -5.8 | -17.2 | 8.4 (2.4) | 156.4 ± 0.9 | -0.2 | 6.2 (0.1) | -1.9 | 770 |
| L2 | 191.8 ± 0.7 | -8.2 | -23.6 | 9.6 (3.6) | 156.2 ± 0.6 | -0.3 | 6.2 (0.1) | -2.2 | 707 |
| L3 | 148.1 ± 3.2 | -29.2 | -26.6 | 20.9 (14.9) | 155.5 ± 0.6 | -0.8 | 6.2 (0.1) | -4.2 | 849 |
| L4 | 207.8 ± 0.7 | -0.5 | -1.5 | 6.0 (0.0) | 5.0 ± 0.3 | -96.8 | 9.2 (3.1) | 9.3 | 3193 |
| L5 | 208.8 ± 0.6 | -0.1 | -0.4 | 6.0 (0.0) | 153.6 ± 0.6 | -2.0 | 6.2 (0.1) | -10.0 | 955 |

## loom_lc4 (10 seeds, mean ± SD; % change paired by seed)

| lesion | GF Hz/cell | GF % | GF d | GF latency ms (shift) | DNp02/04/11 Hz/cell | DN % | DN latency ms (shift) | TTM/DLM evoked Hz/cell | neurons moved >5 Hz |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 180.6 ± 0.8 | 0.0 | 0.0 | 9.8 (0.0) | 154.9 ± 0.7 | 0.0 | 6.6 (0.0) | 15.4 | 0 |
| L1 | 180.6 ± 0.8 | 0.0 | 0.0 | 9.8 (0.0) | 154.9 ± 0.7 | 0.0 | 6.6 (0.0) | 15.4 | 0 |
| L2 | 55.3 ± 2.4 | -69.4 | -69.9 | 39.0 (29.1) | 153.2 ± 0.8 | -1.1 | 6.6 (0.1) | 11.9 | 1227 |
| L3 | 55.3 ± 2.4 | -69.4 | -69.9 | 39.0 (29.1) | 153.2 ± 0.8 | -1.1 | 6.6 (0.1) | 11.9 | 1227 |
| L4 | 177.9 ± 0.8 | -1.4 | -3.3 | 9.5 (-0.3) | 5.4 ± 0.4 | -96.5 | 184.8 (178.2) | 9.3 | 4255 |
| L5 | 179.7 ± 0.8 | -0.5 | -1.1 | 9.8 (0.0) | 152.5 ± 0.5 | -1.5 | 6.6 (0.1) | 10.8 | 1299 |

## loom_lplc2 (10 seeds, mean ± SD; % change paired by seed)

| lesion | GF Hz/cell | GF % | GF d | GF latency ms (shift) | DNp02/04/11 Hz/cell | DN % | DN latency ms (shift) | TTM/DLM evoked Hz/cell | neurons moved >5 Hz |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 180.6 ± 0.9 | 0.0 | 0.0 | 9.8 (0.0) | 46.5 ± 0.5 | 0.0 | 10.1 (0.0) | 4.7 | 0 |
| L1 | 110.0 ± 3.4 | -39.1 | -28.3 | 33.7 (23.9) | 46.0 ± 0.4 | -1.0 | 10.3 (0.2) | 2.4 | 1016 |
| L2 | 180.6 ± 0.9 | 0.0 | 0.0 | 9.8 (0.0) | 46.5 ± 0.5 | 0.0 | 10.1 (0.0) | 4.7 | 0 |
| L3 | 110.0 ± 3.4 | -39.1 | -28.3 | 33.7 (23.9) | 46.0 ± 0.4 | -1.0 | 10.3 (0.2) | 2.4 | 1016 |
| L4 | 178.7 ± 1.0 | -1.1 | -2.0 | 9.8 (0.0) | 0.2 ± 0.4 | -99.5 | 12.8 (2.6) | 5.2 | 1721 |
| L5 | 179.8 ± 0.9 | -0.4 | -0.9 | 9.8 (0.0) | 45.9 ± 0.4 | -1.4 | 10.3 (0.2) | -1.8 | 968 |

## Double dissociation (L3 = loom → GF cut, L4 = loom → DNp02/04/11 cut)

| stimulus | L3: GF % | L3: DN % | L4: GF % | L4: DN % | interaction (pts) | crossover |
|---|---|---|---|---|---|---|
| loom_both | -29.2 | -0.8 | -0.5 | -96.8 | -124.7 | yes |
| loom_lc4 | -69.4 | -1.1 | -1.4 | -96.5 | -163.3 | yes |
| loom_lplc2 | -39.1 | -1.0 | -1.1 | -99.5 | -136.5 | yes |

## Targeted vs random matched lesions (seed 1101, loom_both)

| family | readout | targeted % | random mean % (min…max) | random as deep or deeper | p (descriptive) |
|---|---|---|---|---|---|
| R3 (matched to L3) | gf | -27.4 | -4.2 (-7.2…-1.9) | 0 of 10 | 0.09 |
| R4 (matched to L4) | dnx | -96.9 | -0.1 (-0.7…0.3) | 0 of 10 | 0.09 |
