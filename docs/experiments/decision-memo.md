# Decision memo: adopting the N1 change and objective v2 (adoption review, stage R3)

Date: 2026-11-22. English translation of the original memo. The pass/fail contract (R0a) was frozen before any run.
Reports: `results/lesion/modelcheck/report_adopt_E3.md`, `report_adopt_E12.md`, `report_adopt_E4.md`.
The gate verdicts were independently recomputed from the raw records (stage R2) and matched exactly.

## Summary

| Decision | Verdict | Recommendation |
|---|---|---|
| 1. Keep N1 (`refitv2_N1_r3_mu`) as a named experimental variant | **Fail** on gates 2 and 4, confirmed by independent recomputation. | End the r3 variant claim under the pre-set stop rule. Keep the N1 results as diagnostic evidence; do not swap in another restart or relax a criterion. |
| 2. Use objective v2 for future searches | Not validated. | Do not adopt. Design a constraint-based objective v3 instead (below). |
| 3. Replace the site's default model | Out of scope for this review; its prerequisites are not met. | Keep the current default, and document that it depends on the ignited AL state. |

## Decision 1: gate results (three models, fresh seeds)

Only N1 is judged. The current default (intact) and the control are shown for comparison.

| Gate | N1 (r3) | Intact (current default) | Control (original wiring, same search) |
|---|---|---|---|
| 1 Stability (60 seeds, dt 0.5 and 0.25 ms) | **Pass**: 0/60 in every protocol | Fail: ignites 60/60 in every protocol except the blank | Fail: 59-60/60 |
| 2 Response floors | **Fail**: DNg100 → leg 4.6 [4.4, 4.9] Hz (floor 5); all others pass | Fail: sugar → MN9 below the floor [7.2, 25.0] | Fail: DNg100 → leg 3.5 Hz |
| 3 Odour selectivity | **Pass**: VA2 +11, geosmin +15 | Fail: VA2 recruits 80% of other PN types | Fail: 78% |
| 4 Kenyon-cell (KC) code | **Fail**: food-like odour 2.4% (in band), odour B 0.57%, odour C 0.25% (below 1%) | Fail: 15-19%, Jaccard 0.76-0.88 (non-specific) | Fail: 11-14%, Jaccard 0.67-0.81 |
| 5 Lesion double dissociation | **Pass**: L4 DNX −98.8%, L3 GF −35.4% | Pass | Pass |

No model passed all five gates. N1 gained stability and selectivity but lost walking drive and KC recruitment; the current
model is the reverse, with no selectivity or stability.

## Decision 2: what objectives v1 and v2 measure

- **The v1 ranking (current calibration score) flips with the background.**
  - Under the calibration condition (ORN background 6 Hz), the current model runs every benchmark with the AL ignited
    (PNs about 83 Hz). There N1 scores 0.034 lower.
  - At a 0 Hz background, the current model also shows sugar → MDN at 37 Hz and optic-flow false alarms (about 5.9 Hz),
    and N1 scores 0.069 higher. The interaction is −0.103 [−0.136, −0.071].
  - This is "background dependence", not a causal claim that ignition masks defects. Bitter also ignites the current
    model's AL in 5 of 12 seeds at 0 Hz, so 0 Hz is not a fully quiet condition.
- **v2 rises from the N1 edge change alone.**
  - With the same parameters, switching the N1 gain on raises v2 by 0.08-0.11, mostly through the noPersist reward.
  - The same change sharply lowers noMDN, noFalseAlarm and kcSparse at the 6 Hz background.
  - A completely silent brain also gets the maximum noPersist, so v2 is not validated as a way to pick good models.
- **v3 design principles (proposed, not run).** Constraints and floors instead of a weighted sum:
  - AL stability constraint (no persistent PN or excitatory-LN activity);
  - every behavioural test at both 0 and 6 Hz background;
  - a multi-odour KC response band (about 2-20% per odour, overlap < 0.3);
  - response floors: DNg100 → leg, sugar → MN9 and others;
  - a ceiling on wing-motor and central-complex rates (literature: DLMn about 3-12 Hz in flight);
  - results reported as a Pareto front.

## Observations not judged

- **Defects shared by all three models:**
  - leg sugar → MDN at 29-36 Hz (main path DNpe023 → MDN);
  - PAM almost unresponsive;
  - persistent firing of wing motor neurons and FR1 (about 10× the literature rates): in some N1 trials, and in every
    protocol except the blank for the current model;
  - sugar → PPL1: 35 Hz in the current model, 3.8 Hz in N1, 0 Hz in the control.
- **Behaviour pilot (10 seeds, no gate):**
  - N1 avoided heat worse: median 750 ms on the hot zone (current model 160 ms), worse in 9 of 10 paired seeds, final
    health 0.49 (current 0.89).
  - Backward walking took 16% of N1's time (current 7%).
  - Threat vs sham escape: 4 vs 1 seeds, exact McNemar p 0.38, so no evidence of a difference.
- **The lesion results reproduced in all three models.** This is the most robust result so far.

## Limits (from the independent review and our own disclosures)

- **Stability rule (c).** The contract asked for per-cell AL records; the implementation pooled counts by cell type. The
  25 AL cells without a type name were pooled with other unnamed cells, which can dilute their activity. A conservative
  upper bound (at most 29.2 Hz, below the 40 Hz limit) shows N1's pass holds.
- **Model-file hash scope.** The hash fingerprints the N1 edges only, not the whole graph or its signs. Graph identity in
  this run was confirmed by the contract test (Mac and cluster, 4,208,472 weights identical), but a full-graph
  fingerprint is needed before any change of the default model (decision 3).
- **Report fixes.** The reporting issues found by the review were fixed: the E2 dm1PN column, flowGF units, the threat vs
  sham McNemar test, the stability upper bound and the behaviour-share labels. No verdict changed.
- **Escape scoring.** Flight or a jump already under way at threat onset counted as an escape (control seed 6). This
  cancels in the threat vs sham comparison.
- **Confirmation-seed exposure.** Smoke tests used a few confirmation seeds (3000, 3100, 3200-3201, 3300-3301). The
  criteria were not changed afterwards.
- **Compute.** The review used 28.6 CPU-hours (about 10 were estimated).

## Next-step options

1. **Commit the infrastructure** (first recommendation): the edge-gain resolver, frozen model files, the evaluator's
   `bgOrn` / `alState` options, the reproducible behaviour harness, the review's builders, job scripts and statistics, and
   the runner options from the exploration. Every next step depends on this code.
2. **Plan objective v3** (second recommendation): write the plan from the principles above, get an independent critique,
   then refit N1 and the original wiring with 3 restarts each (about 30-40 CPU-hours).
3. **Probe the shared defects** one at a time: why refits weaken DNg100 → leg walking drive; the DNpe023 → MDN path; why
   KCs barely respond to odours B and C (PN → KC convergence).
4. **Document the current default model:** add a note on the site that the calibrated model passes its behavioural
   benchmarks in the ignited AL state.
