# E13 pre-registration: shuffled vs native equivalence test

Written 2026-11-10, before any E13 data were collected. Code: `scripts/autoresearch/equiv.py`; configs:
`configs/E13_equiv/`. Context: RESEARCH_LOG.md E01–E11.

## Question

Is a subcircuit whose internal wiring is replaced by a null graph **functionally equivalent** to the native
subcircuit, within a margin δ, in the closed-loop LIF + MuJoCo fly model? It is equivalent only if the
null-minus-native difference is shown to lie inside ±δ; failing to find a difference does not count.

## Conditions (one config each in `configs/E13_equiv/`)

| null_type | config | generator | constraints kept (inside the subcircuit) | sampler / mixing |
|---|---|---|---|---|
| native | `native.json` | real wiring | everything | — |
| c | `c_typeblock.json` | ladder (c) target swaps | in/out degree, in/out strength by sign, every (sign, pre type, post type) edge count and weight multiset | MCMC, 16 sweeps (to the E09 Jaccard plateau); plateau_flag = \|J(16) − J(8)\| < 0.005 |
| bdcm | `bdcm.json` | block-degree-corrected max-entropy model (cell-type blocks), fitted once per circuit | expected degrees and expected block-pair edge counts; native weights re-assigned within source sign | independent exact draws (no chain) |
| b | `b_strength.json` | ladder (b) target swaps | in/out degree, in/out strength by sign | MCMC, 8 sweeps (≥ 4; E09 plateau by ~3) |
| a | `a_degree.json` | ladder (a) swaps + one weight permutation | in/out degree only | MCMC, 8 sweeps. **Positive control**: expected to fail equivalence |

Excluded: (d) + space (MCMC does not mix, E09); N7 spectrum-matched (not yet validated: the E12 spectral
fingerprint has not been run).

Common to all nulls:
- Only the subcircuit's internal effective edges (both ends inside, w ≥ 6, target not externally driven) are
  replaced. All edges to and from the rest of the brain are untouched.
- The null is embedded in the full brain with each subcircuit neuron's effective E and I in-strength
  re-matched to native by per-edge gain (`subcircuit.embed`, the repo convention). Targets that lose every
  input of a sign cannot be re-matched; their fraction is logged (`sin_unmatched_frac`).
- Sweep = one swap proposal per internal edge, so the count includes rejected proposals.
- **Each graph gets a fresh RNG stream**, `SeedSequence(20261110_13, spawn_key=(phase, circuit, null, graph
  index))`, and its own `graph_id` (`E13P-…` in the pilot, `E13M-…` in the main run). Graph streams are
  independent of sim-noise seeds.

## Circuits and scenes

- **Circuits** (the null replaces one at a time):
  - walk_T1R: VNC intrinsic + motor neurons, T1, right side; 1,728 neurons, 17,558 internal effective edges.
  - MB_R: KC, MBON, DAN, ALPN + APL/DPM, right side; 2,609 neurons, 44,829 edges.
- **Left mirrors** walk_T1L (1,739 / 22,852) and MB_L (2,582 / 43,874) are built and scored on native runs.
  Native wiring is one brain for every circuit, so these cost no extra simulations. They are descriptive
  only and give a within-animal left/right benchmark for choosing δ.
- **Scenes**: `nearodor` (odour) and `threat` (looming disc, 0.5–1.2 s, held to 1.8 s). Both are 2 s
  closed loop with vision on. Every (graph, seed) is run in both scenes.

## Seeds and n

| | reference panel | pilot | main (only after the user's OK) |
|---|---|---|---|
| native | seeds 101–105 per scene. **Never used as test seeds.** | 10 seeds: 201–210 | 30 seeds: 301–330 |
| each null × circuit | — | 10 graphs × 2 seeds | 30 new graphs × 2 seeds |

Graph *i* runs seeds s_i and s_(i mod N)+1 of its phase's native list. Every null condition therefore uses
exactly the native seed multiset (each seed twice), so the seed list is the same across conditions. The
main run uses new graph ids, new graph streams (phase index 1) and new seeds.

## Metrics (per run; `results/E13_equiv/runs.csv`)

Reference = the native panel (seeds 101–105) for the same scene.
- `acc` (neuron level) per region: the fraction of the region's neurons whose active/silent state (≥ 1
  spike in 2 s) matches the panel. Panel-active means active in ≥ 3 of the 5 panel runs.
- `type_acc` (type level) per region: 1 − Σₜ nₜ\|fₜ − fₜʳᵉᶠ\| / Σ nₜ (E03).
- Regions: motor, MB, KC, MBON, DAN, ALPN, DN, CX, VPN, ol/cb/vnc intrinsic, all_internal, MB_R, walk_T1R,
  KC_R, MBON_R, MB_L, walk_T1L.
- **Task-sensitive readout** (E11 profile readout, paired per (graph, seed); scenario `nearodor-threat`):
  - Δ = mean rate per cell type (odour) − (threat), computed for the same graph and seed.
  - `readout_profile_r`: Pearson r of Δ vs the panel's mean Δ over the group's types.
  - `readout_top_r`: the same r over the panel's top 2% \|Δ\| types.
  - `readout_gain`: regression slope over those same top types.
  - Groups: all, motor+DN, MB, CX, walk_T1R, MB_R.
- **Stimulus decoding**: a nearest-centroid classifier is trained on the panel (10 runs, 200 most
  scene-discriminative types by F statistic, log(1+rate)) and applied to each run.
  - `decode_correct` (0/1).
  - `decode_margin` = (d_wrong − d_right)/(d_wrong + d_right).
- **Behaviour** (region `body`, from the 50 ms timeline):
  - `forward_speed`: displacement along the heading per s.
  - `turning_bias`: mean yaw rate in rad/s, + = left.
  - `PER_prob`: fraction of windows with the proboscis out or feeding.
  - `escape_latency` (threat only): s from loom onset to the first `escape jump` / `taking off` / `flying`
    window; nan = censored at 2 s. Also `escape_flag`.
- Per-type mean rates are saved per run as `rates/<run_id>.npy` (type order in `rates/types.json`).

Per graph (`graphs.csv`), computed over the circuit's internal effective edges:
- `jaccard_to_native`, `eff_edges`.
- `E_mass` / `I_mass`: raw synapse counts from E / I sources, before the S_in gain. Delivered (post-gain)
  masses are in `runs.jsonl`.
- `spectral_radius` of the signed internal matrix with gains (ARPACK).
- `sweeps`, `plateau_flag`.

## Analysis plan (main run only; the pilot is for variance and feasibility)

- **Unit.** One value per graph: the mean of its 2 seeds. Native: one value per seed.
- **Test.** For every null × circuit × scene × metric × region, the two one-sided tests (TOST) on
  μ_null − μ_native, α = 0.05 each side, with Welch SEs. Equivalent ⇔ the 90% CI ⊂ (−δ, +δ).
- **Margin δ: TBD (set by the user before the main run, per metric).** Inputs to that choice, all from the
  pilot: the native seed SD, the between-graph SD, and the native left–right mirror difference.
- **Positive-control gate.** If null (a) passes equivalence on its own circuit's `type_acc` in either scene,
  the test is declared insensitive for that circuit and scene, and no equivalence claim is made there.
- **Reporting.** Every result is reported, not only the passing ones. The primary family and multiplicity
  correction are to be fixed together with δ (TBD).
- **Exclusions.** Failed runs are excluded and listed. Graphs with plateau_flag = False are kept and
  flagged, with a sensitivity analysis that excludes them.

## Stopping and logging

- Every run is appended to `results/autoresearch/runs.jsonl` (experiment `E13_equiv_pilot` / `_main`) and
  `results/E13_equiv/runs.csv`. Both files are append only.
- Commit after each condition finishes.
- Stop if 3 runs in a row fail, and summarise in RESEARCH_LOG.md.
- After the pilot, stop and report the between- and within-graph SD per metric. The main run needs the
  user's OK, after a runtime estimate.

## Known risks, declared before data

1. Escape latency is probably censored for every run. No native threat run in E06 (seeds 1–5) produced an
   escape or take-off label within 2 s.
2. E06/E08 found the baseline activation pattern nearly scene-insensitive at the neuron level.
   E11 (type-level readout, scene − default) found:
   - a strong, reproducible response for onfood (native r = 0.998, CI [0.993, 0.999]);
   - an unreliable one for nearodor (native r = 0.886, CI [0.16, 0.92] over 5 seeds);
   - threat was already known to be weak (E06/E08).
   The pre-specified odour − threat contrast is therefore expected to be noisy, and the pilot SDs will
   show by how much. Adding onfood would give a sensitive readout; it is not in this design (user's
   choice).
3. walk_T1R type blocks are nearly frozen (985 types / 1,728 neurons; the (c) Jaccard plateau is about 0.79,
   E09). Equivalence of (c) on walk_T1R is therefore close to trivial, and this is reported as such.
4. The S_in re-matching makes the in-strength of each subcircuit neuron native by construction, for every
   null.
