# Research log: fly connectome null-model autoresearch

Started 2026-11-09. Machine: 1 CPU, 5 GB RAM, no GPU. Every run is logged to
`results/autoresearch/runs.jsonl` (config, seed, metrics, invariants, git hash, timings). One config per
experiment lives under `experiments/`. Runner: `scripts/autoresearch/run_experiment.py`. Sim harness:
`site/scripts/autoresearch/sim.mjs`. Null generators: `src/mcns_nulls/ladder.py` (tests: `tests/test_ladder.py`).

## 0. What already exists (repo survey)

**Connectome loading.** There are two paths onto the same MaleCNS v1.0 data (`data/`, git-ignored):
- Python pipeline (`src/mcns_nulls/graph.py`). It loads the Traced cohort from `data/processed/traced-edges.parquet` plus annotations and neurotransmitters: 165,122 neurons, 25.6M edges, 124M synapses, with hashes pinned in `results/graph-manifest.json`. A neuron's sign comes from its consensus NT: ACh→E; GABA/Glu/His→I; DA/OA/5-HT→M; unknown→U. Glu→I is a declared assumption. Blocks are `superclass` (primary) or `superclass_side`.
- Browser/Node model (`site/`). `site/scripts/prep_graph.py` builds a CSR `public/data/graph_w3.bin` (edges with ≥3 synapses: 10.5M edges, rows sorted by pre-neuron) and `neurons.bin` (soma xyz, class, NT, superclass, side), plus `meta.json` (types, instances). `ntsign.bin` holds the continuous per-neuron sign. **This is the graph every simulation here runs on.**

**Brain model.** The brain is a leaky integrate-and-fire network: conductance-based, compiled to WASM (`site/src/lifwasm.js`), with parameters calibrated in `public/data/brain_params.json` (rescored 0.794 ± 0.005 over 12 seeds). Key details:
- The `minSyn = 6` gate means only edges with ≥6 synapses carry current. That leaves **4,208,472 effective edges** once edges onto sensory or flyvis-driven neurons are dropped, since those neurons are externally forced.
- Delivered weight = count × size-dependent `inScale[target]` × `inhGain` (for inhibitory sources) × optional per-edge `edgeGain`.
- Kenyon cells get a raised threshold (`kcThreshold`); neuromodulation runs as a slow hormone/OA module (`src/sim/neuromod.js`).
- Vision is the flyvis network on the two eyes, which forces the optic-lobe input neurons.

**MuJoCo setup.** `site/src/sim/fly.js` (`FlyAgent`) runs this loop every 1 ms of simulated time: physics state → senses (+ compound eye every 10 ms) → sensory drive → 2 × 0.5 ms LIF steps → motor readout → actuators → 10 × 0.1 ms MuJoCo steps on `public/body/fly_physics.xml` (in-arena world from `src/sim/world.js`: food, odour, walls, optional looming threat).
- The default `mode: 'descending'` reads descending-neuron activity into gait commands (`src/sim/motor.js`, `public/body/gait.json`).
- Spontaneous behaviour is partly scheduled by scaffold rules shared across all brains (docs/HANDOFF.md §5.3), so behaviour labels alone are a weak readout of wiring.
- The headless recorder `site/scripts/nulls_record_actions.mjs` runs this loop in Node with the scenes `nearodor`, `onfood`, `threat` and `default`. On this machine 1 s of simulated time costs ~26 s wall.

**Nulls already implemented.**
- `nulls.py`:
  - W-histogram shuffle (the "harsh" `histogram`). It keeps the exact per-stratum weight multiset, but neuron strengths change.
  - W-strength MCMC (the **"gentle shuffle"**, `strength.u16`). It uses alternating-cycle moves within (source sign, source block, target block) strata and keeps topology plus every neuron's in/out strength by sign exactly, **but on the w≥3 graph**.
  - `rewire_equal_weight` (equal-weight target swaps).
  - Besag–Clifford parallel null generation.
- `surrogates.py` (family v2, all on the effective w≥6 graph):
  - `global` (Shiu 2024 permutation), `binary`, `strength6` (strength MCMC on the effective graph), `motif`, `typepair`, `typemean`, `variability`;
  - **degree-preserving rewiring** `rewire` (equal-weight target swaps: degree + strength exact) and `rewirerecip` (also keeps the dyad census).
- Shipped draws: `site/public/data/nulls/*.u16` / `*.dst.u32`, one draw each.
- Known issue (HANDOFF §5.3): because the gentle shuffle was sampled at w≥3 while the model gates at 6, it moves synapse mass across the gate. The "strength-preserving" null therefore changed effective in-strength (median 3.9%).

**Metrics used so far.**
1. CX rate-model benchmark v2 (`scripts/08_benchmark_v2.py`): PDM and memory capacity with Monte Carlo p-values. Result: native PDM 0.6745 is not better than strength nulls (p = 0.57).
2. Loom-escape counts in the browser model (native 5/5; variability 4/4; motif 4/6; strength6/typepair/typemean ~1/6; global/binary/rewire hyperexcitable).
3. Per-behaviour-label firing (`actions.json`): top neurons and mean rate per superclass.
4. The calibration score terms in `brain_params.json` (sugar→MN9, KC sparseness/specificity, PN, loom→GF, leg rhythm).
5. The online-RL dashboard results (`results/online_rl/`).

No per-region "activation accuracy" existed, so this loop defines one (below).

## Protocol for this loop

- **Task.** `nearodor`: the fly starts 0.6 from the origin near the odour source and runs 2 s closed loop, with vision on and the full MuJoCo body. Olfaction drives the AL→MB pathway, and walking drives motor and descending neurons.
- **Reference.** Native wiring at held-out noise seeds 101–103. A neuron counts as reference-active if it fires ≥1 spike in the 2 s in a majority of those runs.
- **Activation accuracy per region.** The fraction of a region's neurons whose active/silent state matches the reference. Also logged: balanced accuracy, fraction active, mean rate, and Pearson r of log(1+rate) against the reference.
- **Regions.** motor (cb_motor + vnc_motor, 815 neurons); MB = KC + MBON + DAN (4,501), also each separately; ALPN; DN; CX; VPN; optic, central and VNC intrinsic; all internal neurons.
- **Seeds.** Evaluation seeds 1–5. Each seed is a new null draw (null seed = sim seed) plus new sim noise. Native at seeds 1–5 is the noise ceiling.
- **Spread.** mean ± sd over the 5 seeds, with min/max in `summary.json`.
- **Stopping rule.** Stop after three consecutive experiments that add nothing new.

Sanity check before E01 (0.5 s nearodor, seed 1): the simulation is bit-identical for a repeated seed. In that run the gentle shuffle drops the active fraction from native 0.32 → 0.09 for KCs, 0.74 → 0.38 for MBONs and 0.30 → 0.10 for DANs. Motor active fraction is unchanged (0.51), but the motor mean rate drops 21 → 17 Hz.

---

## E01: strength diagnostic (`experiments/E01_strength_diagnostic.json`)

**What changed.**
- Added `strength_matched`. Each source's effective weights are permuted among its own existing targets (topology and out-degree exact). Then a per-target, per-sign `edgeGain` restores every neuron's effective E and I in-strength to native (max rel err 6e-8).
- Compared it with `real`, `gentle` (shipped `strength.u16`, one fixed draw) and an extra arm, `strength6` (shipped W-strength MCMC on the effective w≥6 graph, one fixed draw).
- Task: nearodor, 2 s, seeds 1–5, 20 runs + 3 reference runs, ~1 min each.

**Results** (activation accuracy, mean ± sd over 5 seeds; full tables in `results/autoresearch/E01_strength_diagnostic/summary.md`):

| condition | motor | MB | KC | MBON | DAN | DN | all internal | KC frac active |
|---|---|---|---|---|---|---|---|---|
| real (noise ceiling) | 0.964 ± 0.012 | 0.989 ± 0.002 | 0.989 ± 0.002 | 1.000 ± 0.000 | 0.993 ± 0.004 | 0.935 ± 0.009 | 0.964 ± 0.004 | 0.328 |
| gentle | 0.846 ± 0.003 | 0.750 ± 0.002 | 0.753 ± 0.002 | 0.604 ± 0.016 | 0.759 ± 0.005 | 0.772 ± 0.005 | 0.868 ± 0.001 | 0.091 |
| strength_matched | 0.841 ± 0.016 | 0.803 ± 0.007 | 0.802 ± 0.007 | 0.788 ± 0.027 | 0.820 ± 0.017 | 0.717 ± 0.030 | 0.846 ± 0.004 | 0.486 |
| strength6 (extra) | 0.878 ± 0.008 | 0.928 ± 0.002 | 0.924 ± 0.001 | 0.971 ± 0.017 | 0.964 ± 0.002 | 0.853 ± 0.007 | 0.926 ± 0.001 | 0.304 |

Corrected invariants are in `invariants_corrected.json`. A bug in `ladder.invariants` (since fixed) had scored weight-changing nulls on native's effective mask, so `runs.jsonl` overstates gentle's error for E01. Corrected values:
- gentle: median effective in-strength error 4.6% (E) and 5.0% (I), out-strength error 5.7%, and **+7.6% effective edges** (4.53M vs 4.21M), because mass crosses the minSyn gate.
- strength_matched: in-strength exact, out-strength median change 7.7% (a side effect of the gains), and 89% of effective weights moved.
- strength6: in- and out-strength by stratum exact; 80% of weights moved.

**What it shows.**
1. **No: the gentle shuffle's damage is not explained by the change in each neuron's total input.** Restoring every neuron's effective E and I in-strength exactly recovers only 0.05 of the 0.24 MB accuracy gap (0.750 → 0.803). It recovers none of the motor gap (0.846 → 0.841) and makes DN accuracy worse (0.772 → 0.717). These differences are ≫ the seed sd.
2. The failure mode flips. Under gentle, KCs are under-recruited (9% active vs 33%). Under strength_matched they are over-recruited (49%). So per-neuron input totals do not pin down KC sparseness: which PN→KC and KC→MBON edges carry the large counts does.
3. Weight allocation within a neuron matters beyond its total. strength6 keeps the same per-neuron in-strengths but moves weights only within (sign, superclass-block) strata via small MCMC moves, and it keeps out-strength exact. It gets much closer (MB 0.928, motor 0.878), yet is still ~30 seed-sds below real on MB.
4. Gentle is worse than strength6 mainly through the gate: it changes the effective wiring diagram itself (+322k effective edges). So "gentle" is not a strength-preserving null for this model.

Caveats:
- gentle and strength6 are single fixed draws, so their sd is sim noise only.
- strength_matched also perturbs out-strength, so out-strength and within-neuron allocation are confounded in point 3. E02 level (b) keeps both strengths exactly while rewiring.

**Next.** E02, the nested null ladder (a) degree → (b) + strength → (c) + cell-type blocks → (d) + space → (e) real, with the same task, seeds and metric.

## E02: nested null ladder (`experiments/E02_null_ladder.json`)

**What changed.** `ladder_null` in `src/mcns_nulls/ladder.py` applies constrained target swaps on the 4.21M effective edges. Each level only narrows the allowed swaps, so the levels nest exactly, and Dale's-law signs are kept at every level (signs are per source).
- (a) degree: any swap, then one global permutation of effective weights.
- (b) + strength: partners need equal weight and equal source sign, so in/out strength and in-strength by sign stay exact.
- (c) + cell-type blocks: (b), and partners share the source type or the target type (alternating rounds, groups rebuilt each round). Every (sign, pre type, post type) edge count and weight multiset stays exact: a degree- and strength-corrected microcanonical SBM on cell types.
- (d) + space: (c), and each new edge must fall in the same soma-distance quantile bin (16 bins) as the edge it replaces.
- (e) real.

Each level used 4 sweeps, except (d), which used 16 because its distance constraint rejects ~44% of proposals.

**Bug found and fixed mid-run.** The first level (d) runs were bit-identical to level (c): `distance_reject = 0`. Cause: 25,098 neurons (15%, mostly optic-lobe intrinsic and sensory) have no soma location. The resulting NaN distances made every quantile edge NaN, so the bin test always passed.
- Fix: impute missing somas from the mean of the neuron's (type, side), falling back to (superclass, side).
- Guard: `ladder_null` now raises if the bins are non-finite or if level (d) never rejects a swap.
- The bad (d) rows were removed from `runs.jsonl`, and (d) was rerun (git 357ad0c-dirty → logged).

**Results** (neuron-level activation accuracy, mean ± sd over 5 seeds; a new null draw per seed):

| level | motor | MB | KC | MBON | DAN | DN | CX | all internal | edges retargeted | frac active (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) degree | 0.697 ± 0.012 | 0.565 ± 0.005 | 0.567 ± 0.005 | 0.697 ± 0.034 | 0.501 ± 0.034 | 0.564 ± 0.010 | 0.599 ± 0.004 | 0.497 ± 0.004 | 99.96% | 0.699 |
| (b) + strength | 0.689 ± 0.014 | 0.677 ± 0.004 | 0.675 ± 0.004 | 0.643 ± 0.035 | 0.705 ± 0.013 | 0.615 ± 0.008 | 0.598 ± 0.007 | 0.712 ± 0.002 | 99.9% | 0.285 |
| (c) + type blocks | 0.910 ± 0.018 | 0.842 ± 0.003 | 0.837 ± 0.003 | 0.988 ± 0.013 | 0.855 ± 0.014 | 0.873 ± 0.006 | 0.906 ± 0.004 | 0.897 ± 0.002 | 71% | 0.314 |
| (d) + space | 0.931 ± 0.030 | 0.870 ± 0.006 | 0.862 ± 0.006 | 0.996 ± 0.006 | 0.937 ± 0.010 | 0.901 ± 0.033 | 0.945 ± 0.006 | 0.935 ± 0.007 | 24% | 0.318 |
| (e) real | 0.964 ± 0.012 | 0.989 ± 0.002 | 0.989 ± 0.002 | 1.000 ± 0.000 | 0.993 ± 0.004 | 0.935 ± 0.009 | 0.969 ± 0.005 | 0.964 ± 0.004 | 0 | 0.331 |

**What it shows.**
1. Degree and strength alone do not preserve activation. Both (a) and (b) sit near 0.7 on motor, and they fail in opposite directions on excitability:
   - (a), with weights placed at random, is hyperexcitable: 70% of internal neurons active vs 33%.
   - (b), with strengths exact but partners random, is hypoactive: KCs 11% active vs 33%.
   - Exact in/out strength buys MB +0.11 but nothing for motor. This agrees with E01: totals are not the active ingredient.
2. Cell-type block structure is the big step: motor +0.22, MB +0.17, all-internal +0.19, and overall excitability back to native (0.314 vs 0.331).
3. Space adds a further, consistent gain (all internal +0.04, DAN +0.08, CX +0.04). **But (d) also moves far fewer edges (24% vs 71%)**, so part of that gain may just be "closer to native". E04 controls for this.
4. A clear gap to real remains on MB at the neuron level (0.87 vs 0.99). E03 asks whether that gap is computation or identity.

**Next.** E03: re-score the saved spikes at the cell-type level to separate "wrong neurons of the right type fire" from "wrong amount of activity per type".

## E03: type-level re-scoring (`experiments/E03_type_level.json`, `scripts/autoresearch/rescore_types.py`)

**What changed.** No new simulations; E01 and E02 spike vectors were re-scored.
- `type_acc` = 1 − Σₜ nₜ|fₜ − fₜʳᵉᶠ| / Σ nₜ, where fₜ is the fraction of cell type t active. This is the highest neuron-level accuracy achievable given the per-type active fractions.
- `identity` = `type_acc` − `acc`: the part of the error due only to *which* neurons inside each type fire.
- Per-run rows are appended to `runs.jsonl` under experiment `E03_type_level`.

**Results** (mean over 5 seeds; full tables with sd in `results/autoresearch/E03_type_level/summary.md`):

| condition | motor type_acc | MB type_acc | KC type_acc | DAN type_acc | all type_acc | MB identity loss | KC identity loss | MB per-type r |
|---|---|---|---|---|---|---|---|---|
| real | 0.969 | 0.996 | 0.996 | 0.993 | 0.975 | 0.007 | 0.008 | 0.998 |
| gentle | 0.877 | 0.763 | 0.765 | 0.789 | 0.898 | 0.013 | 0.011 | 0.788 |
| strength_matched | 0.870 | 0.842 | 0.839 | 0.888 | 0.878 | 0.039 | 0.037 | 0.774 |
| strength6 | 0.895 | 0.977 | 0.978 | 0.976 | 0.948 | 0.049 | 0.053 | 0.990 |
| (a) degree | 0.730 | 0.758 | 0.769 | 0.649 | 0.551 | 0.193 | 0.202 | 0.142 |
| (b) + strength | 0.728 | 0.742 | 0.739 | 0.803 | 0.760 | 0.065 | 0.063 | 0.153 |
| (c) + type blocks | 0.932 | 0.983 | 0.986 | 0.951 | 0.941 | 0.142 | 0.149 | 0.983 |
| (d) + space | 0.937 | 0.988 | 0.989 | 0.971 | 0.961 | 0.117 | 0.127 | 0.991 |

**What it shows.**
1. **The ladder's remaining MB gap is almost entirely identity, not computation.** At the type level, (c) and (d) recover MB to 0.983 and 0.988 (real 0.996), and KC sparseness is native (33% active). Yet 12–15 points of neuron-level KC accuracy are lost because a different subset of KCs fires. That is expected if the odour → KC code is set by the specific PN→KC wiring: type-preserving nulls keep the code's statistics but not the code itself.
2. **The gentle and strength-matched failures are computational, not identity.** Their identity loss is small (0.01–0.04), but their type-level MB accuracy is 0.76 and 0.84 and the KC fraction active is badly off. E01's conclusion stands: they get the amount of activity per type wrong.
3. **Motor needs type-pair allocation, not topology.** strength6 keeps the exact topology with weights shuffled within superclass-block strata, and gets motor type_acc 0.895. Level (c) rewires 71% of edges but keeps type-pair weight multisets, and gets 0.932. On MB the two tie at the type level (0.977 vs 0.983), but strength6 wins clearly at the neuron level (0.928 vs 0.842) because it keeps the exact PN→KC partners. So motor/DN activation depends on how strongly each *type pair* is connected; KC identity depends on exactly *which* neurons are connected.
4. The remaining type-level gap to real is largest for DN (0.905 / 0.914 vs 0.939) and motor (0.93 vs 0.97). Space closes ~20–50% of the (c) → real gap at the type level (DAN 0.951 → 0.971, all 0.941 → 0.961), but this is still confounded by the number of edges moved.

**Next.** E04: perturbation-matched control. Run level (c) with 0.33 sweeps, which retargets ~24% of edges like (d) (calibrated: 0.2 sweeps → 16%, 0.3 → 22%). If c_matched ≈ d, the "space" gain was only "fewer edges moved"; if d > c_matched, distance dependence carries information beyond type blocks.

## E04: space vs perturbation size (`experiments/E04_space_vs_perturbation.json`)

**What changed.** Level (c) was run with 0.33 sweeps, calibrated so it retargets the same 24% of effective edges as level (d) (measured 23.9–24.0% per seed). The type-level re-score is in `results/autoresearch/E04b_type_level/`.

**Results** (mean ± sd, 5 seeds):

| condition | edges moved | motor | MB | KC | DAN | DN | CX | all internal | MB type_acc | all type_acc |
|---|---|---|---|---|---|---|---|---|---|---|
| (c) type blocks, 4 sweeps | 71% | 0.910 ± 0.018 | 0.842 ± 0.003 | 0.837 ± 0.003 | 0.855 ± 0.014 | 0.873 ± 0.006 | 0.906 ± 0.004 | 0.897 ± 0.002 | 0.983 | 0.941 |
| (d) + space, 16 sweeps | 24% | 0.931 ± 0.030 | 0.870 ± 0.006 | 0.862 ± 0.006 | 0.937 ± 0.010 | 0.901 ± 0.033 | 0.945 ± 0.006 | 0.935 ± 0.007 | 0.988 | 0.961 |
| **(c) matched, 0.33 sweeps** | 24% | 0.941 ± 0.007 | 0.924 ± 0.002 | 0.921 ± 0.002 | 0.944 ± 0.012 | 0.918 ± 0.006 | 0.941 ± 0.003 | 0.937 ± 0.003 | 0.991 | 0.960 |
| real | 0 | 0.964 ± 0.012 | 0.989 ± 0.002 | 0.989 ± 0.002 | 0.993 ± 0.004 | 0.935 ± 0.009 | 0.969 ± 0.005 | 0.964 ± 0.004 | 0.996 | 0.975 |

Edges moved by target region (seed 1, same 24% overall):

| condition | KC | MBON | DAN | motor | DN | CX |
|---|---|---|---|---|---|---|
| c_matched | 31.6% | 18.1% | 12.2% | 15.1% | 10.2% | 8.6% |
| d_space | 50.4% | 6.5% | 10.5% | 11.8% | 11.1% | 10.7% |

**What it shows.**
1. **The E02 "space" gain was a perturbation-size artefact.** At an equal number of moved edges, type blocks without space match or beat type blocks + space in every region. The ties are all internal (0.937 vs 0.935, type level 0.960 vs 0.961), CX and DAN; motor, DN and MB favour no-space. On this task and metric, soma-distance dependence carries no activation-relevant information beyond cell-type blocks.
2. Level (d)'s MB deficit comes from *where* its freedom lies. KCs and their PN inputs are spatially compact, so distance bins rarely block their swaps while blocking many others: (d) moves half of all KC-input edges. This again ties the MB neuron-level gap to KC input identity (E03).
3. Methodological lesson for the ladder: levels must be compared at matched perturbation size. Each added constraint also lowers the number of edges moved, so a raw ladder confounds "structure preserved" with "less perturbed". The (b) → (c) step has the same confound (99.9% vs 71% moved).

**Next.** E05: run level (b) at matched sizes (24% and 71% edges moved; calibrated 0.14 and 0.63 sweeps), to test whether the type-block gain survives at equal perturbation.

## E05: strength vs type blocks at matched perturbation (`experiments/E05_strength_vs_types_matched.json`)

**What changed.** Level (b) (degree + strength, partners unconstrained by type) was run with sweeps calibrated to move 24% (measured 24.2%) and 71% (71.2%) of effective edges. It is compared with level (c) at the same sizes (E04 `c_matched`, E02 `c_typeblocks`). The type-level re-score is in `results/autoresearch/E05b_type_level/`.

**Results** (neuron-level activation accuracy, mean ± sd over 5 seeds; type-level accuracy in brackets):

| edges moved | condition | motor | MB | DAN | DN | CX | all internal |
|---|---|---|---|---|---|---|---|
| 24% | (b) strength | 0.791 ± 0.010 [0.826] | 0.756 ± 0.011 [0.898] | 0.845 ± 0.013 [0.905] | 0.722 ± 0.018 [0.755] | 0.712 ± 0.011 [0.741] | 0.839 ± 0.006 [0.877] |
| 24% | (c) + type blocks | 0.941 ± 0.007 [0.951] | 0.924 ± 0.002 [0.991] | 0.944 ± 0.012 [0.971] | 0.918 ± 0.006 [0.930] | 0.941 ± 0.003 [0.959] | 0.937 ± 0.003 [0.960] |
| 71% | (b) strength | 0.731 ± 0.009 [0.775] | 0.672 ± 0.007 [0.851] | 0.725 ± 0.021 [0.821] | 0.640 ± 0.015 [0.684] | 0.615 ± 0.005 [0.651] | 0.750 ± 0.002 [0.803] |
| 71% | (c) + type blocks | 0.910 ± 0.018 [0.932] | 0.842 ± 0.003 [0.983] | 0.855 ± 0.014 [0.951] | 0.873 ± 0.006 [0.905] | 0.906 ± 0.004 [0.947] | 0.897 ± 0.002 [0.941] |
| ~100% | (b) strength (E02) | 0.689 | 0.677 | 0.705 | 0.615 | 0.598 | 0.712 |
| 0 | real | 0.964 | 0.989 | 0.993 | 0.935 | 0.969 | 0.964 |

**What it shows.**
1. **The cell-type block gain is genuine, not perturbation size.** At equal edges moved, preserving type-pair connectivity gains +0.10 to +0.29 in every region, and the effect is ≥ 10 seed-sds everywhere.
2. Without type constraints, moving even a quarter of the edges is badly damaging. At 24%, CX type-level accuracy drops to 0.74 and DN to 0.76, and excitability is low (CX 28% active vs 52%).
3. With type constraints, damage grows only slowly with perturbation size: all-internal type-level accuracy is 0.960 at 24% and 0.941 at 71%. Most of the activity pattern is therefore carried by the type-level wiring diagram (with exact neuron strengths). What remains is neuron identity within types (KC especially) plus a small type-level gap in motor/DN.

**Next.** E06: test that the conclusions are not specific to the odour task. Rerun the key contrasts (real, gentle, strength_matched, (b) at 24%, (c) at 24%) on the `threat` scene (looming disc from 0.5 s: visual → LPLC2/GF → escape pathway).

## E06: replication on the looming-threat scene (`experiments/E06_threat_replication.json`)

**What changed.** Same contrasts as E01/E05 on scene `threat`: a disc looms from 0.5 s to 1.2 s and holds until 1.8 s. Real, gentle, strength_matched, (b) at 24% and (c) at 24% moved; 5 seeds; reference = native at seeds 101–103 on the same scene.

**Results** (activation accuracy, mean ± sd):

| condition | motor | MB | DN | VPN | CX | optic intrinsic | all internal | behaviour (labels, seeds 1–3) |
|---|---|---|---|---|---|---|---|---|
| real | 0.968 ± 0.008 | 0.989 ± 0.001 | 0.942 ± 0.006 | 0.974 ± 0.001 | 0.966 ± 0.010 | 0.962 ± 0.002 | 0.965 ± 0.001 | walk/turn/PER mix |
| gentle | 0.853 ± 0.007 | 0.748 ± 0.003 | 0.767 ± 0.008 | 0.939 ± 0.001 | 0.817 ± 0.009 | 0.942 ± 0.008 | 0.866 ± 0.002 | no PER, more backward walking |
| strength_matched | 0.840 ± 0.015 | 0.803 ± 0.007 | 0.719 ± 0.023 | 0.936 ± 0.004 | 0.795 ± 0.015 | 0.931 ± 0.013 | 0.844 ± 0.004 | stuck turning right / standing |
| (b) 24% | 0.803 ± 0.011 | 0.755 ± 0.011 | 0.720 ± 0.011 | 0.923 ± 0.011 | 0.710 ± 0.015 | 0.911 ± 0.027 | 0.837 ± 0.008 | degenerate (100% walking backward on 2/3 seeds) |
| (c) 24% | 0.940 ± 0.008 | 0.925 ± 0.003 | 0.916 ± 0.006 | 0.954 ± 0.002 | 0.939 ± 0.004 | 0.956 ± 0.002 | 0.937 ± 0.001 | real-like mix incl. PER |

**What it shows.**
1. Every E01/E05 conclusion replicates on a second scene with nearly identical numbers (within ~0.01), and the ordering is unchanged. The behaviour labels follow the same ordering, which is the first behavioural readout consistent with the activation ranking.
2. **New, and methodologically important: the metric is almost task-insensitive.** The native reference activation sets of the two scenes agree as closely as two seeds of one scene do:

   | region | odour ref vs threat ref (state agreement) | frac active (odour / threat) | log-rate r |
   |---|---|---|---|
   | motor | 0.977 | 0.580 / 0.567 | 0.995 |
   | MB / KC | 0.990 / 0.990 | 0.335 / 0.334 | 0.999 |
   | DN | 0.944 | 0.546 / 0.546 | 0.983 |
   | VPN | 0.972 | 0.184 / 0.191 | 0.981 |
   | all internal | 0.967 | 0.324 / 0.330 | 0.992 |

   Even the loom pathway barely moves in this model within 2 s (LPLC2 1.2 → 1.75 spikes, GF/DNp01 ~1.5 spikes in both). So "fired at least once in 2 s" mostly scores the network's ongoing baseline state: which neurons are tonically recruited by the shared spontaneous and sensory drive. E01–E06 are therefore results about preserving the *baseline activation pattern*, not task-evoked computation. That makes it notable that KCs are 33% active without an odour-specific response. It may be tonic drive through PNs; this is a model property worth flagging.

**Next.** E07: a stimulus-evoked metric. For each wiring and seed, Δᵢ = spikes(threat) − spikes(default), where default is the same start, seed and wiring with no disc. Runs are bit-identical until loom onset at 0.5 s, so Δ is the stimulus response plus post-onset chaotic divergence. The reference is native Δ averaged over seeds 101–103. Score per region: Pearson r between a condition's Δ and the reference Δ (per seed, then mean ± sd), with native seeds 1–5 as the ceiling. This reuses E06's threat runs; it needs paired `default` runs for every condition and seed.

## E07 + E08: stimulus-evoked metric (`experiments/E07_default_pairs.json`, `experiments/E08_evoked_threat.json`, `scripts/autoresearch/evoked.py`)

**What changed.**
- E07 ran the paired no-stimulus control for every E06 condition and seed: scene `default`, the same start pose, seed and wiring, with no looming disc (25 runs + 3 reference runs).
- E08 is analysis only. Per neuron, Δᵢ = spikes(threat) − spikes(default) from the same seed and wiring. Reference Δ = native averaged over seeds 101–103.
- Scores per region: Pearson r of Δ vs reference Δ (`evoked_r`), the same restricted to the top-decile reference responders, sign agreement on responders (|Δ| ≥ 5 spikes), and the response gain (regression slope).

**Results** (`evoked_r`, mean ± sd over 5 seeds; full tables in `results/autoresearch/E08_evoked_threat/summary.md`):

| condition | VPN | optic intrinsic | DN | motor | CX | all internal |
|---|---|---|---|---|---|---|
| real (ceiling) | 0.089 ± 0.272 | 0.092 ± 0.319 | −0.035 ± 0.298 | −0.059 ± 0.146 | −0.352 ± 0.245 | −0.055 ± 0.270 |
| gentle | −0.052 ± 0.235 | −0.058 ± 0.275 | −0.053 ± 0.169 | −0.036 ± 0.066 | 0.034 ± 0.094 | −0.065 ± 0.204 |
| strength_matched | 0.033 ± 0.115 | 0.072 ± 0.168 | 0.017 ± 0.027 | −0.046 ± 0.084 | 0.018 ± 0.167 | 0.042 ± 0.132 |
| (b) 24% | −0.012 ± 0.069 | −0.065 ± 0.096 | 0.006 ± 0.062 | −0.046 ± 0.089 | 0.024 ± 0.142 | −0.041 ± 0.081 |
| (c) 24% | 0.098 ± 0.187 | 0.109 ± 0.200 | 0.027 ± 0.276 | 0.185 ± 0.123 | −0.063 ± 0.150 | 0.096 ± 0.193 |

Reference responders (|Δ| ≥ 5 spikes): 349 / 9,201 VPN, 38 / 1,314 DN, 67 / 815 motor, 4 / 4,501 MB.

**What it shows.**
1. **There is no reproducible loom-evoked response at the single-neuron level in this model.** Even native wiring at new seeds correlates with the native reference response at r ≈ 0.09 ± 0.27 in VPN and ≈ 0 elsewhere, with sign agreement at chance (~0.5).
2. The threat and control runs share everything until onset. After onset the network's chaotic sensitivity decorrelates them, so Δ is dominated by divergence noise, not by the stimulus. Responders are few (38 DNs, 4 MB neurons), consistent with E06's finding that GF/LPLC2 barely respond within 2 s.
3. Consequently no null can be ranked on evoked computation with 5 seeds. The (c) arm's motor r = 0.19 ± 0.12 is the only value whose interval excludes 0, and it exceeds the native ceiling, which says the ceiling itself is noise.
4. The informative readouts in this model remain the baseline activation pattern (E01–E06) and the type-level structure (E03).

Making a task-evoked metric work would need trial averaging over many more seeds (≥ 20 per condition), a stronger or longer stimulus, or frozen-noise pairing (identical noise streams after onset). Each costs roughly 4× the runs, so it is deferred; the user's new method list takes priority.

**Next.** The user asked to add the mathematical randomisation methods to the ladder. Repo check: none existed (max-entropy only cited in `research_notes/`; spectral code limited to a dense spectral radius; no eigenvector randomisation, spectrum-matched, low-rank or spatial-kernel nulls; **no synapse coordinates or skeletons**, so synapse-site reassignment is impossible). Built:
- `src/mcns_nulls/maxent.py`: DCM, RBCM, block-DCM, distance-DCM by L-BFGS ML; weight models; analytic motif E and σ. Tests check σ against 300 sampled graphs.
- `src/mcns_nulls/spectral.py`: spectrum, ARPACK cross-check, circular law, Henrici, SLQ, eigenvector randomisation, linear I/O map, W2.
- `src/mcns_nulls/n7.py`: spectrum-matched Metropolis.
- `src/mcns_nulls/subnulls.py` and `subcircuit.py`: subcircuits MB_R (2,609 neurons) and walk_T1R (1,728), embedding into the full brain with S_in re-matched.
- `scripts/autoresearch/subcircuit_analysis.py`, and `sim.mjs` now accepts a full replacement CSR.

E09 first checks MCMC mixing.

## E09: MCMC mixing (`experiments/E09_mixing.json`)

**What changed.** `ladder.ladder_trajectory` runs one chain and records, at cumulative sweep counts, the Jaccard similarity of the effective edge set to real. An edge counts as kept wherever it sits, so this is a stricter measure than "slots retargeted". Same seed as E02. The subcircuit chains (`n7.run_chain`, unconstrained) are tracked by swaps attempted per internal edge.

**Results** (Jaccard to real):

| chain | 0.25 sw | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | plateau? | used in E02–E06 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full (b) | 0.439 | 0.229 | 0.076 | 0.011 | 0.0020 | 0.0018 | — | — | — | yes, by 4 | 4 sweeps (mixed) |
| full (c) | 0.681 | 0.521 | 0.372 | 0.275 | 0.234 | 0.221 | 0.218 | — | — | yes, ~0.218 by 16 | 4 sweeps: 0.234 (slightly under-mixed) |
| full (d) | — | — | 0.915 | 0.860 | 0.789 | 0.711 | 0.641 | 0.584 | 0.543 | **no** (−0.04 per doubling at 64) | 16 sweeps: 0.641 (far from mixed) |

| subcircuit chain | 0.45 swaps/edge | 0.9 | 1.8 | 2.7 | 4.5 | sliced W2/R0 at end | radius ratio at end |
|---|---|---|---|---|---|---|---|
| MB_R (b) | 0.320 | 0.203 | 0.160 | 0.152 | 0.151 | 0.058 | 0.98 |
| MB_R (c) | 0.429 | 0.358 | 0.335 | 0.329 | 0.327 | 0.025 | 1.00 |
| walk_T1R (b) | 0.268 | 0.118 | 0.056 | 0.048 | 0.046 | 0.047 | 0.78–0.92 |
| walk_T1R (c) | 0.789 | 0.786 | 0.784 | 0.789 | 0.789 | 0.004 | 1.00 |

**What it shows.**
1. The level-(b) null in E02–E06 was mixed. Level (c) at 4 sweeps sat 0.016 Jaccard above its plateau, so it was marginally closer to real than an equilibrium draw; the E02 (c) numbers are a slight overestimate of a mixed (c) null.
2. **Level (d) does not mix in any affordable chain length.** It still loses 0.04 Jaccard per doubling at 64 sweeps (~25 min). E02's (d) at 16 sweeps was a 24%-retargeted perturbation, not a sample from the level-(d) ensemble. E04 already reinterpreted it as a perturbation-size control, and that conclusion stands, but no claim can be made about an equilibrium (d) null. A canonical alternative that needs no mixing is the distance max-entropy model in E10/E15.
3. Subcircuit chains plateau within ~2–3 attempted swaps per edge; ≥ 4.5 is used from here on.
4. **Walking type blocks are almost frozen.** walk_T1R has 985 types for 1,728 neurons, so type-preserving swaps can only reach a Jaccard of 0.79. Rung (c) in the walking circuit therefore barely differs from real, and its spectrum is nearly unchanged (sliced W2 0.004 R0).
5. In MB_R, rung (c) already keeps the spectral radius exactly and halves the spectral distance of rung (b). Spectrum matching (N7) can only add on top of that.

**Next.** E10: canonical max-entropy fits with log-likelihood, AIC and BIC per rung, plus analytic motif z-scores, on both subcircuits.

## E10: canonical max-entropy ladder (`experiments/E10_maxent.json`, `experiments/E10b_maxent_MB.json`, `src/mcns_nulls/maxent.py`)

**What.** Exact max-entropy (canonical) versions of each ladder rung, fitted by maximum likelihood on each subcircuit's internal effective edges. The binary models are ER, DCM (a), RBCM (a + reciprocity), BDCM (c: + cell-type block-pair counts), DDCM (a + distance kernel) and BDDCM (d). The weight models given topology are WG, WCM (b) and BWCM (b + c). Each model reports log-likelihood, AIC, BIC and analytic motif z-scores. Full tables: `results/autoresearch/E10_maxent/partial_walk_T1R.md`, `partial_MB_R.md`, `summary.json`.

**Fixes made before the MB_R numbers count.**
1. *OOM.* The first MB_R run died at the 4 GB limit (`E10b_oom.log`): `motif_stats` held 13 × 4 n² gradient buffers at once. It now accumulates one motif at a time, and fitted states are kept only for the motif models.
2. *BDCM non-convergence.* The second run "converged" with a constraint error of 7.2e3 and ll −13.4M (`E10b_unconverged.log`). The cause was 1,209 saturated block pairs: every possible pair in the block is an edge, so the MLE lies at θ = +∞. Saturated pairs are now pinned at P = 1, with log-odds computed in log space, and L-BFGS stops on the gradient only (`ftol` 0).
   - walk_T1R is unchanged under the fix: ll −11,077.2, k 14,588, 6,675 saturated blocks.
   - The 22 MB_R rows of the bad run were moved out of runs.jsonl into `superseded_MB_R_unconverged_BDCM.jsonl`; `superseded_partial_MB_R_unconverged_BDCM.md` is kept for the record.
3. MB_R BDCM/BDDCM still stall at a max block-count error of about 2 edges (degree error ≤ 0.5) on blocks of thousands of edges. I accepted this as converged enough for model comparison, since the BIC gaps are of order 10⁴–10⁵.

**Results (ΔBIC vs DCM; negative = better).**

| model | walk_T1R | MB_R |
|---|---|---|
| RBCM (a + recip) | +4,150 | +7,700 |
| BDCM (c) | +35,537 | **−92,139** |
| DDCM (a + space) | **−546** | −233 |
| BDDCM (d) | +35,545 | **−93,860** |
| best weight model by BIC | WCM (b) | BWCM (b + c) |

**What it shows.**
1. **MB_R: type blocks are the dominant structure.**
   - BDCM improves on DCM by ΔBIC −92k.
   - Space adds a further −1.7k on top of blocks (BDDCM vs BDCM), with λ ≈ 7.5k soma units.
   - Weights also prefer block strengths (BWCM BIC 331,720 vs WCM 333,083).
2. **walk_T1R: type blocks do not pay for their parameters.** With 1,020 types for 1,728 neurons, BDCM has 14,588 parameters. It fits far better (ll −11k vs −80k) but loses on BIC by +35k. Only space pays (DDCM −546). This is the canonical counterpart of the frozen (c) chain in E09.
3. **Motifs.**
   - walk_T1R: BDCM explains every triad class within |z| ≤ 3, while DCM leaves z up to +45 (class 300).
   - MB_R: no model explains the feedforward loop 030T (z −17 to −27, observed below expected) or full reciprocal triangles 300 (BDCM +67, RBCM +2.2). Reciprocity, which BDCM does not constrain, accounts for most of the MB_R triad excess.
4. **Implication for E13.** In MB_R, nulls (c) and BDCM are the models that the data support, which makes them meaningful equivalence candidates. On walk_T1R, (c) is near-trivial (E09), and BDCM is over-parameterised there.

**Next.** E13 equivalence test (E12 spectral fingerprint not yet run).

## E11: task-sensitive readout (`experiments/E11_readout*.json`, `scripts/autoresearch/readout.py`)

**What changed.**
- New readout on **cell-type mean rates** (13,048 types, internal neurons), paired by seed and null draw.
  - Δ = rate(scene) − rate(default), averaged over eval seeds 1–5.
  - Reference Δ = real wiring at seeds 101–108.
  - Scores: `profile_r` (Pearson r over the group's types), `top_r` (over the reference top 2% \|Δ\|) and `gain`.
  - 95% CIs by bootstrap over eval seeds.
- Scene decoding (default / nearodor / onfood) with a nearest-centroid classifier on the 200 most scene-discriminative types:
  - `own`: leave-one-seed-out on the condition's own runs.
  - `transfer`: trained on real refs and applied to the condition.
- Data: 3 scenes × (8 ref + real/gentle/strength_matched × 5 seeds).
  - Runs already done in E07 (default) and E01 (nearodor) were linked, not re-simulated (`Reuse` in `run_experiment.py`; the sim is deterministic).
  - onfood is all new.
- The runs.jsonl git hashes read `-dirty`: E13 code edits were uncommitted while E11 ran. They do not touch the E11 path, which is committed here as it ran.

**Results** (full table: `results/autoresearch/E11_readout/summary.md`):

| contrast | group | real (ceiling) | gentle | strength_matched |
|---|---|---|---|---|
| onfood − default | all types, profile r | **0.998 [0.993, 0.999]** | 0.739 [0.729, 0.746] | 0.636 [0.509, 0.662] |
| onfood − default | motor+DN | 1.000 [0.999, 1.000] | 0.851 [0.847, 0.853] | 0.681 [0.458, 0.751] |
| onfood − default | MB | 0.967 [0.847, 0.984] | 0.172 [0.145, 0.210] | 0.418 [0.054, 0.484] |
| onfood − default | CX | 0.987 [−0.314, 0.998] | −0.018 | −0.196 |
| nearodor − default | all types | 0.886 **[0.162, 0.922]** | −0.053 [−0.217, 0.129] | 0.178 [−0.089, 0.203] |
| nearodor − default | motor+DN | 0.934 [−0.043, 0.964] | −0.110 | 0.099 |

Scene decoding (chance 0.33):

| condition | own LOO | transfer (trained on real refs) |
|---|---|---|
| real | 0.600 | 0.800 |
| gentle | 0.733 | 0.333 |
| strength_matched | 0.733 | 0.400 |
| real (ref seeds, LOO) | 0.792 | — |

**What it shows.**
1. **The type-level, seed-paired readout is task-sensitive where the E06–E08 neuron-level metrics were not.**
   - onfood: native reproduces the reference response profile almost exactly (r = 0.998, tight CI).
   - Both shuffles are clearly below it, gentle at 0.74 and strength_matched at 0.64, with non-overlapping CIs.
   - MB separates most (0.97 vs 0.17 / 0.42).
2. **The odour scene is a weak, unreliable stimulus at 5 seeds.** Native nearodor − default has point r 0.89 but a bootstrap CI down to 0.16. Some seeds respond strongly and others barely do. This affects E13, which uses nearodor and threat.
3. Transfer decoding separates wiring from noise: real lands in the real brain's scene clusters (0.80), and both shuffles are at chance (0.33–0.40). The shuffles' higher *own* decoding (0.73) means their scenes stay distinguishable, but in a different region of state space.
4. Caveats:
   - The MB and CX top-responder sets have only 2 and 6 types, so `top_r` there is ±1 or unstable; use `profile_r`.
   - On food, the real fly feeds in 100% of windows, so the onfood contrast is partly "feeding vs not".

## E13 pilot: shuffled vs native equivalence, variance and feasibility (`analysis/prereg.md`, `configs/E13_equiv/`, `scripts/autoresearch/equiv.py`)

**What was run.** The pilot followed the prereg. Chain script: `results/autoresearch/run_E13_pilot.sh`; log: `E13_pilot.log`.
- **Panel:** seeds 101–105 × {nearodor, threat}. Eight runs were copied from E11 and E06 after a bit-identical re-simulation check; threat 104 and 105 were new sims.
- **Native:** seeds 201–210.
- **Nulls:** 4 nulls × 2 circuits × 10 graphs × 2 seeds × 2 scenes.

**Output.**
- 340 sims and 170 paired contrasts. **0 failed runs.**
- 18,020 rows in `results/E13_equiv/runs.csv`; 84 graphs in `graphs.csv`.
- Full SD table: `results/E13_equiv/variance_pilot.csv`.
  - sd_within: pooled SD of a graph's 2 seeds.
  - sd_between: SD of graph means, corrected (var(means) − within²/2, floored at 0).
- Pace: 53 s/sim. A null condition takes about 71 min.

**Graphs.**

| null | walk_T1R J / spectral radius | MB_R J / spectral radius | plateau_flag |
|---|---|---|---|
| native | 1 / 358 | 1 / 1949 | — |
| c (16 sweeps) | 0.785–0.795 / 358–359 | 0.327–0.330 / 1950 | walk 7/10, MB_R 10/10 |
| bdcm | 0.655–0.664 / 169–217 | 0.310–0.315 / 1526–1559 | n/a (independent draws) |
| b (8 sweeps) | 0.045–0.048 / 275–333 | 0.150–0.152 / 1917–1927 | walk 10/10, MB_R 7/10 |
| a (8 sweeps) | 0.032–0.036 / 123–198 | 0.135–0.136 / 1401–1450 | walk 10/10, MB_R 5/10 |

The 3 walk (c) graphs with plateau_flag = False move 0.005–0.008 Jaccard between 8 and 16 sweeps. This is fluctuation at the frozen 0.79 plateau seen in E09, not drift.

Other graph checks:
- The (a) graphs change the raw E/I mass (walk E 151.6k → about 164k), because the global weight permutation crosses source signs. This is expected for a degree-only null, and S_in re-matching restores the delivered in-strength.
- The b/a graphs with plateau_flag = False on MB_R change by just over 0.005 J between 4 and 8 sweeps.

**Key variance numbers (threat scene unless noted; full table in variance_pilot.csv).**

| metric | native seed SD | null sd_within | null sd_between | worst null − native |
|---|---|---|---|---|
| type_acc, own circuit (walk_T1R) | 0.0054 | 0.003–0.005 | 0–0.005 | a −0.046 (−8.5 native SD) |
| type_acc, own circuit (MB_R) | 0.0013 | 0.001–0.002 | 0.002–0.008 | a −0.20 (−161 native SD); c −0.011 (−9 SD) |
| type_acc, all_internal | 0.0013 | 0.001–0.002 | 0–0.0015 | MB_R a −0.010 |
| readout_profile_r, all (odour − threat) | 0.36 | 0.23–0.53 | 0–0.32 | MB_R b −0.41 |
| decode_margin, all | 0.11 | 0.05–0.22 | 0–0.11 | MB_R bdcm −0.34 |
| forward_speed | 0.080 m/s | 0.09–0.21 | 0–0.20 | small (≤ 0.5 SD) |
| turning_bias | 0.20 rad/s | 0.24–0.46 | 0–0.26 | MB_R b −0.46, bdcm +0.42 |
| PER_prob | 0.036 | 0.02–0.15 | 0–0.14 | MB_R bdcm +0.06 |
| escape_latency | censored in all 170 threat runs (escape_flag = 0 everywhere) | | | |

**Native left/right mirror** (native runs; δ input):
- type_acc: walk_T1R 0.972 vs walk_T1L 0.960 (Δ 0.012); MB_R 0.995 vs MB_L 0.996 (Δ 0.001).
- The walk mirror gap is about 2 native SDs.

**Smallest δ testable at the main n** (30 graphs vs 30 seeds, 80% power, true difference 0, α = 0.05 TOST; ≈ 2.97 SE):
- type_acc own: about 0.004–0.005.
- type_acc all_internal: about 0.0013.
- readout_profile_r: about 0.28.
- decode_margin: about 0.10.
- forward_speed: 0.09–0.14.
- turning_bias: about 0.21.
- PER_prob: 0.06–0.08.

**What it shows (descriptive only; no tests until δ is set).**
1. **The activation metrics separate the ladder cleanly.** On the own circuit, the order is c > bdcm > b > a in both scenes, and sd_between is ≤ the seed SD. (a) is far from native, so the positive control looks sensitive on type_acc. On MB_R even (c) is 9 native SDs below native on type_acc, and 90 on neuron-level acc.
2. **walk_T1R (c) sits within about 1 native SD**, as expected from frozen type blocks (prereg risk 3).
3. **The task-sensitive readout is noise-dominated.**
   - The native odour − threat profile r is 0.49 ± 0.36 across seeds, and nearodor decoding is only 0.70 correct for native.
   - Any δ the readout can support is wide (≥ 0.28 in r).
   - This matches prereg risk 2.
4. **Escape latency carries no information**, being censored everywhere (risk 1). Behaviour SDs are large relative to most null shifts. MB_R (b) and bdcm shift turning bias by about 2 native SDs in the threat scene.
5. **Between-graph SD is often estimated as 0**: with 2 seeds per graph the within-graph term dominates. Graph-to-graph variation is small next to sim noise for most metrics.

**Main-run estimate** (not started; needs the user's OK):
- Sims: 4 nulls × 2 circuits × 30 graphs × 2 seeds × 2 scenes = 960, plus 60 native, = 1,020 sims.
- Time: × 53 s ≈ 15.0 h, plus about 45 min of graph building (BDCM fits are cached). **About 16 h in total.**
- Graph ids `E13M-…`; seeds 301–330.

## Dashboard (`scripts/dashboard/build_dashboard.py` → `dashboard/index.html`, git-ignored)

Rebuilt from the repo root with `python3 scripts/dashboard/build_dashboard.py`. This machine has no `python` on PATH, so `python3` is used; the script needs only the standard library. It is rebuilt after every experiment, between jobs only.
- 2026-11-10, after E10b/E11: dashboard rebuilt. 343 runs.jsonl rows; no E13 rows yet.
- 2026-11-10T23:46:36Z E13 pilot native: dashboard rebuilt.
- 2026-11-11T01:03:05Z E13 pilot c_typeblock: dashboard rebuilt.
- 2026-11-11T02:20:26Z E13 pilot bdcm: dashboard rebuilt.
- 2026-11-11T03:34:24Z E13 pilot b_strength: dashboard rebuilt.
- 2026-11-11T04:47:40Z E13 pilot a_degree: dashboard rebuilt.
- 2026-11-11T04:47:42Z E13 pilot variance: dashboard rebuilt.
- 2026-11-11T08:05:47Z E13 main run started on the user's OK (1,020 sims, ~16 h); chain `results/autoresearch/run_E13_main.sh`, log `E13_main.log`.
- Deviation: the prereg says δ is set before the main run; at the start of the main run δ was still TBD. δ is to be set by the user before any main-run equivalence result is inspected, and this line records the order of events.
- 2026-11-11T08:58:21Z E13 main native: dashboard rebuilt.
- 2026-11-11T12:45:09Z E13 main c_typeblock: dashboard rebuilt.
- 2026-11-11T16:22:22Z E13 main bdcm: dashboard rebuilt.
- 2026-11-11T20:02:40Z E13 main b_strength: dashboard rebuilt.
- 2026-11-11T23:40:59Z E13 main a_degree: dashboard rebuilt.
- 2026-11-11T23:41:03Z E13 main variance: dashboard rebuilt.
