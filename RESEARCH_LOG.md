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
