# Plan: MaleCNS connectome as policy core, evaluated on OGBench

## Context
User asked: treat whole network as Hopfield net / Boltzmann machine and train with RL? Or MPC / actor-critic
to maximise neuron output on a MuJoCo task? Follow-ups: storage tight on Mac (28 GB free) → may move to VM;
want to know zero-shot vs k-shot; want a widely used benchmark → **OGBench** (Park et al., ICLR 2025).

Answer: **Hopfield/Boltzmann = analysis lens, not trainer. Train with actor-critic (offline goal-conditioned
RL, OGBench's own algorithms), connectome as the actor's recurrent core, gradients by BPTT.** MPC not needed
(OGBench is offline; MPC would only be a teacher).

### Why not Hopfield / Boltzmann as the trainer
- Needs symmetric W for an energy; connectome is directed (369,972 mutual dyads of ~4.6M effective edges).
- Hebbian / contrastive-divergence learning **rewrites W** → throws away the measured connectome.
- Settles to fixed points / equilibrium samples; control needs transient closed-loop dynamics.
- CD sampling over 165k units: intractable, not meaningful for control.
- Optional side study only: CX ring attractor, MB associative memory, energy of reciprocal sub-graph native vs `rewirerecip`/`motif`.

### Zero-shot vs k-shot
- OGBench protocol = **zero-shot at test time**: train offline on a reward-free dataset, then evaluate on 5
  fixed held-out goals per env, no further learning, no demos. Success rate is the metric. This is the primary eval.
- Secondary (our addition, clearly labelled non-standard): **k-shot adaptation**, k = 1, 5, 10 online episodes
  on a new goal/maze, tuning only type gains + readout. Hypothesis worth testing: connectome prior helps few-shot more than zero-shot.

## Decisions (user, 2026-10-28)
- Goal: **science — does wiring help?** native vs surrogates vs MLP.
- Trainable: **Phase 1 type gains → Phase 2 per-neuron gains** (structure intact).
- Eval: **OGBench** (replaces flybody walk_on_ball; that stays an optional fly-body demo).

## Approach

### Policy architecture (connectome actor)
obs + goal → linear input map → sensory/ascending neurons' drive → connectome rate core (unroll K≈10–20 steps
of 1–2 ms per env step, hidden state carried) → linear readout from DNs → actions.
Gain on each neuron's outgoing synapses: w_eff_ij = w_ij · g_i. Topology, signs, relative counts fixed.
- Phase 1: g_i = G[type(i)] (~1–3k params). Same count for every surrogate → fair comparison.
- Phase 2: g_i = G[type(i)]·exp(d_i), + λΣd_i² (λ sweep); also on surrogates to measure compensation.
- Sub-circuit for speed: brain + VNC minus optic lobe (no pixels in state-based OGBench) ≈ 40–60k neurons.
Caveat to state on site/paper: OGBench bodies are ant/humanoid/arm, not a fly → this tests the connectome
as a **computational prior**, not fly biomechanics (same framing as FlyGM, Jin 2026).

### Training
- Use OGBench reference impls (JAX; `impls/` in github.com/seohongpark/ogbench): **GCIVL, HIQL, CRL, QRL, GCBC**.
  Swap only the actor network; critics/value nets stay MLPs as published. Start with HIQL + CRL (strongest on navigate).
- Port `site/src/ratenet.js` dynamics to JAX (sparse BCOO / segment_sum over CSR from `graph_w3.bin`,
  loader = `scripts/04_export_browser_nulls.py:read_browser_graph`; minSyn=6; signs from `ntsign.bin`).
- Surrogates loaded from `site/public/data/nulls/*.u16|.dst.u32` (`surrogates.py`).

### Envs (standard, state-based)
1. `antmaze-medium-navigate-v0` (pilot), 2. `antmaze-large-navigate-v0`, 3. `humanoidmaze-medium-navigate-v0`,
4. `cube-single-play-v0` (manipulation, non-navigation control). Stitch/explore datasets later.

### Conditions × seeds
Actors: MLP (OGBench default, and param-matched), native connectome, `strength6`, `motif`, `typepair`,
`variability`, `rewire`, random sparse degree-matched. 8 seeds (OGBench reports 8). Report success rate ± sd,
compare MLP to published numbers as sanity check.

## Training-regime ablations (user, 2026-10-28)
Question: which learning rule gets most out of the connectome, and does the wiring advantage depend on the rule?

### Regimes
| id | regime | what learns | data |
|---|---|---|---|
| R0 | frozen core, readout only (reservoir) | input map + DN readout | offline + online |
| R1 | actor-critic + BPTT (main arm A) | type gains (Phase 1) → per-neuron (Phase 2) | offline (OGBench standard) |
| R2 | ES on type gains (no gradients) | type gains | online |
| R3 | DAN-gated three-factor Hebbian, MB only | KC→MBON weights, bounded [0, 2×native], sign fixed; M = connectome DAN activity | online |
| R3b | as R3, M = external reward-prediction error | same | online |
| R4 | evolved Hebbian rules (Najarro & Risi 2020), ABCD per cell-type pair, ES outer loop | rule coeffs; weights adapt in-episode | online |
| R4b | as R4, random (unevolved) rules | — (control) | online |
| R5 | e-prop (local traces + learned learning signal) | type gains | online |
| R6 | hybrid: R1 pretrain, then R3 plastic MB at test | R1 params frozen, KC→MBON plastic | offline → online k-shot |

### Within-regime ablations
- Plasticity site (R3/R4): MB only vs DN-input edges vs all effective edges (bounded).
- Third factor: connectome DANs vs external RPE vs none (pure Hebbian + Oja normalisation → expect failure; negative control).
- Eligibility-trace τ (R3/R4/R5): 50, 200, 1000 ms.
- Bounds on/off (does unbounded plasticity drift the structure away?).
- Parameterisation (R1/R2/R5): Phase 1 type gains vs Phase 2 per-neuron.

### Wiring × regime design (fractional, to fit compute)
- Screen: all regimes × {native, `rewire`, MLP/random-sparse} × 3 seeds on `antmaze-medium-navigate-v0`.
- Full: best 2–3 regimes × all wiring conditions (native, `strength6`, `motif`, `typepair`, `variability`,
  `rewire`, random-sparse, MLP) × 8 seeds × 4 envs.
- Interaction of interest: does native > surrogate gap grow under local/biological rules (R3/R4) vs BPTT (R1)?

### Fairness + evaluation
- Online regimes compared at equal env-step budget; offline regimes on OGBench datasets. Never mix the two in one ranking.
- Zero-shot: OGBench 5 eval goals, success rate (R0, R1 official numbers).
- k-shot: k = 1, 5, 10 episodes on held-out goal/maze (all regimes; R3, R6 expected strongest).
- Also report: steps to 50% success, wall-clock, weight drift from native (‖w − w_native‖/‖w_native‖, sign flips = 0 check), param count.
- Stats: mean ± 95% CI over seeds; regime × wiring two-way comparison with seed-level bootstrap.

### Extra files
- `src/mcns_nulls/plasticity.py` (three-factor, evolved-rule, e-prop updates in JAX; bounds/sign clamp).
- `scripts/12_ablate_regimes.py --regime R? --wiring ? --env ? --seed ?` + results table → site page.
- `tests/test_plasticity.py`: bounds respected, no sign flips/new edges, Oja keeps norm, rule = 0 → weights unchanged.

## Storage / compute → VM recommended
| item | size |
|---|---|
| JAX[cuda] + MuJoCo + ogbench deps | 4–6 GB |
| OGBench datasets (4 envs above) | ~3–8 GB (humanoidmaze largest) |
| connectome + surrogates (copy from site/public/data) | ~0.5 GB |
| checkpoints/logs | 1–3 GB |
Mac has 28 GB free and no CUDA; whole matrix = 8 actors × 8 seeds × 4 envs × 1M steps — GPU-days.
**Run on VM with one GPU (≥24 GB VRAM, ≥100 GB disk).** Mac only for code + unit tests + tiny pilot.

## Files (inside Newer-approach/)
- `src/mcns_nulls/conncore_jax.py` (core + input/readout, gain params), `src/mcns_nulls/ogb/` (actor adapters for OGBench impls, k-shot loop).
- `scripts/11_train_ogbench.py --env --agent --actor {mlp,native,<surrogate>} --phase {1,2} --seed`.
- `tests/test_conncore.py`.
- Reuse: `read_browser_graph`, `surrogates.py`, `site/src/ratenet.js` (reference), `site/src/lifdiff.js` (later spiking transfer).

## Verification
- `pytest tests/test_conncore.py`: JAX core vs `ratenet.js` dump parity; grad vs finite diff; gain=1 reproduces native dynamics.
- OGBench MLP baseline on antmaze-medium-navigate reproduces published success within CI (pipeline sanity).
- Pilot: native connectome actor, 1 seed, 200k steps, success > 0.
- Full: learning curves + zero-shot success table; k-shot curves; site page summarising results.
