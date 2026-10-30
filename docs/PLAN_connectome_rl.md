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

## 2026-10-30 update: R5 (e-prop) promoted to primary arm; eval tiers added below OGBench

Context: `results/conncore_benchmark.json` (Stage 1 benchmark, this VM: 1 vCPU, 5.8 GiB RAM, no GPU)
measured full BPTT-through-the-connectome (what R1's "actor-critic + BPTT" actually costs, since
OGBench's own reference agents -- GCIVL/GCIQL/HIQL/CRL, now vendored at `third_party/ogbench-impls/` --
are themselves one-step-TD, offline, i.i.d.-minibatch, never touching the env during training,
confirmed by reading `main.py`'s loop) at ~17-18 CPU-hours per 1,000,000 steps for one actor/seed/env.
That's the expensive, least Sutton-&-Barto-aligned path.

**R5 (e-prop) is now the primary training arm**, not one ablation among several: online, step-by-step,
eligibility-trace-based (Ch. 12-13), no BPTT. R3/R3b (three-factor Hebbian, DAN-gated vs.
external-RPE-gated) remain a close biological variant worth comparing -- R3b's "M = external
reward-prediction error" *is* the TD error. **R1 (offline BPTT) is demoted to a GPU-gated stretch goal**,
revisit only if a GPU becomes available; it's not wrong, just the expensive path this VM already measured.

**Eval tiers**, cheapest/most-grounding first, replacing a single OGBench commitment (OGBench itself
stays as the already-benchmarked, GPU-gated stretch goal, not the near-term training target):
1. Correctness floor (no connectome, no env): `tests/test_eligibility.py`, TD(lambda) validated against
   the book's own 19-state random walk.
2. NeuroGym (`src/mcns_nulls/gym_adapter.py` + `online_rl.py`), on the existing CX circuit
   (`networks.load_net("circuit:CX", cfg)`, 2,950 neurons) -- `PerceptualDecisionMaking-v0` is the one
   task already proven to carry signal on this circuit (`config/benchmark_v2.json`'s gate).
3. Plain Farama Gymnasium classic-control tasks (`CartPole-v1`, `MountainCarContinuous-v0`) through the
   *same* adapter -- both literally Sutton & Barto's own worked examples.
4. VizDoom (`vizdoom:VizdoomBasic-v1`, headless via `SDL_VIDEODRIVER=dummy`, no X11 needed -- confirmed
   working on this VM, aarch64 wheel available, no source build) through the same adapter, as the
   highest-compute/"funky" tier.

**Logging + visualization**: `scripts/12_online_rl.py` writes a per-episode CSV
(`results/online_rl/<run-name>/log.csv`: episode, steps, return, mean |TD error|, gain mean/min/max/std,
wall-clock) plus a `summary.json`, every run, by default -- not just stdout. `scripts/13_plot_online_rl.py`
turns that CSV into `training_curves.png` (return, TD-error magnitude, gain distribution over episodes,
one y-scale each, never combined on a dual axis). Committed PNGs render inline in GitHub's file/PR view
with no server needed, which is why that's the format here rather than an interactive web page.

Still not built: dm_control, bsuite/Gymnax, Brax/JaxGCRL, R3/R3b/R4 plasticity variants, OGBench-scale
training -- documented next rungs, not re-opened unless asked.

**Real bug found and fixed via the first full `pdm_cx_400ep` run**: `online_rl.build_cx_actor`'s original
defaults (16 random input/output neurons out of 2,950, theta=0.5) left only ~1 neuron ever active on the
real CX circuit, and the 16 random output neurons essentially never included it -- `grad_log_pi` was
*exactly* zero every step, so gains never moved in a 400-episode run. Fixed to n_in=n_out=256, theta=0.1
(docstring in `online_rl.py` explains why); re-run showed real gradient signal and gain movement
(0.81-1.33 range by episode 160). Caught by watching the training-curves plot, not by unit tests --
`tests/test_online_rl.py`'s fast synthetic-net check doesn't exercise this failure mode, since a small
random net doesn't have the same density/threshold sensitivity as the real 2,950-neuron circuit.

## 2026-10-30: site rework -- shared nav, unified theme, live RL dashboard

The site (`site/`) had two incompatible, undocumented nav systems (a hardcoded "1 · See the shuffle /
2 · Watch the fly / ..." bar copy-pasted into 4 files, vs. ad hoc 1-2-line cross-links on the other 4,
neither linking to the other) and 5 independently-defined `:root` color themes. Reworked into:
- `site/src/nav.js` -- one shared nav component (same technique `structures.js` already used for its
  in-page TOC, applied site-wide), four non-linear pathway groups (Shuffle / Connectome / Simulation /
  Train), any page reachable from any other.
- `site/index.html` is now a hub (4 pathway cards); its old "step 1" shuffle content moved to the new
  `site/shuffle.html`.
- `site/src/theme.css` -- one shared color-token file, consolidating the 5 `:root` blocks. `fly.css`
  kept its own deliberate light("studio")/dark("dark field") macro-photography toggle rather than being
  forced dark (a real working feature, not an accidental inconsistency) -- imports theme.css for the
  broader shared vocabulary, keeps its own overrides for the tokens that intentionally differ per mode.
  `textbook.html`/`textbook.css` untouched (separate "ebook reader" sub-app, not one of the 4 pathways).
- Found and fixed a pre-existing bug along the way: `arena.html`/`fly.html`/`structures.html`'s prose
  said `<a href="./">brain viewer</a>` -- but `./` was the shuffle page, not `viewer.html`. Fixed to
  point at `viewer.html` directly.
- `site/online-rl.html` + `site/src/online-rl.js` -- the new RL training dashboard: run picker, three
  `linLines`-based charts (return, |TD error|, gain band), live auto-refresh (`setInterval` poll, new
  pattern -- none existed in the site before). `scripts/14_export_online_rl.py [--watch]` exports
  `results/online_rl/` into `site/public/data/online_rl/` for the dashboard to fetch; `--watch` loops for
  live monitoring (needs `npm run dev`, not `vite preview`, which serves a built, unchanging snapshot).
- Added `linLines` to `site/src/nulls/charts.js` (logLines is log-log only, filters non-positive values,
  unusable for return/TD-error which can be negative). Found and fixed a real bug in it during
  verification: a rolling-mean series' unfilled leading window (`NaN`) poisoned the whole chart's
  coordinate scale via `Math.min/max`'s NaN propagation -- bounds and polylines now filter to finite
  values first.
- `scripts/nulls_smoke.mjs` updated to check the new page layout (hub at `/`, shuffle content now at
  `shuffle.html`, plus a dashboard check) -- all checks pass against a full `npm run build`.

## 2026-10-30: epoch/checkpoint training, dashboard-triggered runs, compare view, VizDoom gameplay

`online_rl.run()` is now epoch-structured (`epochs`, `episodes_per_epoch`) and checkpoints after every
epoch (`save_checkpoint`/`load_checkpoint` in `online_rl.py`: gain_actor.theta, critic.w, and the actor's
w_in/w_out projections as one `.npz` + a `.json` sidecar). `resume_from=<checkpoint>` continues training
from a saved one -- `GymnasiumActor` gained optional `w_in`/`w_out` constructor fields for this, since
`__post_init__` JIT-compiles closures over them and JAX bakes closed-over array *values* in as
compile-time constants on first trace; mutating them on an already-constructed actor would silently keep
using the stale value forever. Checkpoints under `results/online_rl/*/checkpoints/*.npz` are small
(tens of KB) and committed, not gitignored like the other `results/**/*.npz` outputs -- they're the
saved/resumable state, not a regenerable derived artifact.

New `scripts/15_control_server.py`: a local control server (Python stdlib `http.server` only, no new
dependency) so `online-rl.html`'s new "Start a run" panel can list environments/runs and start/stop
training from the browser, spawning `scripts/12_online_rl.py` as a background subprocess. New "Compare"
panel overlays two runs' rolling-mean return/TD-error/gain curves plus a side-by-side summary table.

**Four-terminal workflow** for live dashboard-driven training:
1. `npm run dev` (serves `public/` directly from disk -- `vite preview` serves a frozen `dist/` snapshot)
2. `.venv/bin/python scripts/15_control_server.py` (lets the dashboard start/stop runs)
3. `.venv/bin/python scripts/14_export_online_rl.py --watch` (keeps the dashboard's data fresh)
4. optional: `.venv/bin/python scripts/12_online_rl.py ...` directly from a terminal instead of the
   dashboard -- the dashboard is a convenience layer, never required to train.
(Confirmed: the control server itself is reachable from a page served either way, `npm run dev` or
`vite preview` -- only the *live data* needs `npm run dev`, not the control server.)

**VizDoom now actually plays a game**: `VizdoomDefendCenter-v1` (survival combat, real win/lose) is the
featured VizDoom preset, not just `VizdoomBasic-v1`'s one-shot smoke test (kept as the cheap
compatibility check). Getting a real training run stable on it surfaced two real numerical bugs, both
fixed in `gym_adapter.py`/`eligibility.py`:
- VizDoom's screen is raw uint8 0-255 with no normalization -- fed straight into the linear critic, it
  overflowed to NaN within 2-3 episodes (`w += alpha*delta*trace` with an un-normalized ~230,400-dim
  feature vector). Fixed: `_flatten_obs` now min-max normalizes `Box` observations against the space's
  own bounds -- which uncovered a second issue, gymnasium's convention for "unbounded" is a *finite*
  sentinel (`+-3.4028235e+38`, float32's own max), not actual `inf`, so a plain `np.isfinite` check
  doesn't catch it and `hi - lo` overflows by itself; fixed with a magnitude threshold instead.
- Even normalized, 230,400 dims is still enough to make plain linear TD diverge (the "deadly triad":
  bootstrapping + function approximation + online updates) -- confirmed empirically, NaN by episode 2-3
  regardless. Fixed two ways: `_downsample_hw` block-mean-pools large image observations down to ~1,700
  dims before they reach the critic/actor, and `TDLambdaCritic` gained a `value_bound` clip (the same
  discipline `online_rl.run()`'s `gain_bounds` already applied to the actor, now applied to the critic
  too) so a few still-large steps can no longer cascade into overflow. `obs_dim()` -- used to size the
  actor's `w_in` -- was rewritten to encode a dummy zero observation rather than compute the size
  separately, so it can never drift out of sync with `encode_obs`'s actual (now variable) output length
  again.
