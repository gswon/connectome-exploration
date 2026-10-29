# Handoff: MaleCNS shuffled-brain project → VM

Purpose: let a fresh Claude Code session on a VM pick up exactly where the Mac sessions stopped
(2026-10-28). Read this file first, then `docs/PLAN_connectome_rl.md` (the approved-in-principle next step).

## 1. What this project is
- Question: does the *native* synapse-count allocation of the MaleCNS v1.0 connectome (165,122 neurons,
  10.5M connections with ≥3 synapses in the browser graph) matter for behaviour, beyond topology and
  per-neuron strengths? Randomize "properly" (avoid Ikegaya-2004-style surrogate mistakes).
- Two parts:
  1. Python pipeline `src/mcns_nulls/` (constrained weight nulls, surrogates, diagnostics, benchmarks).
  2. Website `site/` (copy of Lulzx/fly-brain, MIT, Vite): browser LIF whole-CNS model + MuJoCo fly body.
     Pages: `index.html` (1 · See the shuffle), `compare.html` (2 · Watch the fly), `neurons.html`
     (3 · Which neurons fire), `surrogates.html` (4 · How to shuffle).

## 2. Ground rules (from the user)
- Only create/modify files inside `Newer-approach/`. Everything else in `Connectomes/` is read-only input.
- Python: own uv env `Newer-approach/.venv` (never install into `Connectomes/.venv`).
- No heavy parallel sim runs on the Mac (user rejected `--jobs=12`); single sequential processes. On the VM, ask before launching large parallel jobs.
- Terse replies (caveman mode) are fine; keep files < 500 lines; run tests after changes.
- Prefer widely used benchmarks (OGBench) over niche evals.

## 3. Setup on the VM
```sh
# python pipeline
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q tests          # 22 tests should pass
# site
cd site && npm ci && npm run build && npx vite preview --port 4173
node scripts/nulls_smoke.mjs http://localhost:4173/   # all checks pass
```
### Data layout (VM, since the 2026-10-28 import)
The MaleCNS tables now live **inside** the repo at `data/` (git-ignored), not at `../data/` as on the Mac.
`config/default.json` paths are relative to the repo root (`PROJECT` in `src/mcns_nulls/graph.py`):

| path | used by |
|---|---|
| `data/processed/traced-edges.parquet` | `graph.py` (`edges`) |
| `data/raw/body-annotations.feather` | `graph.py` (`annotations`) |
| `data/raw/body-neurotransmitters.feather` | `graph.py` (`neurotransmitters`) |
| `data/raw/connectome-weights.feather` | `site/scripts/prep_graph.py` (full flat connectome) |
| `site/data/raw/*-male-cns-v1.0*.feather` | symlinks into `data/raw/` under the long names the `site/scripts/prep_*` scripts expect |

Verified: the three pipeline inputs hash-match the Mac `results/graph-manifest.json`, and `load_graph`
returns 165,122 neurons / 25,563,197 edges / 124,025,046 synapses as recorded there.

`results/graph-audit.json` (prior FlyWire audit) arrived a little after the rest of `data/` (the import
was still trickling in); `01_pin_graph.py` now tolerates it being absent (`matches_prior_audit: null`
instead of failing) but it is present here, so re-pinning gives the real cross-check again (`true`,
same `source_sha256` as the Mac manifest) — committed `results/graph-manifest.json` reflects that re-run.
Still absent: the raw neuroglancer skeleton set (`data/raw/skeletons/`, only 2 `.swc` files came
over) — `public/data/skeletons.flys` is already built, so only `prep_skel_tree.mjs` is blocked.
`../repos/flybody` (optional) was not imported. `data/reference/` (fig_*.csv, parquet traces) came
over but no current script reads it.

Also fixed: `pyproject.toml` was missing `torch` and `neurogym`, both imported at module scope by
`src/mcns_nulls/bench.py` — only worked on the Mac because they'd been installed ad hoc into that venv.
Both are now declared deps; `uv pip install -e '.[dev]'` alone is enough (dropped the old `numba` extra
arg, which was already a core dependency).

VM gaps: no `node`/`npm` (site build/preview and all `site/scripts/*.mjs` blocked) and **no GPU**
(`nvidia-smi` absent), which the section-7 plan assumes. `bench.py` only selects `mps` or `cpu` — will
fall back to `cpu` here, untested at full 165k-neuron scale.

## 4. Regenerate data (git-ignored large files)
| file(s) | regenerate with | time |
|---|---|---|
| `site/public/data/nulls/strength.u16`, `histogram.u16`, `summary.json` | `scripts/04_export_browser_nulls.py` | ~minutes |
| `site/public/data/nulls/{global,binary,strength6,motif,typepair,typemean,variability}.u16`, `{rewire,rewirerecip}.dst.u32`, `surrogates.json` | `scripts/09_export_surrogates.py` (`--only name,...` for a subset) | ~10–20 min |
| `site/public/data/nulls/landing.json` (page 1, all 11 shuffles) | `scripts/10_export_landing.py` (after 04 + 09) | ~10 s |
| `site/public/data/nulls/actions.json` (page 3 recordings) | `cd site && node scripts/nulls_record_actions.mjs 4 <conds> nearodor,onfood,threat,default` | ~24 s/run |
| `results/**/*.npz` | `scripts/03_pilot_nulls.py`, `08_benchmark_v2.py` | long |
| `site/body/flysuite/walking.hdf5` | copy from Mac (only used by `prep_flysuite_dump.py`) | — |

## 5. What was done (chronological)
1. **Null pipeline** (`nulls.py`): W-histogram shuffle, W-strength MCMC (alternating cycles, symmetric kernel), mixing diagnostics (`07_mixing.py`), CX frozen-core benchmark v2 (`08_benchmark_v2.py`). Result: in the CX rate model, native PDM 0.6745 vs strength nulls (B=99) not better (p=0.57 common gain) → no evidence allocation helps PDM there.
2. **Browser nulls** (`04_export_browser_nulls.py`): gentle (strength) + harsh (histogram) shuffles, `?weights=` mode in the site.
3. **"Modes look the same / loom doesn't work" fixes**:
   - Spontaneous behaviour is scheduled by scaffold rules shared across brains → added behaviour + escape readout on Watch page.
   - Loom ran on wall-clock time → now sim time: `FlyAgent.launchThreat` / `_threatStep` in `site/src/sim/fly.js`, worker message `{type:'threat'}`, `arena.js` relays.
   - `escapeGate` vetoed GF bursts during pivots/grooming → now only physical contact vetoes (`scaffold/plugins/escapeGate.js`, `escapeJump.js`).
   - Native escapes ≈11/15; check with `site/scripts/nulls_threat_check.mjs` (`WHY=1`, `TYPES=LPLC2,...`).
   - Bug found: nulls sampled at w≥3 but the model gates minSyn=6 → "strength-preserving" null changed effective in-strength (median 3.9%).
4. **Surrogate family v2** (`src/mcns_nulls/surrogates.py`, `scripts/09_export_surrogates.py`, tests `tests/test_surrogates.py`), all on the effective w≥6 graph:
   `global` (Shiu 2024 control), `binary` (equal weights), `strength6`, `motif` (motif-class strata: reciprocal × feed-forward-triangle bin), `typepair`, `typemean`, `variability` (σ=0.218 from L/R homologues), `rewire`, `rewirerecip` (dyad census exact).
   Loom screen (2 seeds): native 5/5, variability 4/4, motif 4/6, strength6/typepair/typemean ~1/6, global/binary/rewire hyperexcitable.
   Insight: type-level totals are not enough; loom computation lives in retinotopic within-type allocation → next rung "type pair × space"; hyperexcitable nulls need gain matching.
   Sources: Shiu et al. 2024 Nature; Damicelli et al. 2022 PLoS CB; Jin et al. 2026 FlyGM (arXiv 2602.17997); Lin et al. 2024 Nature. User's atlas site (chatgpt.site) is login-gated — ask user for an export.
5. **All 11 shuffles on every page** (2026-10-28): shared `condOptions()` in `site/src/nulls/charts.js`; page 1 dropdown + comparison table + neuron inspector (handles rewiring); page 2 picker always visible; page 3 dropdown, recordings for all 11 × 4 scenes; `scripts/10_export_landing.py`; recorder supports `.dst.u32`.
   Reminder: `vite preview` serves `dist/` → rebuild (`npm run build`) after any change or the old page shows.

## 6. Open items (site / nulls)
- Spatial type-pair surrogate (type pair × retinotopic column / soma-distance bin).
- Gain-matched versions of global / binary / rewire; dose–response (0.1, 1, 4, 16 sweeps).
- Triad-preserving rewiring; mixing diagnostics for typepair / motif chains.
- More seeds, B ≥ 19 draws per surrogate; sugar and odour assays; LPLC2→GF ablation positive control.
- Re-export v1 strength/histogram on the effective graph.
- dist ≈ 375 MB (nulls 263 MB): ship only effective edges if deploy size matters (`deploy/`).
- Open questions for user: headline claim S3 (beats cell-type wiring) vs S5 (beats plausible other flies); gain matching in every null; restrict to sub-circuits?

## 7. Next step: connectome as a learning system (see `docs/PLAN_connectome_rl.md`)
Discussion summary:
- **Hopfield / Boltzmann** as the trainer: rejected (needs symmetric W; Hebbian/CD rewrites the measured W; equilibrium dynamics unsuited to control; intractable at 165k units). Keep as an *analysis lens* (CX ring attractor, MB associative memory, energy of reciprocal sub-graph native vs `rewirerecip`).
- **Training**: actor-critic with the connectome as the actor's recurrent core (BPTT through a rate model ported from `site/src/ratenet.js` to JAX), critic = MLP. MPC only as a possible teacher.
- **Trainable params** (user choice): structure intact, w_eff = w·g_i. Phase 1: one gain per cell type (fair across native/surrogates). Phase 2: per-neuron deviation exp(d_i) with L2 penalty, to measure compensation.
- **Plain Hebbian**: no task signal, unstable, rewrites W → not alone. **Three-factor (DAN-gated) Hebbian** at KC→MBON (biological, uses connectome's own DANs) and **evolved Hebbian rules** (Najarro & Risi 2020) added as arms.
- **User asked for ablations over training regimes** R0–R6 (reservoir, actor-critic+BPTT, ES, DAN-gated three-factor, external-RPE three-factor, evolved/random Hebbian rules, e-prop, hybrid) × wiring conditions — full table in the plan.
- **Eval**: OGBench (Park et al., ICLR 2025): `antmaze-medium/large-navigate-v0`, `humanoidmaze-medium-navigate-v0`, `cube-single-play-v0`; 8 seeds.
  **Zero-shot** = OGBench protocol (offline training, 5 held-out goals, no test-time learning). **k-shot** (k=1,5,10 episodes) = our labelled non-standard addition, where MB plasticity should shine.
  Caveat: OGBench bodies are ant/humanoid/arm → tests the connectome as a computational prior, not fly biomechanics.
- **Compute**: Mac had 28 GB free, no CUDA → run on VM with 1 GPU (≥24 GB VRAM, ≥100 GB disk).
- Status: plan written, **not yet approved for implementation**. Earlier pick of flybody `walk_on_ball` was superseded by OGBench.

## 8. Prompt to paste on the VM
> Read `docs/HANDOFF.md` and `docs/PLAN_connectome_rl.md` in this repo. Set up the environment (section 3),
> regenerate the git-ignored data you need (section 4), run the tests, then enter plan mode and refine
> `docs/PLAN_connectome_rl.md` for this VM's GPU/disk before implementing Stage 1 (JAX connectome core +
> parity test vs `site/src/ratenet.js`) and the OGBench MLP baseline on `antmaze-medium-navigate-v0`.
> Only edit files inside this repo. Ask before launching large parallel jobs.
