# MaleCNS constrained nulls

Implementation of `male_cns_randomization_protocol.md`. Everything lives in this folder.
The rest of `Connectomes/` (data, prior FlyWire analysis, repos) is read-only input.

## Layout

| Path | Contents |
| --- | --- |
| `config/default.json` | Pinned inputs, NT -> sign map (with stated assumptions), block scheme, lower bound, autapse policy |
| `src/mcns_nulls/graph.py` | Load the Traced cohort (165,122 neurons, 25,563,197 edges), signs, blocks, edge strata |
| `src/mcns_nulls/nulls.py` | W-histogram shuffle, W-strength MCMC sampler (4-/6-cycle moves), alpha-interpolation |
| `src/mcns_nulls/diagnostics.py` | Invariant checks, actual perturbation size, per-stratum freedom (cycle space, 2-core) |
| `scripts/01_pin_graph.py` | Hashes and counts -> `results/graph-manifest.json` (cross-checked vs `../results/graph-audit.json`) |
| `scripts/02_audit_freedom.py` | Freedom per stratum for block schemes none / superclass / superclass_side -> `results/freedom/` |
| `scripts/03_pilot_nulls.py` | Full-graph chains + histogram control -> `results/pilot/<scheme>/report.json` |
| `tests/` | Exact invariants, uniformity vs brute-force enumeration, reachability limits |

## Run

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python scripts/01_pin_graph.py
.venv/bin/python scripts/02_audit_freedom.py
.venv/bin/python scripts/03_pilot_nulls.py --sweeps 0.25 1 4 16 --chains 2 --save
```

Peak memory is about 3.5 GB. Building the sampler index takes about 40 s.

## Declared choices (fixed before any task outcome)

- **Cohort.** Both endpoints have `status == Traced`, identical to the prior audit. No duplicate pairs exist. The 101 autapses are frozen.
- **Sign.** Taken from the source neuron's `consensus_nt`. ACh -> E; GABA, Glu, His -> I; DA, OA, 5-HT -> M; unclear or missing -> U. Glu -> I is an assumption, so it needs a sensitivity branch.
- **Stratum.** (source sign, source block, target block). Every move stays inside one stratum. This preserves each neuron's out-strength, each neuron's in-strength per source sign, and every sign-resolved block-to-block budget.
- **Blocks (primary).** `superclass` (25 labels). `superclass_side` is the finer sensitivity scheme.
- **Lower bound.** One synapse. Absent edges stay absent.
- **Count -> magnitude.** Assumed linear. A nonlinear map breaks strength matching and needs re-auditing.

## Website (`site/`)

Vendored from [Lulzx/fly-brain](https://github.com/Lulzx/fly-brain) (MIT, commit `ba0b4f8`), which runs
the MaleCNS spiking model in a MuJoCo body in the browser. Changes: `src/data.js` accepts
`?weights=native|strength|histogram`; new pages `index.html` (native → shuffled) and `compare.html`
(two arenas side by side + per-action neuron activity); the original viewer moved to `viewer.html`.

```sh
.venv/bin/python scripts/04_export_browser_nulls.py      # nulls on the simulator's exact w>=3 graph -> site/public/data/nulls/
cd site && npm install
node scripts/nulls_record_actions.mjs 4                  # headless runs -> public/data/nulls/actions.json
npx vite --port 5179                                     # http://localhost:5179/
```

To run the site locally, check a production build, or serve it from a VM (HTTPS, headers,
Caddy/nginx configs, tunnels, smoke test), see [`deploy/README.md`](deploy/README.md).

## Sampler

- **Moves.** Each step builds an alternating cycle of length 4 to 16 (`K_MAX = 8`) from the support only. Short cycles alone cannot connect every fixed-margin table with structural zeros (Aoki & Takemura 2005).
- **Delta.** Delta is drawn from the declared target restricted to that cycle's feasible line, so the kernel is reversible for `target="uniform"` (uniform over reachable tables; primary) and `target="hypergeometric"` (Poisson counts conditioned on margins; sensitivity branch).
- **Tests.** Exact checks against brute-force enumeration cover both targets and the 8-, 10- and 6-cycle-only supports.
- **Nulls for inference.** `make_nulls` uses the parallel Besag–Clifford scheme: one leg from native to a hub, then independent legs from the hub. Native and nulls are exchangeable, so Monte Carlo p-values are exact even if the chain mixes slowly. Never start every null from native.
- **Convergence.** Check with `scripts/07_mixing.py`: four chains from overdispersed starts (native, two concentrated, one spread), statistics that never refer to native, and rank-normalised split R-hat < 1.01. Distance from native is not a convergence measure.
- **Change reports.** `scripts/shuffle.py --net ... --kind ... [--target ...]` writes a per-edge / per-neuron / per-block report for any shuffle.

## Benchmark

- **v1 (exploratory).** `config/benchmark.json` and `results/benchmark/cx-pilot`. It used a shared native gain (a gain confound), tuning on native, and nulls started from native. Do not use it for inference.
- **v2 (prespecified).** `config/benchmark_v2.json` and `scripts/08_benchmark_v2.py`:
  - two gain regimes (common and per-network radius matched);
  - a cross-validated readout λ chosen by the same rule for every network;
  - memory capacity added as a task;
  - controls (memoryless, zero core, ESN) and a gate that decides which tasks count;
  - Besag–Clifford nulls (strength B=39, histogram and rewire B=19);
  - two noise seeds;
  - two-sided Monte Carlo p-values with Holm correction and equivalence margins.
