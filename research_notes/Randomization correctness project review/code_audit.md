# Code audit: correctness and limits of the MaleCNS null-model randomization (mcns_nulls)

Scope and method. This is a read-only audit of `/Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach` (written P below). I read the protocol, all of `src/mcns_nulls`, the scripts, the configs, the tests and the result files. The test suite passes (`.venv/bin/python -m pytest -q`: 12 passed in 3.7 s). I also ran small audit experiments, which are not saved in the project; their scripts were in a session scratchpad that no longer exists, and each method is described inline so it can be re-run:
- **Exact kernel check.** I re-derived the transition matrix of `_run` line by line on small supports and compared the compiled numba sampler's one-step frequencies against it.
- **Reachability check.** I compared the states reachable by breadth-first search over all 4-cycle and 6-cycle moves with a full enumeration of the fiber (every integer weighting with the same margins).
- **Browser graph analysis.** On the w>=3 browser graph I ran a residual-digraph strongly-connected-component (SCC) analysis, computed weight-tail statistics of the exported draw, and counted equal-weight rewiring groups.
- **CX chain and strata.** I continued a W-strength chain on the CX circuit to 256 sweeps (about 76 s) and rebuilt the CX strata.

I did not run the full-graph sampler or the benchmark. Severity tags: **[critical]**, **[important]**, **[minor]**.

## Q1. Is the W-strength MCMC kernel symmetric (detailed-balanced) as implemented, and are there subtle bugs?

### Takeaway
Yes. As implemented, the 4/6-cycle "heat-bath" kernel is exactly symmetric. Its stationary distribution is uniform over the integer weightings reachable from native, and I found no correctness bug in the cycle selection, segment lookup, binary search, autapse freezing, delta range or integer handling. The issues are elsewhere: reachability, mixing, diagnostics and how the draws are used. Two minor code-hygiene issues remain: an unchecked uint16 export path and duplicated stratum code.

### Cited Findings
- **Cycle choice uses only the support, never the weights.**
  - Rectangles: `e1` is uniform over all edges, `e3` is uniform in the (dst, stratum) in-segment of `e1`, `e2` is uniform in the (src, stratum) out-segment, and `e4` is a binary-search lookup of b->d in b's out-segment of the same stratum.
  - Hexagons: `e3 -> e4 -> e5 -> e6` are uniform segment picks, then `e2` = a->f is a lookup.
  - The distinctness rejections (`e2==e1`, `e3==e1`, `e4==e3`, `e5==e4`, `src[e5]==a`, `e6==e5`, `dst[e6]==c`) guarantee 4 or 6 distinct edges forming a genuine alternating cycle, all inside one stratum.
  - Source: [src/mcns_nulls/nulls.py:128-167](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py).
- **Delta is uniform over the full feasible integer interval.** That interval is `[max(lower - w[plus]), min(w[minus] - lower)]` and always contains 0. Every point on the line is equally likely from any state on that line, and delta = 0 gives a lazy self-loop, so the chain is aperiodic. This matches protocol §5's bound formula. Sources: [nulls.py:99-120](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py); [male_cns_randomization_protocol.md:67-72](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md).
- **Frozen edges cannot move.** Edges with stratum -1 (autapses) are skipped as `e1` (nulls.py:130-132). They can never be picked as e2..e6 either, because every pick or lookup happens inside a segment keyed by (node, stratum >= 0) ([nulls.py:40-50, 76-96](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py)). Audit result: the 8 CX autapses are unchanged in the saved 64-sweep draw, and every result file reports `frozen_changed = 0`.
- **Exact transition-matrix check (audit run).** I built the matrix of the implemented kernel, mirroring nulls.py:128-167, on four supports:
  - irregular 4x4, 11 edges, 26 states;
  - hexagon-only, 3 states;
  - two strata plus a frozen autapse, 7 states;
  - lower bound 3 with rectangles and hexagons, 10 states.

  In all four, max|P - P^T| = 0.0, rows sum to 1 within 2e-15, and each fiber forms one communicating class. The second-largest eigenvalue modulus (SLEM) is 0.9815 for the 26-state case.
- **The compiled code matches the derived kernel (audit run).** I ran 200,000 independent single steps of `StrengthSampler.run` from one state of the 26-state support. They reached exactly the 11 states the exact kernel predicts (chi2 = 13.3, df = 10, p = 0.21). P(stay) was 0.9162 empirically versus 0.9159 exact. So the symmetry result applies to the numba code itself, including `_find` and `_pick`.
- **Long-run uniformity (audit run).** 40,000 draws at thin = 25 on the 26-state support visited all states, with counts 1442 to 1655 against an expected 1538.5 (chi2 = 43.7, df = 25, p = 0.012). Independence is violated here: with SLEM 0.9815 the lag correlation at thin 25 is about 0.63, which explains the excess chi2. The project's own uniformity test has the same weakness. It uses a complete 2x3 support with equal degrees and thin = 10, and treats draws as independent. Source: [tests/test_nulls.py:62-74](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/tests/test_nulls.py).
- **Integer handling is safe.**
  - Weights are copied to int64 inside the sampler (nulls.py:69). Strength totals use float64 bincounts (exact below 2^53) ([diagnostics.py:10-11](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)).
  - Rewire keys `stratum*(wmax+1)+w` and `src*n+dst` (n is about 165k) fit in int64.
  - Seeds are re-set per `run` call through numba's `np.random.seed`. Pilot seeds `seed+1000*c+ci` and export seeds `seed*100+i` do not collide ([scripts/03_pilot_nulls.py:58](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/03_pilot_nulls.py); [scripts/04_export_browser_nulls.py:67](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/04_export_browser_nulls.py)).
- **uint16 export.** `04_export_browser_nulls.py:72-73` raises if any null weight exceeds 65535. `scripts/shuffle.py:50` writes `w.astype(np.uint16)` with no such check ([shuffle.py:47-50](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/shuffle.py)). The exported browser draw's maximum is 3148 (native max is 2591; audit run), so nothing has overflowed yet. Single-neuron strengths reach about 105k synapses (`abs_err_max` 105,374 in the pilot histogram strength errors), so overflow is possible in principle. **[minor]** Fix: add the same guard in shuffle.py.
- **Stratum construction is implemented three times.** The copies are [graph.py:96-119](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/graph.py), [networks.py:44-52](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/networks.py) and [04_export_browser_nulls.py:54-61](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/04_export_browser_nulls.py). They use different missing-NT keys ("missing" versus "unknown") and different autapse handling: a hard-coded freeze in 04, a `freeze_autapses` flag in networks.py, and the config policy in graph.py. **[minor]** Fix: one shared function, with a test asserting identical strata.

### Verdict on the six known claims
- **(a) The kernel is symmetric, so the target is uniform over reachable weightings: CONFIRMED.** Evidence is the exact matrix check and the compiled one-step check above. The docstring states this correctly ([nulls.py:7-13](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py)).
- **(b) 8+-cycle directions are never proposed: CONFIRMED.** Only rectangles and hexagons exist in `_run`. `test_octagon_only_support_is_frozen_known_limitation` asserts an 8-cycle support never moves ([tests/test_nulls.py:88-96](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/tests/test_nulls.py)).
- **(c) The chains have not mixed: CONFIRMED for the full and browser graphs, NOT for CX.**
  - Browser graph: log-weight correlation with native is 0.948, 0.839, 0.642 and 0.469 at 1, 4, 16 and 64 sweeps.
  - Full graph: the two chains' L1 distance from each other is 0.054, 0.174, 0.419 and 0.683 at 0.25, 1, 4 and 16 sweeps, still growing.
  - CX circuit: summary statistics plateau by about 64 sweeps (see Q3).
- **(d) Strata = (source sign, source block, target block), with sign from consensus NT and glutamate -> I: CONFIRMED.** Sources: [graph.py:96-110](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/graph.py); [config/default.json:10-21](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/default.json).
- **(e) The browser null uses lower bound 3: CONFIRMED.** `LOWER = 3` ([04_export_browser_nulls.py:25](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/04_export_browser_nulls.py)), and `Net._browser` sets `lower_bound=meta['minWeight']` ([networks.py:111](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/networks.py)). The summary records `"lower_bound": 3` and `min_weight` 3.0 ([site/public/data/nulls/summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/summary.json)).
- **(f) Rewiring uses equal-weight, same-stratum target swaps: CONFIRMED.** Source: [nulls.py:170-223](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py).

### Inferences
- Correctness of the kernel is not where this pipeline falls short. A reviewer can accept "uniform over the reachable class" as implemented.
- Any change that keeps cycle selection a function of the support alone stays symmetric. That includes choosing d from the common out-neighbours of a and b, or adding random alternating 8-cycles. Such a change keeps the same uniform target, so efficiency fixes (Q3) need not touch correctness.
- **[minor]** Fix for the tests: replace the chi2-on-autocorrelated-draws test with the exact transition-matrix symmetry and one-step check described above, on an irregular support that needs both move types.

### Gaps
- I did not exhaustively verify numba RNG stream quality across adjacent integer seeds. This is low risk, since Mersenne Twister seeding scrambles small seeds.

## Q2. Is "uniform over integer weightings with fixed support and margins" a sensible null for synapse counts, and what does the project's data show?

### Takeaway
It is a defensible, transparent conditional null (protocol §5 explicitly allows it), but it is one specific choice. It treats every integer table as equally likely: a Bose-Einstein-like count model in which entries are close to geometric. The alternative of synapses as distinguishable units gives a hypergeometric target with lighter tails. The project's own draws show the uniform null keeps the overall weight histogram close to native: KS 0.036 on the browser graph and 0.021 on CX. What it relocates is which edges are heavy: native top-1% edges keep only 65% (browser) to 82% (full graph, 16 sweeps) of their mass. The choice of target should be stated and given a sensitivity analysis, not left implicit.

### Cited Findings
- **The protocol leaves the target open.** It says an explicitly defined conditional ensemble is "one transparent choice" while "a different choice can favor an empirical weight distribution. These are different scientific nulls." ([male_cns_randomization_protocol.md:78](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)).
- **Theory of uniform random tables.** Under the uniform measure on tables with given margins, a random table is close with high probability to a "typical table" that maximizes a strictly concave entropy-like function. This typical table can differ greatly from the independence table, and its entries behave like independent geometric variables ([Barvinok, CPC; arXiv 0806.3910](https://ar5iv.labs.arxiv.org/html/0806.3910); [Cambridge record](https://www.cambridge.org/core/journals/combinatorics-probability-and-computing/article/what-does-a-random-contingency-table-look-like/1333C7BC397410FF963C12227D4F9F04)).
- **The exact-test framework uses a different target.** Diaconis and Sturmfels' Markov-basis framework samples from exponential families conditioned on sufficient statistics; for contingency-table exact tests that conditional distribution is hypergeometric, not uniform ([Diaconis & Sturmfels 1998, Ann. Stat. 26:363-397](https://www.projecteuclid.org/download/pdf_1/euclid.aos/1030563990)).
- **Browser graph, exported strength draw (64 sweeps) versus native (audit run on [strength.u16](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/strength.u16)):**

  | Statistic | Native | Strength draw |
  |---|---|---|
  | p50 / p90 / p99 / p99.9 | 5 / 20 / 74 / 195 | 6 / 19 / 69 / 184 |
  | Max | 2591 | 3148 |
  | Edges with w >= 100 | 55,500 | 47,920 |
  | Edges with w >= 500 | 515 | 671 |
  | Top-1% mass share | 0.126 | 0.120 |
  | Fraction at the lower bound | 0.249 | 0.218 |

  - KS distance (w capped at 200) is 0.036.
  - The native top-1% edges keep 64.6% of their mass in the strength draw and 10.4% in the histogram draw.
  - Spearman correlation between native and null weights is 0.359.
- **Full graph.** Heavy 1% retention is 0.996, 0.984, 0.941 and 0.817 at 0.25, 1, 4 and 16 sweeps, still falling. The W-histogram draw keeps 0.076 and has log-weight correlation 0.027 ([results/pilot/superclass/report.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/pilot/superclass/report.json)).
- **CX circuit.** The W-strength draw has `weight_hist_ks` 0.021 and `log_weight_corr_on_shared` 0.516 ([results/shuffles/circuit-CX_strength_family_s1/summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/shuffles/circuit-CX_strength_family_s1/summary.json)). In my 256-sweep CX chain the fraction at the lower bound settles at 0.343 (native 0.363), and the top-1% share settles at 0.156 (native 0.144).
- **W-histogram breaks neuron budgets badly** (protocol's histogram control). Median relative out-strength error is 0.30 for E and 0.36 for I sources. The maximum absolute out-strength error is 105,374 synapses on the full graph ([report.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/pilot/superclass/report.json)).
- **Canonical alternative.** Maximum-entropy canonical ensembles impose degree and strength constraints only on average. They give exact, independent samples by construction ("Maximize and Sample"), stay unbiased for strongly heterogeneous networks, and are generally not equivalent to their microcanonical counterparts ([Squartini, Mastrandrea & Garlaschelli 2015, NJP 17:023052; arXiv 1406.1197](https://arxiv.org/pdf/1406.1197)).

### Inferences
- The worry that the uniform null destroys heavy tails is not borne out at the histogram level. Heavy-tailed, sign-resolved neuron strengths on a sparse support force heavy-tailed entries. What the null scrambles is the identity of the heavy edges. That is the intended contrast (protocol §4: "allocation of magnitude among existing edges").
- **[important]** No statistic in the pipeline checks whether the null preserves or destroys structure the hypothesis cares about beyond rank correlation: for example per-neuron weight concentration, or reciprocity of weights. Add per-neuron weight-entropy or max-share statistics to the change report so readers can see what kind of allocation the null replaces.
- **[important]** Fix: state the target explicitly ("uniform on lattice points of the fixed-support, fixed-margin, w >= lb polytope") in run metadata and on the site. Add one alternative-target branch as a sensitivity analysis. Two cheap options:
  - Hypergeometric or "independent synapses" target, P(W) proportional to the product of 1/(w_e - lb)!. This needs only a change to how delta is drawn in `_shift`: a heat-bath with probability proportional to the product of 1/(w +/- delta - lb)! along the line. The rest of the kernel is unchanged.
  - Canonical, fixed-support maximum-entropy model with per-node multipliers (geometric entries). This gives exact i.i.d. draws with strengths matched only in expectation.
- The W-histogram and W-strength nulls differ by an order of magnitude in perturbation: L1 1.22 versus 0.57 and log-correlation 0.03 versus 0.59 on the full graph. Any performance difference between them confounds "which constraint" with "how far from native". The protocol's interpolation dose-response (U_alpha) is implemented ([nulls.py:35-37](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py)) but is used only on the site slider, not in the benchmark.

### Gaps
- The stationary distribution of the full-graph null is unknown because the chains have not mixed. The 64-sweep tail numbers on the browser graph may shift with longer runs, though on CX the tail statistics are stable from 64 to 256 sweeps.
- No implementation exists for the protocol's "W-histogram-plus-strength" control, the Milisav-style annealing in protocol §4 and §5 ([protocol:45-54, 80](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)). I found no code for it in `src/` or `scripts/`.

## Q3. How serious are the reachability gap (no 8+-cycle moves) and the lack of mixing; what should convergence diagnostics show, and what does the code track?

### Takeaway
Mixing is the dominant problem for the full and browser graphs. **[critical]** before any inferential use, though not for the CX benchmark, where summaries plateau by 64 sweeps. The reachability gap is real but probably small, **[important]**. It also does not by itself invalidate a conditional randomization test: the native state's communicating class is a legitimate conditioning set, provided draws are genuinely uniform on it. Current diagnostics only measure distance from native, starting all chains at native. They cannot establish stationarity.

### Cited Findings
- **Reachability theory.** For two-way tables with structural zeros, the unique minimal Markov basis consists of degree-2 basic moves plus "df 1" loops of degree up to min(I, J). In general, moves of every loop length are needed, not just 4- and 6-cycles ([Rapallo & Yoshida, arXiv 0905.4841, summarizing Aoki & Takemura 2005, J. Stat. Comput. Simul.](https://arxiv.org/pdf/0905.4841)). The Markov-basis framework ([Diaconis & Sturmfels 1998](https://www.projecteuclid.org/download/pdf_1/euclid.aos/1030563990)) requires a basis that connects every fiber.
- **Reachability experiments (audit run).**
  - A chordless 8-cycle glued to a rectangle (14 edges): the fiber has 4 states, and 4/6-cycle moves reach only 2 from native.
  - 175 random sparse supports (4-6 sources x 4-6 targets, out-degree 1-3, at most 14 edges, more than one state): only 1 (0.6%) had a fiber not connected by 4/6 moves. In that case 67% of the fiber was unreachable.
- **Freedom audit, full graph, superclass strata** ([results/freedom/summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/freedom/summary.json); [superclass.csv](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/freedom/superclass.csv)):
  - 749 strata, 326 of them with zero cycle dimension, but holding only 5,007 edges.
  - Total cycle dimension 24,001,803, or 0.939 per edge.
  - The 2-core holds 98.63% of edges and 99.25% of mass; 349,928 edges lie outside the core.
  - The U-sign 2-core fraction is lower, at 84.6%.
  - Four strata hold 15.08M of 25.56M edges (59%): E and I `ol_intrinsic -> ol_intrinsic` (4,734,348 and 4,045,189 edges) and E and I `cb_intrinsic -> cb_intrinsic` (3,957,448 and 2,343,167).
- **Lower-bound tightness, which the freedom audit ignores (audit run, browser graph, lb = 3).**
  - Method: residual digraph per stratum, with forward arcs for every edge and backward arcs where w > lb.
  - 2,619,308 edges (24.9%) sit at the lower bound. Of these, 119,076 (4.5%) are exactly frozen.
  - The exact-or-upper-bound movable set is 97.52% of edges and 98.19% of mass, versus a 2-core of 97.88%.
  - 8.9% of node-stratum copies have every edge at the lower bound, so their margins are pinned.
  - The exported 64-sweep draw changed 83.5% of edges. 14.0% of all edges are potentially movable but unchanged; some of that is expected stationary coincidence.
- **The freedom function overstates movability, and says so.** It reports cycle-space dimension and the 2-core as an "upper bound", plus per-stratum slack only ([diagnostics.py:70-109](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)). It does not detect edges pinned by tight node margins, and it does not compute which edges lie on any 4- or 6-cycle, which is the sampler's actual movable set.
- **Mixing on the full graph (16 sweeps, two chains from native)** ([report.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/pilot/superclass/report.json)):

  | Sweeps | Native-to-chain log-corr | Native-to-chain L1 | Chain-to-chain log-corr | Chain-to-chain L1 |
  |---|---|---|---|---|
  | 0.25 | 0.985 | 0.028 | 0.971 | 0.054 |
  | 1 | 0.945 | 0.099 | 0.898 | 0.174 |
  | 4 | 0.823 | 0.283 | 0.720 | 0.419 |
  | 16 | 0.589 | 0.572 | 0.491 | 0.683 |

  - Proposal efficiency: rectangle closure 32,956,430 / 230,072,711 = 14.3%, hexagon closure 8.2%.
  - Accepted moves give about 3.0 edge-updates per edge in 16 sweeps: (15.93M x 4 + 2.01M x 6) / 25.56M.
  - Cost is about 28 s per sweep per chain (334.5 s for sweeps 4 to 16).
- **Browser graph (64 sweeps, one chain).**
  - Log-correlation 0.948, 0.839, 0.642, 0.469 and L1 0.094, 0.252, 0.473, 0.638 at 1, 4, 16 and 64 sweeps.
  - The drop per 4x increase in sweeps is 0.109, 0.197 and 0.173: no plateau.
  - About 16 edge-updates per edge.
  - Source: [summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/summary.json).
- **CX circuit (audit run, continuing from native to 256 sweeps).**

  | Sweeps | Log-corr | L1 | Mean log w | Fraction at lb | Top-1% share |
  |---|---|---|---|---|---|
  | 16 | 0.555 | 0.755 | 1.0967 | 0.3457 | 0.1544 |
  | 64 | 0.516 | 0.810 | 1.1018 | 0.3426 | 0.1541 |
  | 128 | 0.510 | 0.818 | 1.1021 | 0.3428 | 0.1557 |
  | 256 | 0.506 | 0.823 | 1.1017 | 0.3429 | 0.1557 |

  - The saved seed-1 64-sweep draw versus my 256-sweep chain (seed 5000+) gives log-corr 0.529 and L1 0.823, about the same as each draw's distance from native. That fits approximate stationarity on these summaries.
  - CX at 64 sweeps has rectangle closure 41.8% and about 56 edge-updates per edge ([run.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/shuffles/circuit-CX_strength_family_s1/run.json)).
- **What the code tracks.**
  - `perturbation()`: `edges_changed_frac`, `native_mass_on_changed_frac`, `l1_rel` and `log_weight_corr`. All four are distances from native ([diagnostics.py:60-67](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)).
  - The pilot only: `heavy1pct_retention` (native-referenced), move counters, and cross-chain L1 and log-correlation between two chains that both start at native ([03_pilot_nulls.py:21-25, 52-68](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/03_pilot_nulls.py)).
  - The pilot's stated criterion is "chain-to-chain distance near native-to-chain distance" ([03_pilot_nulls.py:3-6](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/03_pilot_nulls.py)).
- **Convergence diagnostics standard.** Rank-normalized split-R-hat and bulk/tail ESS are computed from multiple chains with overdispersed starting points. Rank plots replace trace plots. The classic R-hat fails for heavy tails or unequal chain variances ([Vehtari et al. 2021, Bayesian Analysis 16(2):667-718](https://projecteuclid.org/journals/bayesian-analysis/volume-16/issue-2/Rank-Normalization-Folding-and-Localization--An-Improved-Rˆ-for/10.1214/20-BA1221.full); corrected eq. (3.3) requires overdispersed starts).
- **Theory on heat-bath mixing.** Rapid mixing of the 2x2 heat-bath chain is proven only for a constant number of rows ([Cryan, Dyer, Goldberg, Jerrum, Martin; SIAM J. Comput. 2006](https://cs.au.dk/~gerth/alcom-ft/TR/ALCOMFT-TR-02-19.html)). No guarantee covers large sparse tables with structural zeros.
- **Exact tests without mixing.** Besag and Clifford's parallel construction gives samples exchangeable with the data under the null, and hence exact Monte Carlo tests, with no assumption on mixing time ([Besag & Clifford 1989, Biometrika 76:633-642, as described in Howes, arXiv 2310.04924](https://arxiv.org/pdf/2310.04924)).

### Inferences
- **[critical]** The full-graph and browser draws are not samples from the stated null. They are perturbations of native whose distance depends on chain length. In the full pilot, chain-to-chain distance exceeds native-to-chain distance and is still growing. That is the signature of two random walks diffusing from a common start, not of stationarity.
- **[important]** The pilot's mixing criterion is flawed. "Chain-to-chain distance near native-to-chain distance" assumes native is a typical draw from the null, which is the hypothesis under test. All tracked statistics are native-referenced and every chain starts at native, so no overdispersion check is possible.
  - Fix, part 1: track native-free functionals per stratum and globally. Candidates: mean log w, fraction at lb, top-1% share, max w, per-neuron weight entropy, and for the benchmark the spectral radius of the signed matrix.
  - Fix, part 2: run 4 or more chains, at least half from overdispersed feasible starts. One such start is a long run of a different-target chain; another is the integer-rounded max-entropy (typical) table.
  - Fix, part 3: report rank-normalized R-hat (below 1.01) and bulk/tail ESS per statistic, plus integrated autocorrelation time from thinned traces.
  - Strata are independent, so do all of this per stratum, prioritizing the 4 giant strata that hold 59% of edges.
- **[important]** Mixing is slow mainly because of proposal waste. Only 14% of rectangle and 8% of hexagon proposals close on the large graphs, versus 42% on CX. Fix: make cycle selection closure-aware but still support-only, for example sample d uniformly from N_out(a) ∩ N_out(b) using precomputed sorted adjacency. This keeps symmetry (Q1) and could raise the update rate several-fold. Also run strata in parallel.
  - Reaching CX's update density (about 56 per edge) on the full graph would take about 300 sweeps, roughly 2.3 h per chain at current speed. Whether that is enough must be checked with the diagnostics above, not assumed.
- **[important]** For the benchmark and any p-value, use the Besag-Clifford parallel scheme. Run m steps from native to a hub state x*, then run B independent m-step chains from x*. The kernel is symmetric and so reversible, so the forward chain serves as the backward chain. The resulting test is exact regardless of mixing, which removes the strongest objection to the current `monte_carlo_p_native_better`.
- **The reachability gap is likely second-order.**
  - The browser SCC bound says at most 2.5% of edges are frozen by the lower bound or the 2-core.
  - 8-cycle-only obstructions were rare in small sparse random supports.
  - Uniformity on a communicating class is still a valid conditioning set, because classes partition the fiber.
  - Fix: measure the gap directly instead of assuming it. For each stratum, count 2-core edges that lie on no 4- or 6-cycle; these are frozen for this sampler but not for the fiber. For small strata, compare the rank of the 4/6-move matrix with `cycle_dim`. Optionally add random alternating 8-cycle moves; a support-only choice keeps the kernel symmetric.

### Gaps
- I did not compute, on the full graph, the share of 2-core edges lying on no 4- or 6-cycle. It was too heavy under the audit's constraints (giant strata need large sparse products). This is the key missing number for the reachability gap.
- The stationary value of the full or browser log-correlation is unknown. So is whether CX's plateau reflects true mixing or a metastable plateau, because no overdispersed starts were run.

## Q4. Do the strata/block choices (superclass, CX "family", sign map, M/U, autapses) introduce problems or confounds, and how much of the graph can move?

### Takeaway
At superclass level almost everything can move (about 94% cycle dimension per edge, about 98% of edges in the 2-core, about 97.5% movable after lower-bound pinning on the browser graph), so freedom is not the constraint. The concerns are elsewhere:
- **Sign map.** It is a single, unvaried assumption; the glutamate -> E sensitivity branch is declared but not implemented.
- **Stronger invariants than labelled.** The strata preserve more than the protocol's "strength by sign": out-strength per target superclass and in-strength per (sign, source superclass).
- **CX "family" blocks.** The regex merges and splits types inconsistently and contradicts its own docstring.
- **The browser null is a null of the w>=3 thresholded graph,** not of the connectome.

### Cited Findings
- **The sign map is configured as stated.** E = acetylcholine; I = gaba, glutamate, histamine; M = dopamine, octopamine, serotonin; U = unclear or missing. The config lists "glutamate -> E as a sensitivity branch" only as text ([config/default.json:10-27](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/default.json)). The full graph has 29,296 glutamate and 5,910 histamine neurons, and source-sign totals are E 14.74M edges, I 9.80M, M 0.44M, U 0.59M ([results/graph-manifest.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/graph-manifest.json)).
- **The strata are stronger than "strength by sign".** A stratum = (sign of source, block of source, block of target). Moves inside one stratum keep every neuron's out-strength per target block and its in-strength per (source sign, source block), and the stratum invariants are checked ([graph.py:96-104](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/graph.py); [diagnostics.py:24-29](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)).
- **The benchmark gives M and U sources zero dynamical weight** (`SIGN_VALUE = {"E": 1.0, "I": -1.0, "M": 0.0, "U": 0.0}`), so randomizing those strata cannot affect benchmark dynamics ([bench.py:16](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/bench.py); [config/benchmark.json:5](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/benchmark.json)).
- **Superclass blocks.** 27 blocks include a catch-all `unknown` block. The full graph has 749 strata: 221 have under 10 edges (760 edges in total), and 425 have under 100 edges (8,251 edges). The median stratum has 54 edges (superclass.csv; audit summary).
- **superclass_side blocks** give 2,710 strata, a 2-core of 97.19% and 1,376 zero-dimension strata (summary.json).
- **CX family blocks (audit run).** 2,950 neurons, 439,500 edges, 27 families, 599 strata. 243 strata have zero cycle dimension (1,852 edges). Cycle dimension is 0.878 per edge, and the 2-core holds 97.57% of edges.
- **The family regex merges and splits CX types inconsistently.**
  - `PFNa, PFNd, PFNm_*, PFNp_*, PFNv` and `PFGs` all map to **"PF"** (11 types), while `PFL1-3` map to "PFL" and `PFR_a/b` to "PFR". The code comment claims "PFNa -> PFN" ([networks.py:37, 55-62](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/networks.py)).
  - Other inconsistencies: `LNOa` maps to "LN" but `LNO1/2` to "LNO"; `EPGt` to "EP" but `EPG` to "EPG"; `IbSpsP` to "Ib"; `LPsP` to "L"; `P6-8P9` to "P".
  - "FB" lumps 160 fan-shaped-body tangential types across all layers.
- **The browser null runs on the w>=3 subgraph.** That graph has 10,511,038 edges, against 25,563,197 in the full Traced graph ([site summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/summary.json); [graph-manifest.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/graph-manifest.json)). Its strengths are those of the thresholded graph.
- **Autapses** (101 in the full graph, 54 in the browser graph, 8 in CX) are frozen with stratum -1 and verified unchanged (`frozen_changed` 0 in all reports).

### Inferences
- **[important]** The sign map is a single unvaried assumption. Glutamate -> I covers about 18% of neurons and decides which E/I stratum their weights mix in. Fix: implement the declared glutamate -> E branch as a second config and rerun freedom, pilot and benchmark. Label all results "conditional on consensus-NT sign map v1".
- **[important]** The CX family partition decides both which weights can trade (W-strength) and which partners can swap (rewire). Merging PFN with PFG, and all FB layers into one block, lets mass and partners move between functionally distinct populations, while near-singleton families freeze others.
  - Fix: use the annotation's own type/class hierarchy, or an explicit hand-curated mapping table committed to config. Correct the comment. Add a test listing the expected family per CX type.
  - Report results at two granularities, family and type, as protocol §3 recommends ([protocol:41](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)).
- **[minor]** Label the null as preserving "in-strength per (sign, source superclass) and out-strength per target superclass". That is stronger than the site's "each neuron keeps its total input and output", so readers know which constraint is responsible for any similarity to native.
- **[minor]** The browser null preserves strengths of the w>=3 graph only. 1-2 synapse edges (40.3% of full-graph edges are weight 1) are absent rather than randomized. The site should say so.
- The `unknown` superclass block mixes unannotated neurons of unrelated roles. Its strata are small (a few hundred edges each), so the impact is minor.

### Gaps
- I did not check how the browser simulator (site LIF code) treats M and U signs, so I cannot say whether M/U weight changes affect site behaviour.
- I did not quantify how many CX neurons fall in families of size 1 or 2, where strata are nearly frozen.

## Q5. Is the equal-weight rewiring null correctly implemented, and what are its limits?

### Takeaway
The implementation is correct for what it claims, with no state-dependent proposal bias:
- the proposal is symmetric;
- invalid swaps are rejected rather than resampled;
- no duplicates or autapses are created;
- per-neuron, per-stratum degree and weight multisets are preserved.

It is a much stronger and less reachable null than the protocol's T-block:
- the heaviest connections are mostly frozen, because unique weights cannot swap;
- diagonal strata carry the Roberts-Coolen loop-free swap obstruction;
- there is no spatial or anatomical feasibility constraint, which protocol §3 and §6 require;
- there are no mixing diagnostics.

### Cited Findings
- **Implementation.** `e1` is uniform over live edges and `e2` is uniform in e1's (stratum, weight) group. A swap is rejected if `e1==e2`, `a==c`, `b==d`, `a==d`, `c==b`, or either new pair already exists. The existence dict includes frozen autapses ([nulls.py:170-223](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py)). Swapping keeps each edge's stratum (b and d share a target block) and weight, so group membership is static and the proposal probability 2/(L·|G|) is state-independent and its own inverse.
- **Uniformity carries over to unlabelled graphs (derivation).** Edge sources are fixed, so the number of labellings per unlabelled graph is the product of k_{g,a}! (per-source, per-group counts), which is invariant under the chain. Uniform over labelled states therefore means uniform over unlabelled weighted graphs in the reachable class.
- **Tests and CX output.** The test asserts simplicity, no autapses and per-neuron, per-stratum weight multisets ([tests/test_changes_bench.py:44-55](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/tests/test_changes_bench.py)). The CX rewire output shows `weight_hist_ks` 0.0, all invariant errors 0, and 287,528 edges added and removed of 439,500 ([results/shuffles/circuit-CX_rewire_family_s1/summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/shuffles/circuit-CX_rewire_family_s1/summary.json)). Its move counts are 8,790,000 tried, 59,785 singleton picks and 4,410,714 swapped ([run.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/shuffles/circuit-CX_rewire_family_s1/run.json)).
- **Heavy edges are frozen (audit run, CX family strata).** There are 9,895 (stratum, weight) groups. Singletons, which can never move, are 0.68% of edges but 6.88% of synapse mass.

  | Edges with w >= | Count | In singleton groups | In groups of size <= 3 |
  |---|---|---|---|
  | 20 | 31,637 | 7.1% | 18.4% |
  | 50 | 6,352 | 23.0% | 50.1% |
  | 100 | 1,160 | 51.3% | 90.9% |
  | 200 | 145 | 89.0% | 100% |

  - On the browser graph (superclass strata, hypothetical rewire), singletons are 0.08% of edges and 1.45% of mass. But 51.4% of the 2,975 edges with w >= 300 are singletons, and 80.4% sit in groups of size 3 or less.
- **Roberts-Coolen obstruction.** For directed graphs without self-loops, edge swaps alone can fail to be ergodic and triangle reversals are needed. Selecting uniformly among valid moves and always accepting biases sampling ([Roberts & Coolen 2012, PRE 85:046103](https://doi.org/10.1103/PhysRevE.85.046103); [protocol:94](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)). In CX, 26.7% of edges lie in diagonal strata (source family = target family), where the autapse ban makes this obstruction apply (audit run).
- **The protocol asks for more than this rewire null provides.** T-block should preserve "per-neuron directed degrees by block, anatomy/sign rules; separately matched strengths", plus "an independently specified anatomical feasibility mask or spatial bins" ([protocol:39, 51, 86-88](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)). The code has no spatial or neuropil constraint ([nulls.py:170-223](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/nulls.py)).

### Inferences
- **[important]** The equal-weight rewire is effectively a "rewire the light and medium edges" null. The strongest connections, which carry the most mass and are the most likely to matter, are mostly immovable. A finding that rewired CX performs like native would not show that partner identity of strong connections is unimportant.
  - Fix: decouple topology from weights. Rewire the binary support with degree-preserving swaps within strata (plus triangle reversals in diagonal strata). Then refit weights on the new support with the W-strength sampler to match strengths. Record infeasible supports explicitly, as protocol §6 requires.
  - Alternatively, coarsen weight classes for swapping (for example, log-binned weights) and report the induced strength error.
- **[important]** Without a feasibility mask, swaps can connect neurons whose arbors never overlap. That confounds "precise partner identity" with "anatomically possible partners". Fix: restrict target swaps to targets sharing the source's synapse neuropil (ROI) or spatial bin, using the annotation or synapse-ROI tables.
- **[minor]** There are no mixing diagnostics for rewire. Add per-sweep traces of reciprocity, triangle counts and fraction of native edges retained, with multiple chains.

### Gaps
- I did not test reachability of the rewire chain on small enumerable graphs.
- I did not run rewire on the full or browser graphs, so the full-scale frozen fraction is a projection from the group-size analysis.

## Q6. Do the invariant checks test what they claim, and what checks are missing?

### Takeaway
The checks that exist are correct and all report 0 error for W-strength and rewire. They are partly tautological for fixed-support nulls, and they miss several invariants that matter for the other nulls or for silent failure modes: support identity, per-stratum weight multisets for W-histogram, duplicate pairs and per-stratum degrees after rewiring, the sampler's own movable set, and native-free stationarity statistics.

### Cited Findings
- **`check_invariants`** reports minimum weight and lower-bound pass, frozen-edges-changed count, out/in strength keyed by source sign and by stratum, and sign-resolved block budgets ([diagnostics.py:19-35](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)). Two limits:
  - `out_strength_by_sign` is identical to total out-strength, because each source has one sign.
  - It takes src and dst from native, so it cannot detect a support change.
- **W-histogram multiset.** No pipeline check confirms the per-stratum multiset is preserved; only the unit test does ([tests/test_nulls.py:108-116](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/tests/test_nulls.py)). The pipeline reports `block_budget_max_err` 0.0, which multiset preservation implies but which does not imply it ([report.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/pilot/superclass/report.json)).
- **`change_report` invariants** check max out-strength, max in-strength by sign, block budget, and total in/out degree ([changes.py:100-104](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/changes.py)). Three gaps:
  - `_align` places weights by assignment (`a[np.searchsorted(keys, k0)] = w0`), so duplicate (pre, post) pairs in a null would collapse silently instead of raising ([changes.py:17-25](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/changes.py)).
  - Per-stratum degree and the absence of new autapses are not checked.
  - `edges_changed_frac_of_native` exceeds 1 for rewiring (1.47 on CX), because added, removed and reweighted pairs are all divided by the native edge count ([CX rewire summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/results/shuffles/circuit-CX_rewire_family_s1/summary.json)).
- **`freedom()`** reports cycle dimension, 2-core and per-stratum slack ([diagnostics.py:70-109](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/diagnostics.py)). On the browser graph it misses the 119,076 lower-bound edges that tight node margins freeze exactly (Q3).
- **`load_graph` validates its inputs:** endpoints inside the Traced cohort, weights >= 1, and every NT label has a declared sign ([graph.py:62-78](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/src/mcns_nulls/graph.py)).

### Inferences
- **[important]** Add an `assert_null(kind, ...)` that every script and the benchmark call before using a draw. It should check:
  - (i) support identity for weight nulls, as equal sorted (src, dst) keys;
  - (ii) the per-stratum weight multiset for histogram;
  - (iii) no duplicate pairs and no new autapses for rewire, plus per-neuron, per-stratum in/out degree and weight multisets, as the unit test does;
  - (iv) node sign arrays unchanged;
  - (v) weights within the dtype range before export.
- **[minor]** Make `_align` raise on duplicate keys. Rename `edges_changed_frac_of_native` or split it into reweighted, added and removed fractions.
- **[important]** Extend `freedom()` with the residual-digraph SCC test (exact for lower-bound edges) and with a "lies on some 4- or 6-cycle" count, so the audit reports what this sampler can move rather than what the fiber can.

### Gaps
- None beyond those listed; all check code was read in full.

## Q7. Does the website or benchmark pipeline use nulls in ways that overstate what they show?

### Takeaway
Yes, in three ways:
- **The website shows single, unmixed draws as "the shuffled brain".** It uses one seed and 64 sweeps, with log-correlation still falling. It also implies the whole connectome was shuffled, when only the w>=3 graph was.
- **The benchmark computes a Monte Carlo p-value that cannot reach 0.05** with 10 draws, and it is not exact for MCMC draws started at native, though CX draws look roughly stationary.
- **Benchmark nulls run at a different dynamical operating point than native** (spectral radius 0.76 versus 0.90), so a performance gap is not attributable to weight allocation alone.

### Cited Findings
- **The site serves exactly one strength draw and one histogram draw.** They are `strength.u16` and `histogram.u16`, from seed 7 and 64 sweeps, with log-correlation 0.469 still falling ([04_export_browser_nulls.py:47-78](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/04_export_browser_nulls.py); [summary.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/summary.json)).
- **Behaviour comparisons are single runs.** `actions.json` holds one run per scene per condition (4 scenes x native/strength/histogram, `seed` 7, `secs` 4). The page says the fly ran "with each brain, using the same starting point and the same random noise" ([site/public/data/nulls/actions.json](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/public/data/nulls/actions.json); [site/neurons.html:20](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/neurons.html)).
- **Landing-page copy.** It says "the complete wiring map ... 165,122 neurons. ... Press Shuffle to randomly move synapses between connections that already exist" ([site/index.html:20](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/index.html)). The shuffled graph is the w>=3 subgraph, 41% of full-graph edges. The "Gentle shuffle" option ("Each neuron keeps its total input and output", [index.html:32](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/index.html); [charts.js:4](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/src/nulls/charts.js)) changed 83.5% of edges and moved 63.8% of synapse mass (L1).
- **The benchmark p-value** is `p = (1 + #(d >= 0)) / (n + 1)`, labelled `monte_carlo_p_native_better` ([06_benchmark.py:146-155](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/06_benchmark.py)), with `n_null_draws` 10 ([config/benchmark.json:73](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/benchmark.json)). The minimum attainable p is 1/11 = 0.091. The protocol warns that this formula "does not make an annealing-generated or poorly mixed ensemble an exact randomization test" ([protocol:115-121](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)).
- **Each benchmark draw is an independent chain started at native.** Seeds are `null_seed_base + draw`, with 64 sweeps for strength and 20 for rewire ([06_benchmark.py:68-81](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/scripts/06_benchmark.py); [benchmark.json:56-72](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/benchmark.json)).
- **cx-pilot results so far** (in progress; `results/benchmark/cx-pilot/networks/*.json`):

  | Condition | Log-corr with native | Scaled spectral radius | DMS AUC | PDM AUC |
  |---|---|---|---|---|
  | Native | n/a | 0.90 (by construction) | 0.499 | 0.641 |
  | Memoryless | n/a | n/a | 0.500 | n/a |
  | Strength (9 draws) | 0.513-0.515 | 0.76-0.77 | 0.496-0.499 | 0.639-0.651 |
  | Histogram (8 draws) | 0.203-0.207 | 0.48-0.52 | at chance | 0.664-0.682 |
  | Rewire (8 draws) | 0.694-0.698 | 0.67-0.68 | at chance | 0.637-0.656 |
  | Reservoir (8 draws) | n/a | n/a | at chance | 0.766-0.771 |

  - DMS is at chance for every condition: DMS AUC 0.496-0.504 across conditions.
  - Gain rule: `gain = native_spectral_radius / rho(W_native)` ([benchmark.json:14-15](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/config/benchmark.json)).
- **Exact tests from MCMC.** Besag and Clifford's parallel construction gives exchangeable draws without mixing assumptions ([Howes, arXiv 2310.04924](https://arxiv.org/pdf/2310.04924)).
- **The protocol on dynamics.** "Equal E/I weight budgets do not imply equal dynamical balance". Gain calibration "answers a different question and should be labeled accordingly" ([protocol:127](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/male_cns_randomization_protocol.md)).

### Inferences
- **[important]** Site: present the draws as "one illustrative perturbation (64 sweeps, not a converged random sample) of the w>=3 graph". Show the trace (already in summary.json) and the movable fraction. For behavioural claims, run several null draws and several noise seeds per condition and show the spread. One native-versus-one-null run with shared noise cannot separate "shuffling matters" from draw-to-draw or noise variability.
- **[important]** Benchmark, three changes:
  - (i) raise `n_null_draws` to at least 19 (minimum p 0.05) or 99, and generate them with the Besag-Clifford parallel scheme so p is exact;
  - (ii) keep per-draw native-free stationarity statistics in the network JSON;
  - (iii) report results both at native gain and with per-network gain normalized to the same spectral radius, labelled as different questions.

  With nulls at rho 0.76 versus native 0.90, any PDM difference is confounded by operating point. Histogram nulls (rho about 0.5) currently beat native on PDM (0.66-0.68 versus 0.64).
- **[minor]** DMS, the primary task, is at chance for native, so it cannot discriminate conditions. Null-versus-native statements on DMS are uninformative until native exceeds chance; this is a benchmark-design note.
- The CX strength draws at 64 sweeps look approximately stationary on summary statistics (Q3). For the CX benchmark the mixing objection is weaker than for the website and full-graph pilot, but it is still unverified without overdispersed multi-chain diagnostics.

### Gaps
- The cx-pilot benchmark was still running during the audit (strength through draw 8, others through draw 7). Final numbers may differ.
- I did not inspect site/src/data.js or the LIF model's treatment of null weights beyond confirming that it loads the .u16 vector aligned to the CSR and checks its length ([site/src/data.js:26-47](file:///Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/site/src/data.js)).

### Prioritized fix list (what must change for the randomization to be defensible)
1. **[critical] Convergence before inference** (full and browser graphs). Use native-free statistics, 4 or more chains with overdispersed starts, rank-normalized R-hat and ESS per stratum, and a closure-aware support-only proposal to raise efficiency. Until then, call these draws "perturbations", not "samples from the null".
2. **[important] Exact tests regardless of mixing.** Use the Besag-Clifford parallel scheme in `06_benchmark.py`, with at least 19 or 99 draws.
3. **[important] Declare the target** (uniform on lattice points) and add one alternative-target sensitivity branch: hypergeometric heat-bath delta, or canonical maximum entropy with i.i.d. draws.
4. **[important] Measure the sampler-specific movable set:** edges on no 4- or 6-cycle, and lower-bound-pinned edges via the residual SCC. Optionally add random 8-cycle moves.
5. **[important] Fix CX family blocks** (PFN versus PFG merge, the comment, odd singletons) through an explicit mapping table. Run the glutamate -> E sign branch.
6. **[important] Rebuild the rewire null** as binary degree-preserving swaps within strata, plus triangle reversals, plus a spatial or neuropil feasibility mask, followed by a W-strength refit. Do not use equal-weight swaps that freeze the heaviest edges.
7. **[important] Add a central `assert_null`** (support identity, histogram multisets, rewire duplicates and per-stratum degrees, sign arrays, dtype range). Add the uint16 guard in `shuffle.py`.
8. **[important] Benchmark operating point.** Report per-network gain-normalized results alongside native-gain results.
9. **[important] Site copy:** say "single illustrative draw of the w>=3 graph", show the trace, and use multiple draws and seeds for behaviour.
