// All prose for methods.html. Method claims follow .conn-agents/tasks/shuffle-methods-plan.md section 1 as
// corrected by shuffle-methods-plan-v2.md; patch them here only. Numbers that come from data are passed in as
// arguments, never typed in. Caveats are NOT here: they come from methods.json `caveats[]` (exporter-measured).

const an = (n) => (/^(8|11|18)$/.test(String(n)) ? 'an' : 'a');   // "an 8-cycle", "a 6-cycle"

export const T = {
  title: 'Shuffle methods, explained',
  lead: (nNodes) => `A shuffle is defined by what it keeps. Each of the 11 methods on this page holds some properties of the
    connectome fixed exactly, keeps a few only roughly, and leaves everything else unconstrained. Here every method
    runs on a ${nNodes ? `${nNodes}-neuron` : 'small'} toy brain: you can watch the moves it makes, and over many draws the page checks that it keeps
    what it claims. Why these properties matter, and what each null can and cannot test, is on
    <a href="surrogates.html">How to shuffle a connectome</a>.`,

  fixtureWarn: 'This page is showing a hand-written test fixture, not exporter output. Its numbers are placeholders.',
  loadFail: (what, msg) => `Could not load ${what} (${msg}).`,
  provenance: (g) => `Toy results: <code>${g.script}</code>, seed ${g.seed}, ${g.n_draws} draws per method,
    ${g.sweeps} MCMC sweeps, ${g.rewire_sweeps} rewiring sweeps (numpy ${g.numpy}, numba ${g.numba}). Every toy number
    comes from the real Python samplers; this page only animates and tabulates them.`,

  // ---------------------------------------------------------------- toy brain
  toyH: 'The toy brain',
  toyIntro: (t) => `${t.nNodes} neurons${t.perSide ? `, ${t.perSide} per hemisphere, mirrored left (L) and right (R)` : ''}.
    Cell types ${t.types.join(', ')}; node colour marks the superclass (${t.superclasses.join(', ')}). There are
    ${t.nEdges} connections: ${t.nEff} are <b>effective</b> (w ≥ 6, the model's gate) and ${t.nSub} carry 3–5 synapses
    (dashed), which the model ignores. Gate and lower bounds are the real ones (3 and 6).`,
  toyFeatures: [
    'A1, A2 → B1, B2, G is complete on each side (2 × 3), so there are many 4-cycles.',
    'Each side has a second sensory type S (S→B1, S→G, and S→B2 with 4 synapses). That makes E sensory→central the one stratum with at least two source types and two target types, so a cycle such as +A1→B1, −S→B1, +S→G, −A1→G changes cell-type-pair totals: the superclass shuffles and the rewires change them, while the type-pair shuffle cannot (see Caveats). The 4-synapse S→B2 edge also gives the gentle shuffle (lower bound 3) a sub-threshold edge it can move.',
    'B1, B2 → D1, D2 is complete on each side, so every MCMC method, including the motif one, has moves. The central block also holds 6-cycles, for example through B1L, B1R, B2R, B2L and GL.',
    'Mutual pairs (B1↔B2, B1↔G, B2↔G, B1↔D1 on each side, and B1L↔B1R) and many feed-forward triangles.',
    'Tied weights (several 12s, 6s, 14s, 7s, 8s, 9s) give the rewiring methods equal-weight pairs to swap.',
    'An inert cross-midline edge A1L→B1R (3–5 synapses) sits in a populated stratum. The harsh shuffle can trade it for an effective weight, and a rewire can land an effective edge on the same pair (a collision, see Caveats).',
    'Left and right differ a little (A→G, G→B, B1→D1), which gives the homologue σ of the variability method something to measure.',
    'Some edges never change in practice: the autapse D2L→D2L, D1→B1 (a stratum with no cycle) and most 3–5-synapse edges.',
  ],
  toyCensus: (c, f) => `Native census, as the code counts it: ${c.effective_edges} effective edges,
    ${c.mutual_dyads} mutual pairs, ${c.ff_triangles} feed-forward closures a→k→b${c.ff_triangles_distinct != null
    ? ` (${c.ff_triangles_distinct} on three distinct neurons; the rest run through the autapse, which the census
    code counts as a closure)` : ''}. Reciprocal edges carry ${f(c.mean_w_reciprocal)} synapses on average, one-way
    edges ${f(c.mean_w_nonreciprocal)}; the code flags the autapse as reciprocal, so it is in the first group.`,
  toyModes: {
    none: ['Plain', 'Edge width = synapse count. Blue edges with a bar end come from the inhibitory neuron G.'],
    mutual: ['Mutual pairs', 'Highlighted: edges the code flags as reciprocal (the reverse edge is also effective). The autapse is flagged too.'],
    triangles: ['Triangles', 'Label = number of feed-forward closures a→k→b each edge has, as the code counts them; brighter = more.'],
    tied: ['Tied weights', 'Edges sharing a weight with another effective edge of the same stratum, one colour per (stratum, weight) group. Only these can be swapped by the rewiring methods.'],
    super: ['Strata: superclass', 'One colour per (source sign, superclass → superclass) stratum: the strata of strength, histogram, strength6 and the rewires.'],
    type: ['Strata: cell type', 'One colour per (sign, pre type, post type) group: the strata of typepair, typemean and variability.'],
    motif: ['Strata: motif class', 'One colour per superclass block × motif class (reciprocal or one-way × triangle bin): the strata of motif.'],
  },
  legend: {
    sensory: 'sensory', central: 'central', motor: 'motor',
    exc: 'circle = excitatory', inh: 'diamond = inhibitory',
    sub: 'dashed = below 6 synapses (inert in the model)', auto: 'loop = autapse', frozen: 'grey = in no stratum of this scheme',
  },

  // ---------------------------------------------------------------- primer
  movesH: 'Three kinds of move',
  movesIntro: 'Every method is built from one of three moves. Each diagram uses a real move from the exported toy results.',
  moves: {
    oneshot: {
      title: 'Permute or recompute in place',
      tag: 'one shot',
      steps: [
        'Pick the group the method works in, here one stratum.',
        'Pool the weights of that group.',
        'Deal them back at random, or replace them by a recomputed value. The wiring does not change.',
      ],
      foot: '<code>histogram</code>, <code>global</code>, <code>binary</code>, <code>typemean</code> and <code>variability</code>. One draw is one independent shot.',
      pooled: (ws) => `pooled: ${ws.join(', ')}`,
      partial: '(the whole stratum, both hemispheres; the left half is drawn)',
    },
    cycle: {
      title: 'Alternating cycle, +δ / −δ',
      tag: 'chain',
      steps: [
        'Walk a closed cycle that alternates forward and backward along existing connections of one stratum.',
        'Add δ to every forward edge and take δ from every backward edge. Each neuron on the cycle gains δ on one edge and loses δ on another, so its totals stay put.',
        'δ is drawn uniformly from the range that keeps every weight at or above the lower bound. Repeat many times.',
      ],
      foot: '<code>strength</code>, <code>strength6</code>, <code>typepair</code> and <code>motif</code>. They differ only in the strata and the lower bound.',
      range: (lo, hi, d) => `δ ∈ [${lo}, ${hi}], drew ${d}`,
    },
    swap: {
      title: 'Target swap, a→b, c→d ⇒ a→d, c→b',
      tag: 'chain',
      steps: [
        'Pick two connections with the same weight in the same stratum.',
        'Swap their targets. The weights travel with the connections, so every neuron keeps its degree and its weights.',
        'Reject the swap if it would duplicate a connection or create an autapse (and, for rewirerecip, if it would create a mutual pair). Repeat.',
      ],
      foot: '<code>rewire</code> and <code>rewirerecip</code>.',
    },
    missing: 'No example of this move in the data.',
  },

  // ---------------------------------------------------------------- method cards
  methodsH: 'The 11 methods',
  methodsIntro: `One card per method. For chain methods, step through a recorded run of the real sampler: consecutive
    single proposals from native, accepted and rejected. For one-shot methods, drag the dose slider between native and a
    draw. Grey edges did not change in any of the exported draws (that is an observation, not a proof that they
    cannot move).`,
  families: {
    original: 'Original (sampled before the w≥6 fix)',
    weights: 'Reshuffle the weights',
    wiring: 'Rewire the connections',
  },
  listH: { exact: 'Keeps exactly', approx: 'Keeps approximately', unconstrained: 'Not constrained' },
  methods: {
    strength: {
      rule: 'Move synapses around closed alternating cycles of existing connections (+δ, −δ, …) inside one (sign, superclass → superclass) stratum, never below 3 synapses.',
      exact: [
        'Which connections exist at w ≥ 3; no weight drops below 3',
        'Every neuron’s total input and output per stratum over all w ≥ 3 edges, hence per sign',
        'Stratum totals and the total number of synapses',
        'Frozen edges (the autapse)',
      ],
      approx: [],
      unconstrained: [
        'Which edges are effective (w ≥ 6), and the effective strengths: synapses can cross the gate at 6. On the real brain the effective in-strength changes by a median of 3.9% (90th percentile 12%).',
        'The weight list', 'Which partner gets the synapses', 'Cell-type-pair totals', 'Motif-class totals',
      ],
    },
    histogram: {
      rule: 'Permute the weights among the connections of each (sign, superclass → superclass) stratum, all at once.',
      exact: [
        'Which connections exist at w ≥ 3',
        'The sorted weights of every stratum, hence stratum totals, the global weight list, total synapses and the number of effective edges per stratum',
        'Frozen edges (the autapse)',
      ],
      approx: [],
      unconstrained: [
        'Which edges are effective: a 3–5-synapse weight can trade places with an effective one, so the effective wiring, mutual pairs and triangles can change',
        'Every neuron’s input and output strength',
        'Cell-type-pair totals',
      ],
    },
    global: {
      rule: 'One random permutation of all effective weights over all effective connections (the Shiu et al. 2024 control).',
      exact: ['The effective wiring, hence degrees, mutual pairs and triangles', 'The global weight list and total synapses', 'The 3–5-synapse edges'],
      approx: [],
      unconstrained: ['Weight lists and totals per stratum', 'Neuron strengths', 'Which sign’s synapses go where', 'Cell-type-pair totals', 'The coupling between weight and motif'],
    },
    binary: {
      rule: 'Give every effective connection the same weight, max(6, round(mean)). Deterministic: there is one outcome.',
      exact: ['The effective wiring, hence degrees, mutual pairs and triangles', 'The 3–5-synapse edges'],
      approx: ['Total synapses, up to the rounding of the mean'],
      unconstrained: ['The weight list', 'Strengths: each becomes degree × the constant', 'Stratum and cell-type-pair totals'],
    },
    typemean: {
      rule: 'Replace each effective weight by the mean of its (sign, pre type, post type) group, rounded so that the group total is kept; weights within a group differ by at most 1.',
      exact: [
        'The effective wiring',
        'Every cell-type-pair total and the total number of synapses',
        'Superclass-block totals, because on the toy every type sits inside one superclass',
      ],
      approx: [],
      unconstrained: ['Neuron strengths', 'The weight list', 'Differences between connections of the same type pair'],
      note: 'The only randomness is which connections receive the +1 left over from rounding.',
    },
    variability: {
      rule: 'Multiply all effective weights of a cell-type pair by one shared lognormal factor with mean one, and round. σ is measured from how much left and right homologous type pairs disagree.',
      exact: ['Edges that started below 6 are untouched', 'Every effective edge stays at 1 synapse or more'],
      approx: [
        'The split of a group’s synapses among its connections (one factor per group, up to rounding)',
        'Type-pair, block and motif-class totals, neuron strengths, total synapses and the reciprocal / one-way mean weights: jittered by the factor. There is no fixed error bound; the checks report the size.',
      ],
      unconstrained: [
        'Which edges exist at w ≥ 3 and at w ≥ 6: a weight can be scaled down below either threshold',
        'The weight list',
      ],
      note: (p) => (p && p.sigma != null
        ? `On the toy, σ = ${p.sigma.toFixed(3)} (log units) from ${p.homologue_pairs ?? '?'} type pairs at min_syn = ${p.min_syn ?? '?'}; at the default min_syn = 50 a graph this small has no usable pairs.`
        : 'σ comes from left/right homologue disagreement.'),
    },
    strength6: {
      rule: 'The gentle-shuffle chain on the effective graph: only edges ≥ 6 move, the lower bound is 6, strata are (sign, superclass → superclass).',
      exact: [
        'The effective wiring; no effective edge drops below 6',
        'Every neuron’s effective in- and out-strength per stratum and sign',
        'Stratum totals and total synapses',
        'Degrees, mutual pairs and triangles (the wiring does not change)',
      ],
      approx: [],
      unconstrained: ['The weight list', 'Cell-type-pair totals', 'Motif-class totals'],
    },
    typepair: {
      rule: 'The same chain with strata (sign, pre type, post type): a cycle may only use connections of one cell-type pair.',
      exact: ['Everything strength6 keeps', 'Every cell-type-pair total'],
      approx: [],
      unconstrained: ['The weight list', 'How a type pair’s synapses are split among individual neurons', 'Motif-class totals'],
      note: 'A type pair with a single connection cannot move.',
    },
    motif: {
      rule: 'The same chain with strata superclass block × motif class (reciprocal or one-way × number of triangles the edge closes: 0, 1–4, 5–24, 25+).',
      exact: [
        'Everything strength6 keeps',
        'Synapse totals per motif class in each block. The classes are computed once on the native graph and stay valid because the wiring never changes.',
        'Hence the mean weight on reciprocal edges and on one-way edges',
      ],
      approx: [],
      unconstrained: ['The weight list', 'Cell-type-pair totals'],
      note: 'Finer strata mean fewer cycles: a cycle that mixes reciprocal and one-way edges, or edges of different triangle bins, cannot move here but can under strength6.',
    },
    rewire: {
      rule: 'Pick two effective connections a→b and c→d with the same stratum and the same weight and swap their targets: a→d, c→b. Reject the swap if it would duplicate an effective connection or create an autapse.',
      exact: [
        'Each connection keeps its source and its weight',
        'Every neuron’s in- and out-degree and its in and out weight lists per stratum, hence strengths by sign, stratum totals and the global weight list',
        'No duplicate effective connections, no new autapse',
      ],
      approx: [],
      unconstrained: ['Who connects to whom', 'Cell-type-pair totals', 'Mutual pairs', 'Triangles'],
      note: 'Whether every rewiring can be reached from native has not been established.',
    },
    rewirerecip: {
      rule: 'As rewire, but only one-way connections are candidates, and a swap that would create a new mutual pair is rejected.',
      exact: ['Everything rewire keeps', 'The number of mutual pairs: reciprocal connections never move', 'Hence the mean weight on reciprocal edges and on one-way edges'],
      approx: [],
      unconstrained: ['Partners of one-way connections', 'Cell-type-pair totals', 'Triangles'],
    },
  },
  card: {
    scope: { w3: 'acts on every edge with w ≥ 3', w6: 'acts on effective edges (w ≥ 6); 3–5-synapse edges stay fixed' },
    strata: { super: 'strata: sign × superclass → superclass', type: 'strata: sign × pre type × post type', motif: 'strata: superclass block × motif class' },
    lower: (l) => `lower bound ${l}`,
    graphNote: 'Edge width = synapses. Dashed = below 6. Grey = unchanged in all exported draws.',
    checklistH: (n) => `Checks on the toy (${n} draws)`,
    checklistCols: ['property', 'claim', 'measured', ''],
    censusH: 'Motif census on the toy',
    censusCols: ['', 'native', 'draws: mean [min–max]'],
    censusNote: 'Counts as the census code defines them: closures include the autapse, and the autapse is flagged reciprocal.',
    realH: 'Same checks on the real brain',
    realSize: (n, e, eff) => `MaleCNS: ${n} neurons; ${e} edges (w ≥ 3); ${eff} effective (w ≥ 6).`,
    realFile: (f, k) => `From <code>data/nulls/${f}</code>, key <code>${k}</code>: one exported draw on the full graph.`,
    collisions: (c) => `Collisions with inert 3–5-synapse edges: ${c.draws_with}/${c.total} draws${c.max_per_draw != null ? ` (at most ${c.max_per_draw} per draw)` : ''}. See Caveats.`,
    demos: 'Also measured on the toy',
    realArtefact: 'Not shown: the worst type-pair and motif-class total changes, which surrogates.json reports as 0 for the wiring methods by an artefact (see Caveats).',
  },
  census: {
    mutual_dyads: 'Mutual pairs', mutual_dyads_distinct: 'Mutual pairs, distinct neurons', ff_triangles: 'Feed-forward closures', ff_triangles_distinct: 'Triangles on 3 distinct neurons',
    mean_w_reciprocal: 'Mean weight, reciprocal', mean_w_nonreciprocal: 'Mean weight, one-way',
    effective_edges: 'Effective edges', edges_changed_frac: 'Edges changed',
  },

  // ---------------------------------------------------------------- players
  ui: {
    play: 'Play', pause: 'Pause', step: 'Step', next: 'Next accepted', reset: 'Reset',
    reshuffle: (i, n, seed) => `Reshuffle (draw ${i + 1} of ${n}, seed ${seed})`,
    reshuffleFirst: 'Show a full draw',
    deterministic: 'deterministic: one outcome',
    alpha: (a) => `dose α = ${a.toFixed(2)}: weights = (1−α)·native + α·null`,
    rejectedH: 'Proposals that fail',
    rejectedNote: 'Built from every pair (or cycle) available at native. "Never proposed" pairs are excluded before sampling; "proposed, then rejected" ones are drawn and refused.',
    stage: { excluded: 'never proposed', rejected: 'proposed, then rejected' },
    traceLabel: (n, acc) => `Recorded run: ${n} consecutive proposals from native, ${acc} accepted. Filled = accepted, hollow = rejected; click a mark to jump there.`,
    stepOf: (i, n) => `Step ${i} of ${n}`,
    atNative: 'At native. Press Step or Play to replay the recorded run.',
    atEnd: 'End of the recorded run.',
    drawShown: (i, seed, changed, total, what) => `Showing draw ${i + 1} (seed ${seed}): ${changed} of ${total} edges ${what} native.`,
    collisionStep: (pairs) => `It lands on a pair that already has an inert 3–5-synapse edge (${pairs}): a collision, see Caveats.`,
    collisions: (n) => ` In this draw ${n} effective edge${n === 1 ? '' : 's'} landed on a pair that already has an inert 3–5-synapse edge (drawn side by side).`,
    oneshotShown: (i, seed, a, changed, total) => `Draw ${i + 1} (seed ${seed}) at α = ${a.toFixed(2)}: ${changed} of ${total} edges differ from native.`,
    strip: { raw: 'Strength per neuron, all w ≥ 3 edges', eff: 'Strength per neuron, effective edges (w ≥ 6)' },
    stripNote: { fixed: 'out ↑ / in ↓ per neuron. These bars must not move.', drift: 'out ↑ / in ↓ per neuron. These may move: synapses cross the gate at 6.' },
    stripChanged: (list) => `changed from native: ${list}`,
    stripSame: 'all equal to native',
    longCycle: (n) => `Show ${an(n)} ${n}-cycle move (from native)`,
    longCycleHead: 'A longer cycle, recorded from native: ',
    coverage: (c) => `Coverage, from native: ${c.proposals.toLocaleString()} single proposals, ${c.accepted.toLocaleString()} accepted; ${c.observed} of ${c.valid} distinct valid moves seen${
      c.by_length ? ` (${c.by_length.filter((r) => r.valid).map((r) => `${r.edges}-edge cycles ${r.observed}/${r.valid}`).join(', ')})` : ''}${
      c.valid_with_collision ? `; ${c.valid_with_collision} valid swaps would collide with an inert edge` : ''}${
      c.valid_creating_mutual ? `; ${c.valid_creating_mutual} valid swaps would create a mutual pair` : ''}. Reported, not required.`,
  },
  outcomes: {
    moved: (k, lo, hi, d) => `${an(2 * k)} ${2 * k}-cycle closed; feasible δ ∈ [${lo}, ${hi}], drew δ = ${d}.`,
    not_closed: (k) => `the alternating walk (aiming for ${an(2 * k)} ${2 * k}-cycle) did not close, so nothing moves.`,
    delta_zero: (k) => `${an(2 * k)} ${2 * k}-cycle closed, but δ = 0 was drawn, so nothing moves.`,
    frozen_pick: () => 'the first edge picked is frozen (an autapse or outside the moving set), so nothing moves.',
    swapped: (a, b) => `swap accepted: ${a}; ${b}.`,
    rejected: (why) => `swap rejected${why ? `: ${why}` : ''}, so nothing moves.`,
  },
  reasons: {
    duplicate: 'Would duplicate', shared_endpoint: 'Shared neuron', autapse: 'Would create an autapse',
    different_group: 'Different weight or stratum', creates_mutual: 'Would create a mutual pair',
    reciprocal_edge: 'Edge is reciprocal', lower_bound: 'δ range is [0, 0]', group_singleton: 'No equal-weight partner',
  },

  // ---------------------------------------------------------------- matrix
  matrixH: 'What each method keeps, measured',
  matrixIntro: (n) => `Rows are methods, columns are properties. Every cell is measured on the toy over ${n} draws and
    compared with the claim on the method card. A cell outlined in red is a disagreement between claim and measurement.
    Click a row to open its card.`,
  matrixKey: (n) => [
    [`✓ ${n}/${n}`, 'kept exactly (claimed exact): draws where it held'],
    ['≈ 0.4 syn', 'kept approximately: median error over the draws'],
    [`≠ 183/${n}`, 'not constrained: draws where it changed'],
    [`○ 0/${n}`, 'not constrained, but unchanged on this toy (not guaranteed)'],
    ['blank', 'true by construction, not informative'],
  ],
  invShort: {
    support_eff: 'Effective wiring', multiset_global: 'Weight list, all', multiset_stratum: 'Weight list per stratum',
    total_mass: 'Total synapses', block_total: 'Block totals', typepair_total: 'Type-pair totals',
    motif_class_total: 'Motif-class totals', out_strength_raw: 'Out-strength w≥3', in_strength_raw: 'In-strength w≥3',
    out_strength_eff: 'Out-strength w≥6', in_strength_eff: 'In-strength w≥6', degree_eff: 'Degrees',
    node_weight_multiset: 'Per-neuron weights', mutual_dyads: 'Mutual pairs', ff_triangles: 'Triangles',
    recip_weight_means: 'Mean w two-way / one-way', subthreshold_fixed: '3–5 edges fixed', frozen_fixed: 'Frozen fixed',
  },
  claimWord: { exact: 'exact', approx: 'approximate', unconstrained: 'not constrained', na: 'n/a' },
  verdict: {
    exact: (p, t) => `held exactly in ${p}/${t} draws`,
    unconstrained: (k, t) => `changed in ${k}/${t} draws`,
    undemonstrated: (t) => `unchanged in all ${t} draws on this toy (not guaranteed)`,
    approx: (err, p, t) => `median error ${err}${p != null ? `; exact in ${p}/${t}` : ''}`,
    disagree: 'claim and measurement disagree',
  },

  // ---------------------------------------------------------------- distributions
  distH: 'Does the sampler hit the right distribution?',
  distIntro: `A chain can keep every invariant and still sample the wrong distribution. On tables small enough to list
    every feasible state, visit counts can be set against the target. These charts are a <b>visual check</b>, not a
    proof.`,
  distTests: `The exact tests are in <code>tests/test_nulls.py</code>. They enumerate every feasible state of a 2 × 3 table by brute force,
    assert that the chain visits exactly that set and that χ² against the uniform and the hypergeometric target stays
    below the 0.999 quantile; that supports whose only cycles have length 6, 8 or 10 are fully reachable; that a
    rectangle split across two strata never moves; and that every strength invariant holds exactly on a 120-neuron
    random graph while 4-, 6- and 8-cycles all fire.`,
  dist: {
    toy_block: (x) => `The left A→B block under typepair (4 edges, its own component): ${x.states.length} feasible states, ${x.n.toLocaleString()} draws, against the uniform target.`,
    table_2x3: (x) => `A 2 × 3 table with every cell present: ${x.states.length} feasible states, ${x.n.toLocaleString()} draws, uniform target.`,
    table_2x3_hyper: (x) => `Same table, hypergeometric target (∝ ∏ 1/(w − l)!, the exact-test reference), ${x.n.toLocaleString()} draws: observed bars against the expected ones.`,
    hexagon: (h) => `A support whose only cycle is a hexagon (no 4-cycle exists): ${h.states_visited} of ${h.states_enumerated} enumerated states visited, ${h.c6_moved} accepted 6-cycle moves.`,
    chi: (c, df, crit) => `χ² = ${c.toFixed(2)}, df = ${df}; the 0.999 critical value is ${crit} (${c < crit ? 'below it' : 'above it'}).`,
    gateNote: 'illustrative, not a gate',
    axis: 'draws', state: 'state', expected: 'expected', uniform: 'uniform',
  },

  // ---------------------------------------------------------------- how draws are used
  drawsH: 'How draws are used',
  drawsText: [
    `<b>Why the chains are valid.</b> The cycle proposal looks only at the wiring, never at the weights, and δ is drawn
     on a line of feasible weightings that is the same from every point on it. So the kernel is reversible with respect
     to the uniform target. Both rewires propose edge pairs independently of the current wiring and reject invalid
     swaps rather than resampling them, so their kernel is symmetric.`,
    `<b>Besag–Clifford hub.</b> For inference, one run from native gives a <i>hub</i>; every null is an independent run
     from the hub. Native and the nulls are then exchangeable under the null hypothesis, so
     p = (1 + #{T<sub>null</sub> ≥ T<sub>native</sub>}) / (B + 1) is exact however slowly the chain mixes; poor mixing
     costs power, not validity. The weight files used by the simulation pages are single runs from native.`,
    `<b>Dose.</b> A null can be applied partially: U<sub>α</sub> = (1 − α)·U<sub>native</sub> + α·U<sub>null</sub>,
     linear in α. The slider on each one-shot card is this interpolation.`,
  ],
  dose: (d) => `Checked by the exporter: <code>${d.fn}</code> equals ${d.formula} at α = ${(d.alphas || []).join(', ')}${d.max_abs_err != null ? ` (largest absolute error ${d.max_abs_err})` : ''}.`,
  hub: { native: 'native', hub: 'hub', draw: (i) => `null ${i}`, run: 'run', aria: 'Besag–Clifford: one run from native to a hub, then independent runs from the hub to each null draw.' },

  // ---------------------------------------------------------------- caveats (body comes from methods.json caveats[])
  caveatsH: 'Caveats',
  caveatsIntro: 'Measured by the exporter on the toy and on the existing real-brain files.',
  caveatsNone: 'The data file lists no caveats.',
  evidence: 'Evidence',

  // ---------------------------------------------------------------- real-brain field labels
  real: {
    effective_edges: 'Effective edges, native → null',
    out_strength: 'Effective out-strength change (median · p90)',
    in_strength: 'Effective in-strength change (median · p90)',
    reweighted: 'Edges reweighted / rewired',
    superclass_block: 'Worst superclass-block total change',
    type_pair: 'Worst type-pair total change',
    motif_class: 'Worst motif-class total change',
    mutual_dyads: 'Mutual pairs (native → null)', ff_triangles: 'Feed-forward closures (native → null)',
    mean_w: 'Mean weight reciprocal / one-way (native → null)',
    sigma: 'Variability σ (log units)', moves: 'Moves',
    min_weight: 'Smallest weight', lower_bound_ok: 'Lower bound respected', frozen_changed: 'Frozen edges changed',
    out_sign: 'Worst out-strength error by sign', in_sign: 'Worst in-strength error by sign',
    out_stratum: 'Worst out-strength error by stratum', in_stratum: 'Worst in-strength error by stratum',
    block_budget: 'Worst block-total error', edges_changed: 'Edges changed', l1_rel: 'Relative L1 change of weights',
    log_corr: 'corr(log native, log null)',
    summaryNote: 'summary.json predates the current move counters, so its trace is not shown.',
  },
};
