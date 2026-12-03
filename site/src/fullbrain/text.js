// All prose of fullbrain.html. Wording follows plan v2 §2.4 (.conn-agents/tasks/fullbrain-plan-v2.md):
// only E1 is a test; E2, E3, the gain panel, maps and region numbers are descriptions (values and spreads,
// no p-values); a non-rejection is "no evidence against", never "enough"; the methods are not a ladder.
// Numbers come in as arguments; nothing here computes a statistic.
import { COND } from '../nulls/charts.js';

export const fmt = {
  t: (x) => (x == null || !Number.isFinite(x) ? '–' : x.toFixed(3)),
  p: (x) => (x == null || !Number.isFinite(x) ? '–' : x < 0.001 ? x.toExponential(1) : x.toFixed(3)),
  pc: (x, d = 0) => (x == null || !Number.isFinite(x) ? '–' : `${(100 * x).toFixed(d)}%`),
  hz: (x) => (x == null || !Number.isFinite(x) ? '–' : `${Math.abs(x) >= 10 ? x.toFixed(0) : x.toFixed(1)} Hz`),
  n: (x) => (x == null ? '–' : Number(x).toLocaleString('en-US')),
};

/** stimulus panel, frozen in plan v2 §3 (E1). Pool sizes come from summary.panel when present. */
export const STIM = {
  s1: { short: 'Walk (DNg100)', driven: 'DNg100, both sides', family: 'walk', P: 'leg motor neurons', Q: 'other mapped motor neurons', src: 'Sapkal et al. 2024', primary: false, why: 'leg activity was part of the calibration' },
  s2: { short: 'Walk (DNg97)', driven: 'DNg97, both sides', family: 'walk', P: 'leg motor neurons', Q: 'other mapped motor neurons', src: 'Sapkal et al. 2024', primary: false, why: 'leg activity was part of the calibration' },
  s3: { short: 'Walk (DNp09)', driven: 'DNp09, both sides', family: 'walk', P: 'leg motor neurons', Q: 'other mapped motor neurons', src: 'Bidaye et al. 2020', primary: false, why: 'leg activity was part of the calibration' },
  s4: { short: 'Walk backward (MDN)', driven: 'MDN, both sides', family: 'back', P: 'hind-leg (T3) motor neurons', Q: 'front-leg (T1) motor neurons', src: 'Bidaye et al. 2014; Feng et al. 2020', primary: true },
  s5: { short: 'Turn left (DNa02 L)', driven: 'DNa02, left', family: 'steer', P: 'left leg motor neurons', Q: 'right leg motor neurons', src: 'Rayshubskiy et al. 2020', primary: true },
  s6: { short: 'Turn right (DNa02 R)', driven: 'DNa02, right', family: 'steer', P: 'right leg motor neurons', Q: 'left leg motor neurons', src: 'Rayshubskiy et al. 2020', primary: true },
  s7: { short: 'Escape (DNp01)', driven: 'DNp01 (giant fibre), both', family: 'escape', P: 'jump (TTMn) and flight power (DLMn) motor neurons', Q: 'other mapped motor neurons', src: 'von Reyn et al. 2014', primary: true },
  s8: { short: 'Loom (LPLC2)', driven: 'LPLC2, both sides', family: 'loom', P: 'giant fibre (DNp01)', Q: 'descending neurons not driven in any stimulus', src: 'Ache et al. 2019', primary: false, why: 'the loom response was part of the calibration' },
  s9: { short: 'Sugar (LB3b, LB3c)', driven: 'LB3b and LB3c, both sides', family: 'feed', P: 'proboscis motor neuron MN9', Q: 'other mapped motor neurons', src: 'Shiu et al. 2024', primary: false, why: 'the sugar response was part of the calibration' },
  s10: { short: 'Song (pIP10)', driven: 'pIP10, both sides', family: 'song', P: 'wing motor pools (ampUp, ampDown, unfold)', Q: 'other mapped motor neurons', src: 'von Philipsborn et al. 2011', primary: true },
};
export const ROW_LABEL = { ...Object.fromEntries(Object.entries(STIM).map(([k, s]) => [k, s.short])), steer: 'Turning, both sides (s5 + s6)' };
export const PRIMARY_ROWS = ['s4', 'steer', 's7', 's10'];

/** confirmatory methods (plan v2 §2.2) in page order, then descriptive conditions */
export const CONFIRMATORY = ['global', 'histogram', 'strength', 'strength6', 'motif', 'typepair', 'rewire2', 'rewirerecip2'];
export const DESCRIPTIVE = ['variability', 'binary', 'typemean', 'ablate_lplc2gf'];
export const EXTRA_COND = {
  ablate_lplc2gf: { label: 'Normal brain, loom input to the giant fibre removed', short: 'Loom-input ablation', color: '#ff5d5d',
    help: 'every LPLC2→DNp01 and LC4→DNp01 connection set to zero: a positive control for the loom and escape rows' },
};
/** label, short name, colour and help text of any condition on this page */
export const condInfo = (k) => COND[k] || EXTRA_COND[k] || { label: k, short: k, color: '#888', help: '' };
export const METHOD_NOTE = {
  strength: 'legacy: changes the strengths the model uses',
  histogram: 'legacy: crosses the model\u2019s 6-synapse threshold',
  rewire2: 'fixed rewire, new draws',
  rewirerecip2: 'fixed rewire, new draws',
  variability: 'not a test: other-plausible-fly spread',
  binary: 'one graph, no randomness',
  typemean: 'one graph (randomness only in rounding)',
  ablate_lplc2gf: 'positive control: expected to lower the loom row',
};

export const T = {
  title: 'Full brain: shuffled vs real wiring',
  lead: 'We drove identified command neurons of the simulated fly brain, with no body attached, and measured which motor neurons answered. The same was done for hundreds of shuffled versions of the wiring. The question: does the real wiring send each command to its known motor target more specifically than the shuffled wiring does?',
  fixture: 'Preview with made-up numbers. These charts show a test fixture, not results. Every value on this page is synthetic.',
  loadFail: (what, why) => `The full-brain results are not available yet (${what}: ${why}).`,

  headH: 'Main result',
  headFail: (t) => `<b>The native-fitted model does not reproduce the command panel.</b> The normal brain scores <b>T_cont = ${t}</b>, at or below 0.5, the rule fixed in the plan before any run. Comparing shuffled brains with it is therefore of limited interest. The tests were still run and are reported below as planned.`,
  headOk: (t) => `The normal brain scores <b>T_cont = ${t}</b> on the command panel (confirmatory score; 0.5 = the same response pattern for every input).`,
  headGate: (d) => `A row passes when its own input raises its target pool by at least ${d} Hz and the target exceeds the reference pool by at least ${d} Hz; a failing row scores 0.`,
  headPass: 'Pass', headFailRows: 'Fail',
  headInT: (parts) => `The four rows in T_cont: ${parts}.`,
  headNoRej: (m, p, label, c, B, ph) => `<b>No shuffle is rejected after Holm</b> (${m} tests, α = 0.05). The smallest raw p is ${p}, for ${label} (C = ${c} of ${B} draws at or above the normal brain); its Holm-adjusted p is ${ph}. There is no evidence against any of the ${m} shuffles with these moves and this simulation budget.`,
  headRej: (list) => `Rejected after Holm: ${list}. Each row below gives its count C.`,
  headNotRun: 'The Holm step has not been run yet: at least one shuffle is incomplete.',
  caveatsH: 'Read this first',
  caveats: [
    '<b>Native-fitted model.</b> The model’s parameters were fitted on the real wiring and kept fixed for every shuffled brain. Every statement on this page is about this score in this model, not a direct test of how a real fly routes commands.',
    '<b>No rejection is not sufficiency.</b> If the normal brain does not stand out from a shuffle, there is no evidence against that shuffle with these moves and this simulation budget. That does not show that the shuffle keeps everything that matters: a shuffle that barely changes the wiring gives draws close to the normal brain for any score. Each row says how much of the wiring its draws changed.',
    '<b>The shuffles are not a ladder.</b> The eight shuffles keep different things (for example, one fixes the set of synapse counts, another fixes each neuron’s totals and changes that set). They are separate questions. Comparing them does not say which constraint is responsible for routing.',
    '<b>The grey band is noise, not certainty.</b> It shows how much the normal brain’s score moves when only the noise seeds change. It is not a confidence interval, and a shuffle inside the band is not shown to be the same as the normal brain.',
    '<b>Only T_cont on the command panel is a test.</b> The rank score T_rank, loom escape, the walking-command map, the less-excitable panel and every per-region number are descriptions: values and spreads, no p-values.',
  ],

  testedH: 'What was tested',
  testedIntro: (seeds, B, timing) => `Each brain was run without a body: ${seeds} noise seeds per brain, ${timing} to the neurons in the second column. A row asks how selectively the target pool (over the reference pool) answered its own input, compared with how selectively the same pools answered the inputs of other families. The confirmatory score <b>T_cont</b> averages the four rows that were not used to fit the model (marked ✓); it was fixed before any result was seen. <b>T_rank</b>, a rank-based version of the same comparison, is a descriptive secondary score and never decides a test. Each shuffle contributes ${B} draws.`,
  timing: (rest, drive, rate) => (rest && drive ? `${rest} s of rest, then ${drive} s of ${rate ?? 100} Hz input` : `a rest period, then 1 s of ${rate ?? 100} Hz input`),
  drawsText: 'Draws of the gentle, motif, cell-type and rewire shuffles come from a chain that first walks away from the normal brain to a hub, then walks out again from the hub once per draw. With that scheme the normal brain and the draws are exchangeable under the shuffle, so the p-value below is exact for this score without assuming the chain has mixed. The fully shuffled and harsh shuffles are drawn independently.',
  panelCols: ['Row', 'Input to', 'Target pool', 'Reference pool', 'Source', 'In T_cont'],
  notPrimary: (why) => `no: ${why}`,

  nativeH: 'Does the normal model do the task?',
  nativeLine: (t, tall, trank) => `The normal brain scores <b>T_cont = ${t}</b> (confirmatory) on seeds 1101–1103; over all nine rows, ${tall}. Descriptive secondary: T_rank = ${trank}.`,
  bandLine: (how, lo, hi) => `Simulation noise in T_cont (${how}): ${lo} to ${hi}.`,
  halfMeaning: 'T_cont = 0.5 is what a brain scores if every stimulus produces the same response pattern up to its strength. It is not the expected score of any particular shuffle. The plan fixed T_cont ≤ 0.5 as the point at which the normal model counts as not reproducing the panel.',
  nativeWeak: 'The normal model scores T_cont ≤ 0.5, the rule fixed in the plan, so it does not reproduce this panel. Comparing shuffled brains with it is then of limited interest. The tests below were still run and are reported as planned.',
  rowsCaption: 'Row scores of the normal brain. 0: the row\u2019s own input did not raise its target by the minimum 1 Hz. 0.5: the input favours its target exactly as much as the other inputs do on average. 1: only its own input favours the target, fully. The T_rank row score is a descriptive secondary. Contrast: target minus reference pool, spikes per second per neuron.',
  rowCols: ['Row', 'Minimum response', 'T_cont row score', 'T_rank row score (descriptive)', 'Contrast', 'In T_cont'],

  e1H: 'Command panel: real wiring vs eight shuffles',
  e1Intro: (B, m, alpha) => `Each dot is one shuffled brain’s T_cont, the confirmatory score fixed before any result was seen (T_rank is descriptive and appears only in the table). The white line is the normal brain; the grey band is its noise range. For each shuffle, p = (1 + C) / ${B + 1}, where C is the number of draws with T_cont at or above the normal brain; ties count against the normal brain. The ${m} p-values are Holm-adjusted at ${alpha}.`,
  // wording of .conn-agents/tasks/fullbrain-plan-v2-metric.md ("Holm wording"); numbers follow B, alpha and the number of tests
  holmNote: (B, m, alpha) => {
    const t = alpha / m, c0 = Math.floor(t * (B + 1) - 1 + 1e-12),   // largest C with (1 + C)/(B + 1) <= alpha/m
      p = (c) => +((1 + c) / (B + 1)).toPrecision(3), th = +t.toPrecision(3);
    if (c0 < 0) return `With ${B} draws the smallest p is ${p(0)}, above the first Holm threshold ${th}: Holm can reject nothing.`;
    return `The first Holm step needs C ≤ ${c0}, because ${p(c0)} ≤ ${th} and ${p(c0 + 1)} > ${th}${c0 === 0 ? ' (C = 0: no draw at or above the normal brain)' : ''}. Later steps can reject with a larger C. If no shuffle has C ≤ ${c0}, Holm rejects nothing. Each row gives its own C.`;
  },
  rejected: (B, k, label) => k === 0
    ? `Rejected: in the native-fitted model, the normal brain’s routing specificity (T_cont) exceeds every one of the ${B} draws of ${label}.`
    : `Rejected (Holm): in the native-fitted model, ${k} of the ${B} draws of ${label} reached or tied the normal brain’s routing specificity (T_cont); the other ${B - k} are below it.`,
  notRejected: (B, k, label) => `Not rejected: ${k} of the ${B} draws reached or tied the normal brain’s T_cont. No evidence against ${label} with these moves and this simulation budget.`,
  rowVerdictShort: (rej) => (rej ? 'rejected' : 'not rejected'),
  descriptiveRows: 'Descriptive, not tested',
  edges: (x) => `${x} of connections changed`,
  axisT: 'T_cont: routing specificity (0 to 1)',
  half: 'same pattern for every stimulus',
  tableSummary: 'Show the numbers as a table',
  e1Cols: ['Brain', 'Draws', 'Median T_cont', '5–95% of draws', 'C (at or above normal)', 'p', 'Holm p', 'Result', 'Median T_rank (descriptive)', 'T_rank at or above (descriptive)', 'Connections changed'],
  notTested: (B, miss, label) => (miss ? `Not tested yet: ${miss} of the ${B} draws of ${label} are missing, so no p-value is computed for it.`
    : `Not tested yet: all ${B} draws of ${label} are in, but the p-values are computed only when every shuffle is complete.`),
  waiting: 'not tested yet: waiting for the other shuffles',
  incomplete: (miss, B) => `incomplete: ${miss} of ${B} draws missing`,
  countMismatch: (m, a, b) => `Data check: ${m} lists ${a} draw${a === 1 ? '' : 's'} at or above the normal brain, but its T values give ${b}.`,

  gainH: 'Less excitable model (description)',
  gainIntro: 'T_cont of the same panel with every synapse weakened to 0.7 and 0.5 of its fitted strength, for the normal brain and the first 19 draws of each shuffle. The scaling is the same for every brain. It shows whether a gap seen at full strength persists when all brains are less excitable. It cannot show that a gap is or is not caused by excitability.',
  gainRow: (g) => (g === 1 ? 'fitted strength (× 1)' : `synapses × ${g}`),

  e2H: 'Loom escape with a body (description)',
  e2Intro: (k) => `Each brain controlled a simulated fly for 7 s with two looming stimuli, on three noise seeds: ${k} chances to escape. Each dot is one draw (up to 19 per shuffle). The loom response was part of the model’s calibration on the real wiring, and an over-excitable brain can miss escapes for reasons unrelated to routing.`,
  e2Metrics: { escape_frac: 'Escapes', gf_peak_hz: 'Peak giant-fibre rate', false_alarms: 'False alarms' },
  e2Axis: { escape_frac: (k) => `Looms escaped, out of ${k}`, gf_peak_hz: () => 'Peak giant-fibre (DNp01) rate during the loom, Hz', false_alarms: () => 'Escapes with no loom (count)' },

  e3H: 'What the walking command recruits (description)',
  e3Intro: 'For the four walking commands (s1–s4): of all the increase in firing outside the driven neurons, the share that lands in leg motor neurons and nerve-cord circuits. A brain that keeps the command inside the walking circuit scores near 1. Leg activity was part of the calibration on the real wiring.',
  e3Axis: 'Share of increased firing in leg motor neurons and nerve cord',
  e3Band: (how, lo, hi) => `Normal brain, simulation noise (${how}): ${lo} to ${hi}.`,
  e3Supp: (u, o) => `Decreases are counted separately. Normal brain: ${u} of total decrease inside the walking circuit, ${o} outside it.`,

  mapsH: 'Where the activity goes',
  mapsIntro: 'Each dot is one neuron seen from the front (brain on top, nerve cord below), coloured by how much its firing changed when the input came on. The shuffled map is one example draw, not an average: other draws differ. The difference map is that draw minus the normal brain.',
  stimPick: 'Pick an input',
  condPick: 'Compare the normal brain with',
  mapNative: 'Normal brain',
  mapExample: (label) => `${label}: one example draw`,
  mapDiff: 'Difference (example draw − normal)',
  mapUp: 'fires more', mapDown: 'fires less', diffUp: 'higher in the draw', diffDown: 'lower in the draw',
  driven: 'driven neurons (left out of every readout)',
  mapInfo: (up, down, thr) => `${fmt.n(up)} neurons fired at least ${thr} faster, ${fmt.n(down)} at least ${thr} slower.`,
  mapsLoading: 'Loading the neuron positions (about 4 MB, once)…',
  runPick: 'Run',
  runLabel: (g) => (g.exp === 'E1' ? `${g.drive_ms / 1000} s input (command panel)` : `${g.drive_ms / 1000} s input at ${g.rate} Hz (walking map)`),
  mapsE1Only: 'Per-neuron maps exist for the command-panel runs; these maps show the 1 s run of this input.',
  mapsMissing: (why) => `Per-neuron maps are not available (${why}).`,
  mapNone: 'No map file for this pair.',
  barsH: 'Change in firing by brain area',
  barsLegend: () => ['Normal brain: mean of seeds 1101–1103, whisker = range over single noise seeds', 'Shuffled: median over draws, whisker = 5–95% of draws'],
  scH: 'By neuron class',
  barsAxis: 'Change in firing rate per neuron, drive minus rest (Hz)',
  tcH: 'Over time',
  tcSilent: (names) => `No firing in either brain, not drawn: ${names}.`,
  tcIntro: 'Firing rate per neuron in 50 ms bins, from the start of the rest window. Shaded: input on. White: normal brain. Coloured line and band: median and 5–95% of draws. Each panel has its own scale.',
  legH: 'Leg motor neurons',
  legIntro: 'Change in firing of the six leg motor pools, seen from above (head at the top).',
  legOnly: 'The leg view is shown for the walking and turning inputs (s1–s6).',

  e4H: 'Closed-loop recordings (illustration only)',
  e4Intro: 'One run per brain in four scenes, 4 s each, same start and same noise: the first draw of each shuffle. Walking itself is produced by stepping code that is the same for every brain, so these strips show what happened, not what the wiring caused. Nothing on this page is concluded from them.',
  scenes: { nearodor: 'Food smell ahead', onfood: 'Standing on sugar', threat: 'Looming threat', default: 'Free exploring' },

  provH: 'Provenance',
  legacyH: 'Old rewire draws: duplicate connections',
  legacy: (a, ar, b, br, seed) => `The old rewire code let a swap land on a pair that already had a weak 3–5 synapse connection, which duplicates that connection. Regenerating the old draws${seed != null ? ` (seed ${seed})` : ''} on the real brain counted <b>${a}</b> duplicate connections for the rewired brain${ar ? ` (${ar})` : ''} and <b>${b}</b> for rewired with loops kept${br ? ` (${br})` : ''}. Those old draws are left as they were and are not used here: the collision-free rewires (Rewired brain, collision-free; Rewired, loops kept, collision-free) replace them.`,
  legacySrc: (src, note) => [src && `Source: ${src}.`, note && `Note: ${note}.`].filter(Boolean).join(' '),
  legacyCaveat: (a, b) => `<b>Rewire fix.</b> The old rewire draws contained ${a} and ${b} duplicate connections on the real brain. They are not used; the two collision-free rewires replace them (details under Provenance).`,
};
