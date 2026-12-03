// Lesion runner (.conn-agents/tasks/lesion-pilot-plan.md, lesion-hpc-plan.md): brain-only LIF on one graph
// (native or a shuffled draw) with in-memory lesions (chosen edge weights set to 0), looming-detector drive,
// giant-fiber and non-GF descending-neuron readouts. Raw quantities only; statistics are scripts/19_lesion_stats.py.
//
// Lesions are always defined on the graph being run: its own targets (rewired draws) and weights, edges with
// w >= minSyn. Per lesion: copy the graph's weights, zero the lesion's edges, setGraph. Per seed: settle + rest
// once (6 Hz ORN background), snapshot, then each stimulus from the snapshot.
// Random matched lesions R3/R4: lesion r is drawn with an RNG seeded by (--random-seed, family, r), so it is
// the same whichever task runs it; it runs one seed, seeds cycled by r, and --random-stim only.
//
// Output: one NDJSON line per (graph, lesion, stimulus, seed) in --out.
import { parseArgs, numList, loadPanel, nativeData, brainAssets, loadGraph, ndjsonOut, stringifyRounded } from '../fullbrain/fb_lib.mjs';
import { BrainModel, run, drivenMask } from '../fullbrain/fb_brain.mjs';

const USAGE = `node scripts/lesion/fb_lesion.mjs --out FILE.ndjson [options]
  --graph native|PATH    graph to lesion (default native); PATH = <dir>/<method>.<index>[.u16|.dst.u32]
  --seeds a,b,...        noise seeds for the targeted lesions (default 1101..1110)
  --lesions L0,L1,...    targeted lesions (default L0..L5); L0 always runs first (spread counts need it)
  --skip-targeted        run no targeted lesions except the L0 baselines the random lesions need
  --families R3,R4       random matched families (default R3,R4)
  --random N             random lesions per family (default 10)
  --random-start K       index of the first random lesion (sharding; default 0)
  --random-seed S        base RNG seed for drawing random lesions (default 7)
  --random-seeds a,b     noise seeds cycled over random lesions (default: first of --seeds only)
  --random-stim ID       stimulus for random lesions (default loom_both)
  --stimuli a,b          stimuli for targeted lesions (default loom_lplc2,loom_lc4,loom_both)
  --spread-hz X          a neuron counts as moved when |evoked - L0 evoked| > X Hz (default 5)
  --watch-types a,b      extra per-type readouts (evoked Hz/cell, all cells of the type) in every record
  --manifest FILE        run the lesions of a manifest (scripts lesion/build_manifest.mjs); disables targeted/random
  --manifest-range a:b   manifest lesions with index a..b-1 (default all)
  --manifest-seeds a,b   seeds for manifest lesions (default: the manifest's own "seeds")
  --export-rates FILE    only measure the intact graph: per-neuron raw rest/drive spike rates (driven neurons included)
                         over --seeds on --random-stim, written to FILE.f32 (drive Hz, then rest Hz) + FILE.json`;
const A = parseArgs({ out: '', graph: 'native', seeds: '1101,1102,1103,1104,1105,1106,1107,1108,1109,1110', lesions: 'L0,L1,L2,L3,L4,L5',
  'skip-targeted': false, families: 'R3,R4', random: '10', 'random-start': '0', 'random-seed': '7', 'random-seeds': '', 'random-stim': 'loom_both',
  stimuli: 'loom_lplc2,loom_lc4,loom_both', 'spread-hz': '5', panel: 'config/fullbrain_panel.json', quiet: false,
  'watch-types': '', manifest: '', 'manifest-range': '', 'manifest-seeds': '', 'export-rates': '' }, USAGE);
if (!A.out && !A['export-rates']) throw new Error(`--out is required\n${USAGE}`);
const T0 = Date.now();
const { panel, sha: panelSha } = loadPanel(A.panel);
const D = nativeData(), assets = brainAssets(), G = loadGraph(A.graph, D);
const model = await BrainModel.create(D, G, panel, assets);
const minSyn = model.o0.minSyn, N = D.N, ip = D.indptr, ix = G.indices, W0 = G.weights;   // src rows never change; targets/weights are the graph's
const types = D.meta.types;
const ofType = (...ts) => { const s = new Set(ts), r = []; for (let i = 0; i < N; i++) if (s.has(types[i])) r.push(i); return r; };

// ---------------------------------------------------------------- cell sets
const GF = ofType('DNp01'), LPLC2 = ofType('LPLC2'), LC4 = ofType('LC4'), DNX = ofType('DNp02', 'DNp04', 'DNp11');
const TTM_DLM = panel.pools.ttmn_dlmn;
if (GF.length !== 2 || !LPLC2.length || !LC4.length || DNX.length !== 6) throw new Error(`unexpected cell counts GF ${GF.length} LPLC2 ${LPLC2.length} LC4 ${LC4.length} DNX ${DNX.length}`);
const setOf = (a) => { const m = new Uint8Array(N); for (const i of a) m[i] = 1; return m; };
const isGF = setOf(GF), isLoom = setOf([...LPLC2, ...LC4]), isLPLC2 = setOf(LPLC2), isLC4 = setOf(LC4), isDNX = setOf(DNX);
const bg = (panel.backgrounds.orn6 || []).map((b) => ({ ix: panel.pools[b.pool], rate: b.rate_hz }));
const STIMS = { loom_lplc2: LPLC2, loom_lc4: LC4, loom_both: [...LPLC2, ...LC4] };
const stimOf = (id) => { if (!STIMS[id]) throw new Error(`unknown stimulus ${id}`); return { id, driven: STIMS[id], rate_hz: 100 }; };
const stims = A.stimuli.split(',').map(stimOf), randStim = stimOf(A['random-stim']);

// ---------------------------------------------------------------- lesions = sets of edge indices
/** every effective edge (w >= minSyn) of this graph whose (src, dst) passes pred */
function edgesWhere(pred) { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W0[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; }
const synOf = (edges) => edges.reduce((a, k) => a + W0[k], 0);
const TARGETED = {
  L0: { what: 'none (intact graph)', edges: [] },
  L1: { what: 'LPLC2 -> GF', edges: edgesWhere((s, t) => isLPLC2[s] && isGF[t]) },
  L2: { what: 'LC4 -> GF', edges: edgesWhere((s, t) => isLC4[s] && isGF[t]) },
  L3: { what: 'LPLC2 + LC4 -> GF', edges: edgesWhere((s, t) => isLoom[s] && isGF[t]) },
  L4: { what: 'LPLC2 + LC4 -> DNp02/DNp04/DNp11', edges: edgesWhere((s, t) => isLoom[s] && isDNX[t]) },
  L5: { what: 'all GF output edges (GF silenced as a source)', edges: edgesWhere((s) => isGF[s]) },
};
// R3: same synapse count as L3, cut from non-LPLC2/LC4 inputs to the GF.
// R4: same synapse count as L4, cut from LPLC2/LC4 outputs to targets other than the GF and DNp02/04/11.
const POOLS = { R3: { pool: edgesWhere((s, t) => isGF[t] && !isLoom[s]), target: synOf(TARGETED.L3.edges), matched_to: 'L3' },
  R4: { pool: edgesWhere((s, t) => isLoom[s] && !isGF[t] && !isDNX[t]), target: synOf(TARGETED.L4.edges), matched_to: 'L4' } };
/** mulberry32 seeded by a hash of (base seed, family, index) */
function rngFor(base, fam, r) {
  let h = 2166136261 >>> 0; for (const c of `${base}|${fam}|${r}`) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
  let s = h;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
/** random edges from the family's pool, in random order, until their synapses reach the target count */
function randomLesion(fam, r) {
  const { pool, target, matched_to } = POOLS[fam], rand = rngFor(A['random-seed'], fam, r), p = pool.slice();
  for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
  const edges = []; let s = 0;
  for (const k of p) { if (s >= target) break; edges.push(k); s += W0[k]; }
  if (s < target) throw new Error(`${fam} pool has only ${s} synapses, target ${target}`);
  return { id: `${fam}.${r}`, family: fam, random_index: r, matched_to, what: `random matched to ${matched_to}`, edges };
}

// ---------------------------------------------------------------- one lesion
const W = panel.windows_ms, len = (w) => w[1] - w[0], settleMs = len(W.settle), restMs = len(W.rest), driveMs = len(W.drive);
const out = A.out ? ndjsonOut(A.out) : null;
const WT = A['watch-types'] ? A['watch-types'].split(',').filter(Boolean).map((t) => { const ix = ofType(t); if (!ix.length) throw new Error(`no cells of type ${t}`); return [t, ix]; }) : [];
const baseX = new Map();   // `${stim}|${seed}` -> evoked rate per neuron of this graph's L0
const spreadHz = Number(A['spread-hz']);
const graphRec = { method: G.method, graph_index: G.index, graph_src: G.src === 'native' ? 'native' : G.src.split('/').pop() };
let simMs = 0, nRec = 0;

function applyLesion(edges) {
  if (!edges.length) { model.setGraph(G); return; }
  const w = W0.slice(); for (const k of edges) w[k] = 0;
  model.setGraph({ ...G, weights: w });
}
const WATCH = [...GF, ...DNX];
/** drive one stimulus; returns the first spike step after drive onset per watched neuron (-1 = none) */
function driveRun(b, stim) {
  b.setDrive(stim.driven, stim.rate_hz);
  const first = new Int32Array(WATCH.length).fill(-1), pos = new Map(WATCH.map((i, k) => [i, k]));
  run(b, driveMs, (f, st) => { for (let q = 0; q < f.length; q++) { const k = pos.get(f[q]); if (k !== undefined && first[k] < 0) first[k] = st; } });
  simMs += driveMs;
  return first;
}
const pool = (cDrive, cRest, idx, mask) => { let r = 0, d = 0, n = 0; for (const i of idx) if (!mask[i]) { r += cRest[i]; d += cDrive[i]; n++; } return { n, rest_spikes: r, drive_spikes: d, evoked_hz_per_cell: n ? d / n / (driveMs / 1000) - r / n / (restMs / 1000) : null }; };

function runLesion(les, seeds, stimList) {
  applyLesion(les.edges);
  const info = { ...graphRec, lesion: les.id, family: les.family || les.id, random_index: les.random_index, matched_to: les.matched_to, what: les.what, n_edges: les.edges.length, n_synapses: synOf(les.edges),
    ...(les.meta ? { meta: les.meta } : {}) };
  const cutSrc = les.sources || null;
  for (const seed of seeds) {
    const t0 = Date.now(), b = model.brain(seed, bg);
    run(b, settleMs); const c0 = Uint32Array.from(b.spikeCount);
    run(b, restMs); const c1 = Uint32Array.from(b.spikeCount); simMs += settleMs + restMs;
    const snap = stimList.length > 1 ? model.snapshot(b) : null;
    stimList.forEach((stim, si) => {
      if (si) model.restore(b, snap);
      const first = driveRun(b, stim), c2 = b.spikeCount, mask = drivenMask(b);
      const cRest = new Float64Array(N), cDrive = new Float64Array(N), x = new Float32Array(N);
      for (let i = 0; i < N; i++) { cRest[i] = c1[i] - c0[i]; cDrive[i] = c2[i] - c1[i]; x[i] = mask[i] ? NaN : cDrive[i] / (driveMs / 1000) - cRest[i] / (restMs / 1000); }
      const key = `${stim.id}|${seed}`;
      if (les.id === 'L0') baseX.set(key, x);
      let moved = null, movedUp = null;
      const nx = baseX.get(key);
      if (nx) { moved = 0; movedUp = 0; for (let i = 0; i < N; i++) { const d = x[i] - nx[i]; if (Math.abs(d) > spreadHz) { moved++; if (d > 0) movedUp++; } } }
      const lat = (k) => (first[k] < 0 ? null : first[k] * (model.o.dt ?? 0.5));
      let all = 0; for (let i = 0; i < N; i++) if (!mask[i]) all += cDrive[i];
      out.write({ ...info, stim: stim.id, seed, panel_sha: panelSha, windows_ms: W, rate_hz: stim.rate_hz, background: 'orn6',
        gf: pool(cDrive, cRest, GF, mask), dnx: pool(cDrive, cRest, DNX, mask), ttm_dlm: pool(cDrive, cRest, TTM_DLM, mask),
        dnx_by_type: Object.fromEntries(['DNp02', 'DNp04', 'DNp11'].map((t) => [t, pool(cDrive, cRest, DNX.filter((i) => types[i] === t), mask)])),
        latency_ms: { gf: GF.map((_, k) => lat(k)), dnx: DNX.map((_, k) => lat(GF.length + k)), dnx_types: DNX.map((i) => types[i]) },
        spread: { hz: spreadHz, moved, moved_up: movedUp }, all_drive_spikes: all,
        ...(WT.length ? { types: Object.fromEntries(WT.map(([t, ix]) => [t, pool(cDrive, cRest, ix, mask)])) } : {}),
        // raw firing of the lesion's cut source neurons (driven ones included): feedback diagnostic, never used for matching
        ...(cutSrc ? { cut_sources: { n: cutSrc.length, drive_hz: cutSrc.reduce((a, i) => a + cDrive[i], 0) / cutSrc.length / (driveMs / 1000),
          rest_hz: cutSrc.reduce((a, i) => a + cRest[i], 0) / cutSrc.length / (restMs / 1000) } } : {}) });
      nRec++;
    });
    if (!A.quiet) console.error(`${G.method}.${G.index} ${les.id} seed ${seed}: ${((Date.now() - t0) / 1000).toFixed(1)} s wall`);
  }
  out.flush?.();
}

/** intact graph only: per-neuron raw spike rates (driven neurons included), averaged over seeds */
async function exportRates(file, seeds, stim) {
  const fs = await import('node:fs'), crypto = await import('node:crypto');
  applyLesion([]);
  const drive = new Float64Array(N), rest = new Float64Array(N);
  for (const seed of seeds) {
    const b = model.brain(seed, bg);
    run(b, settleMs); const c0 = Uint32Array.from(b.spikeCount);
    run(b, restMs); const c1 = Uint32Array.from(b.spikeCount);
    b.setDrive(stim.driven, stim.rate_hz); run(b, driveMs); const c2 = b.spikeCount;
    for (let i = 0; i < N; i++) { rest[i] += (c1[i] - c0[i]) / (restMs / 1000) / seeds.length; drive[i] += (c2[i] - c1[i]) / (driveMs / 1000) / seeds.length; }
  }
  const buf = Buffer.from(Float32Array.from([...drive, ...rest]).buffer);
  fs.writeFileSync(`${file}.f32`, buf);
  const meta = { N, layout: 'Float32 [drive_hz x N, rest_hz x N], raw spike rates, driven neurons included', stim: stim.id, rate_hz: stim.rate_hz,
    seeds, windows_ms: W, background: 'orn6', panel_sha: panelSha, graph: graphRec, sha256: crypto.createHash('sha256').update(buf).digest('hex') };
  fs.writeFileSync(`${file}.json`, JSON.stringify(meta, null, 1));
  console.log(JSON.stringify({ export_rates: `${file}.f32`, sha256: meta.sha256 }));
}

const seeds = numList(A.seeds), T1 = Date.now();
const randSeeds = A['random-seeds'] ? numList(A['random-seeds']) : [seeds[0]];
const families = A.families ? A.families.split(',').filter(Boolean) : [];
const nRand = Number(A.random), r0 = Number(A['random-start']);
if (A['export-rates']) { await exportRates(A['export-rates'], seeds, randStim); process.exit(0); }
if (A.manifest) {
  const fs = await import('node:fs');
  const M = JSON.parse(fs.readFileSync(A.manifest));
  if (M.graph && M.graph !== graphRec.graph_src) throw new Error(`manifest graph ${M.graph} != ${graphRec.graph_src}`);
  const [a, b] = A['manifest-range'] ? A['manifest-range'].split(':').map(Number) : [0, M.lesions.length];
  const mSeeds = A['manifest-seeds'] ? numList(A['manifest-seeds']) : M.seeds;
  const mStim = stimOf(M.stim || 'loom_both');
  for (const L of M.lesions.slice(a, b)) {
    if (L.infeasible) continue;
    for (const k of L.edges) if (!(k >= 0 && k < W0.length) || W0[k] < minSyn) throw new Error(`${L.id}: edge ${k} not an effective edge of this graph`);
    runLesion({ id: L.id, family: L.family, what: L.what, edges: L.edges, sources: L.sources, meta: L.meta }, mSeeds, [mStim]);
  }
} else if (!A['skip-targeted']) {
  const lesions = A.lesions.split(',');
  if (lesions[0] !== 'L0') throw new Error('L0 must be the first lesion: spread counts need it');
  for (const id of lesions) { if (!TARGETED[id]) throw new Error(`unknown lesion ${id}`); runLesion({ id, ...TARGETED[id] }, seeds, stims); }
}
if (!A.manifest && nRand > 0 && families.length) {
  const need = randSeeds.filter((s) => !baseX.has(`${randStim.id}|${s}`));
  if (need.length) runLesion({ id: 'L0', ...TARGETED.L0 }, need, [randStim]);   // baselines for the random lesions' seeds
  for (const fam of families) for (let r = r0; r < r0 + nRand; r++) runLesion(randomLesion(fam, r), [randSeeds[r % randSeeds.length]], [randStim]);
}
const runS = (Date.now() - T1) / 1000;
console.log(stringifyRounded({ out: out?.path, graph: graphRec, records: nRec,
  lesions: Object.fromEntries(Object.entries(TARGETED).map(([k, v]) => [k, { what: v.what, n_edges: v.edges.length, n_synapses: synOf(v.edges) }])),
  random_pools: Object.fromEntries(Object.entries(POOLS).map(([k, v]) => [k, { edges: v.pool.length, synapses: synOf(v.pool), target: v.target }])),
  min_syn: minSyn, sim_s: simMs / 1000, setup_s: (T1 - T0) / 1000, run_s: runS, wall_per_sim_s: simMs ? runS / (simMs / 1000) : null }));
