// General screen runner for Phase A (.conn-agents/tasks/phaseA-plan.md v2). Brain-only LIF on one graph.
//
// A manifest lists groups; a group is a per-edge gain map (0 = cut, 0.2-1.2 = scaled; applied through writeGraph's
// edgeGain, so the minSyn gate still reads the raw synapse count) plus a list of conditions; a condition is an ordered
// list of drives {cells, rate} switched on at drive onset. Per (group, seed): one settle + rest prefix with the group's
// gains (an equilibrated lesion), snapshot, then each condition from the snapshot.
// Readouts (raw spike counts; driven members are counted and flagged, never silently dropped): pools by type or index
// list with optional time bins; per-cell first spike (censored = null) and bins for watched cells; actual spikes of the
// condition's driven sources and the input they deliver to listed target cells (effective weight x sign x spikes,
// excitatory and inhibitory separately); total drive-window spikes of non-driven neurons.
//
//   node scripts/lesion/fb_screen.mjs --manifest M.json --out FILE.ndjson [--range a:b] [--seeds a,b] [--quiet]
// --range selects items of the flattened (group, condition) list; consecutive items of one group share a prefix.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, numList, loadPanel, nativeData, brainAssets, loadGraph, ndjsonOut, argPath, stringifyRounded } from '../fullbrain/fb_lib.mjs';
import { BrainModel, run } from '../fullbrain/fb_brain.mjs';
import { writeGraph } from '../../src/lifwasm.js';
import { DEFAULTS as LIF_DEFAULTS } from '../../src/lif.js';
import { brainScales } from '../../src/brainmodel.js';
import { Neuromod } from '../../src/sim/neuromod.js';

const A = parseArgs({ manifest: '', out: '', range: '', seeds: '', quiet: false, panel: 'config/fullbrain_panel.json' }, 'see header');
if (!A.manifest || !A.out) throw new Error('--manifest and --out are required');
const T0 = Date.now();
const mText = fs.readFileSync(argPath(A.manifest)), M = JSON.parse(mText), mSha = crypto.createHash('sha256').update(mText).digest('hex').slice(0, 16);
const { panel, sha: panelSha } = loadPanel(A.panel);
const D = nativeData(), G = loadGraph(M.graph || 'native', D), model = await BrainModel.create(D, G, panel, brainAssets());
const N = D.N, E = D.E, ip = D.indptr, IX = G.indices, minSyn = model.o0.minSyn;
// manifest-level dt (ms): numerical-resolution check; applied before anything reads the step size. The delay ring grows to round(delay/dt)+1 slots,
// which must fit the memory margin BrainModel.create allocates (checked here).
if (M.dt != null) { model.o0 = { ...model.o0, dt: M.dt }; model.o = { ...model.o, dt: M.dt }; const slots = Math.max(1, Math.round((model.o.delay ?? LIF_DEFAULTS.delay) / M.dt)) + 1; if (slots > 12) throw new Error(`dt ${M.dt}: ${slots} delay slots exceed the memory margin`); }
// immutable calibrated options: every group starts from these, then applies its own `model` overrides
// (e.g. {inhGain, preInh, eInh}); writeGraph and the brain header both read model.o, so the graph is rebuilt per group
const O0 = Object.freeze({ ...model.o0 });
// kcThreshold and laminaBias reach the brain via applyClassPhysiology in model.brain(); wSyn, tRef, adaptInc via the LIF params and writeGraph;
// sizeAlpha via the per-neuron input scale, recomputed here (with the vision mask, as BrainModel's constructor does) whenever it differs.
const MODEL_KEYS = new Set(['inhGain', 'preInh', 'eInh', 'kcThreshold', 'wSyn', 'tRef', 'adaptInc', 'laminaBias', 'sizeAlpha']);
const IN0 = { inScale: model.inScale, sensoryMask: model.sensoryMask }, ASSETS = brainAssets();
function applyModel(ov = {}) {
  for (const k of Object.keys(ov)) if (!MODEL_KEYS.has(k)) throw new Error(`unsupported model override ${k}`);
  model.o0 = { ...O0, ...ov }; model.o = { ...model.o0, wSyn: model.o0.wSyn * (model.gain ?? 1) };
  if (model.o0.sizeAlpha !== O0.sizeAlpha) { const { inScale } = brainScales({ ...D, superclass: D.sc }, ASSETS.size, model.o0); model.inScale = inScale; }
  else model.inScale = IN0.inScale;
}
const types = D.meta.types;
const byType = new Map(); for (let i = 0; i < N; i++) { const t = types[i]; if (!byType.has(t)) byType.set(t, []); byType.get(t).push(i); }
const cellsOf = (spec) => (Array.isArray(spec) ? spec : spec.types ? spec.types.flatMap((t) => byType.get(t) || []) : (() => { throw new Error(`bad cell spec ${JSON.stringify(spec)}`); })());

// ---------------------------------------------------------------- edge gains
const gain = new Float32Array(E).fill(1);
// syn_floor [{cells, min}]: edges onto the listed target cells with min <= raw synapses < minSyn are kept at their own conductance
// (raw count passed to the gate as minSyn, delivered weight scaled by count / minSyn; writeGraph's weight is linear in the count).
const DATA0 = model.data;
function applyGains(list, floors) {
  gain.fill(1);
  for (const [k, f] of list || []) { if (!(k >= 0 && k < E)) throw new Error(`edge ${k} out of range`); gain[k] = f; }
  let data = DATA0, nFloor = 0;
  if (floors && floors.length) { const wm = DATA0.weights.slice();
    // one floor per target cell (the lowest over all entries naming it), so overlapping entries promote each edge once (fix after conn-codex-final5h #6)
    const tmin = new Float32Array(N).fill(Infinity); for (const fl of floors) for (const i of cellsOf(fl.cells)) tmin[i] = Math.min(tmin[i], fl.min);
    for (let k = 0; k < E; k++) { const c = DATA0.weights[k]; if (c >= tmin[IX[k]] && c < minSyn) { wm[k] = minSyn; gain[k] *= c / minSyn; nFloor++; } }
    data = { ...DATA0, weights: wm }; }
  LAST_DATA = data; model.nFloor = nFloor;   // model.data stays DATA0: Neuromod target lists keep the calibrated minSyn graph
  model.G = writeGraph(model.mem, 1024, data, { ...LIF_DEFAULTS, ...model.o }, model.inScale, model.sensoryMask, model.preSign, model.outScale, ((list && list.length) || nFloor) ? gain : null);
  model.base = (model.G.end + 4095) & ~4095;
}
// rewrite the graph with extra per-edge gains multiplied onto the current ones (same data, same layout => same G.end)
let LAST_DATA = DATA0;
function applyLate(list) {
  for (const [k, f] of list) { if (!(k >= 0 && k < E)) throw new Error(`edge ${k} out of range`); gain[k] *= f; }
  const end0 = model.G.end;
  model.G = writeGraph(model.mem, 1024, LAST_DATA, { ...LIF_DEFAULTS, ...model.o }, model.inScale, model.sensoryMask, model.preSign, model.outScale, gain);
  if (model.G.end !== end0) throw new Error('late graph rewrite changed the layout');
}
const effW = () => new Float32Array(model.mem.buffer, model.G.weights, E);
const effSign = () => new Float32Array(model.mem.buffer, model.G.sign, N);


// oa_release {akhr_hz, all_hz}: static octopamine state replacing the static fed tone that model.brain() applied. A second Neuromod is built on
// the same graph; the thresholds n1 wrote (OA/IPC cells: class + sfa x fed rate; targets: class - fed shift) are put back to their class values,
// the cell thresholds are rewritten with the fed rates (identical to n1), then release is set (AKHR OA neurons, or all OA) and modulate()
// rewrites the target shifts. akhr_hz = oaFed (2) reproduces the static fed brain exactly (contract test 13); 12 = the model's "fully starved" level.
function applyOA(b, st) {
  const n = new Neuromod(model.data, b, { minSyn: model.o.minSyn });
  const cls = (i) => (D.meta.classes[D.cls[i]] === 'Kenyon_Cell' ? model.o.kcThreshold : 0);
  for (const i of n.cells) b.setThr(i, cls(i));
  for (let m = 0; m < n.targets.length; m++) { const q = n.targets[m]; b.setThr(q, cls(q)); n.thr0[m] = cls(q); }
  n.base = Float32Array.from(n.cells, (i) => cls(i)); n.setCellThr();
  if (st.all_hz != null) n.c.fill(st.all_hz);
  if (st.akhr_hz != null) for (const k of n.akhrPos) n.c[k] = st.akhr_hz;
  n.modulate();
}

// ---------------------------------------------------------------- readout layout
const R = M.readout || {};
const W = M.windows_ms || panel.windows_ms, len = (w) => w[1] - w[0], settleMs = len(W.settle), restMs = len(W.rest), driveMs = len(W.drive);
const dt = model.o.dt ?? 0.5, nDrive = Math.round(driveMs / dt);
const binEdges = (R.bins_ms || [0, driveMs]).map((ms) => Math.round(ms / dt));
const nb = binEdges.length - 1, binOfStep = new Int16Array(nDrive).fill(-1);
for (let b = 0; b < nb; b++) for (let s = binEdges[b]; s < binEdges[b + 1] && s < nDrive; s++) binOfStep[s] = b;
const pools = Object.entries({ ...(R.pools || {}), ...Object.fromEntries((R.types || []).map((t) => [t, { types: [t] }])) }).map(([k, s]) => [k, Int32Array.from(cellsOf(s))]);
const cells = Object.entries(R.cells || {}).map(([k, s]) => [k, Int32Array.from(cellsOf(s))]);
// sparse per-cell drive-window counts for large pools (R.sparse_cells {name: spec}): only cells with >= 1 spike, as [index...], [count...]
const sparseCells = Object.entries(R.sparse_cells || {}).map(([k, s]) => [k, Int32Array.from(cellsOf(s))]);
const inputTargets = Object.entries(R.input_targets || {}).map(([k, s]) => [k, Int32Array.from(cellsOf(s))]);
// per-neuron membership for binning (pool index list per neuron) and watched-cell slots
const poolOf = new Map(); pools.forEach(([, ix], p) => { for (const i of ix) { if (!poolOf.has(i)) poolOf.set(i, []); poolOf.get(i).push(p); } });
const watch = new Map(); let nWatch = 0; for (const [, ix] of cells) for (const i of ix) if (!watch.has(i)) watch.set(i, nWatch++);
const panelBg = (panel.backgrounds[M.background || 'none'] || []).map((b) => ({ ix: panel.pools[b.pool], rate: b.rate_hz }));
// a group may set its own background drives [{cells, rate}] (on through settle, rest and drive); otherwise the manifest's panel background
const bgOf = (group) => (group.background_drives ? group.background_drives.map((d) => ({ ix: cellsOf(d.cells), rate: d.rate })).filter((d) => d.rate > 0) : panelBg);
let bg = panelBg;
// fixed mask for a brain-wide total comparable across conditions: every cell in R.global_exclude is left out in every condition
const globalExclude = new Uint8Array(N); for (const i of cellsOf(R.global_exclude || [])) globalExclude[i] = 1;

// ---------------------------------------------------------------- items
const flat = []; M.groups.forEach((g, gi) => g.conditions.forEach((c, ci) => flat.push([gi, ci])));
const [r0, r1] = A.range ? A.range.split(':').map(Number) : [0, flat.length];
const items = flat.slice(r0, r1);
const seeds = A.seeds ? numList(A.seeds) : M.seeds;
const out = ndjsonOut(A.out);
let simMs = 0, nRec = 0;

function runCondition(b, cond, seed, group, c0, c1, gi) {
  const driven = [], offs = new Map();   // step -> [cell lists] switched to rate 0 (drive with off_ms)
  for (const d of cond.drives || []) { const ix = cellsOf(d.cells); b.setDrive(ix, d.rate); driven.push(...ix);
    if (d.off_ms != null) { const s = Math.max(1, Math.round(d.off_ms / dt)); if (!offs.has(s)) offs.set(s, []); offs.get(s).push(ix); } }
  // late_gain {at_ms, edges: [[k, f]...]}: from step at_ms on, these edges take gain f on top of the group's gains (graph rewritten in place; the brain
  // block lies above G.end and is untouched). Used to test whether a path maintains an already established state. The group's graph is restored after.
  const lateStep = cond.late_gain ? Math.max(1, Math.round(cond.late_gain.at_ms / dt)) : -1;
  const drivenSet = new Set(driven), bgSet = new Set(bg.flatMap((x) => x.ix));
  const pb = new Float64Array(pools.length * nb), first = new Int32Array(nWatch).fill(-1), cb = new Float64Array(nWatch * nb);
  run(b, driveMs, (f, st) => {
    const off = offs.get(st + 1); if (off) for (const ix of off) b.setDrive(ix, 0);   // takes effect from step st+1 (time off_ms)
    if (st + 1 === lateStep) applyLate(cond.late_gain.edges);
    const bin = binOfStep[st];
    for (let q = 0; q < f.length; q++) { const i = f[q];
      const ps = poolOf.get(i); if (ps && bin >= 0) for (const p of ps) pb[p * nb + bin]++;
      const w = watch.get(i); if (w !== undefined) { if (first[w] < 0) first[w] = st; if (bin >= 0) cb[w * nb + bin]++; } }
  });
  simMs += driveMs;
  if (lateStep > 0) applyGains(group.edge_gain, group.syn_floor);   // restore the group's graph for the next condition
  const c2 = b.spikeCount;
  const rest = (i) => c1[i] - c0[i], drv = (i) => c2[i] - c1[i];
  const poolRec = Object.fromEntries(pools.map(([k, ix], p) => { let r = 0, d = 0, nd = 0; for (const i of ix) { r += rest(i); d += drv(i); if (drivenSet.has(i)) nd++; }
    return [k, { n: ix.length, n_driven: nd, rest_spikes: r, drive_spikes: d, evoked_hz_per_cell: ix.length ? d / ix.length / (driveMs / 1000) - r / ix.length / (restMs / 1000) : null,
      bins: nb > 1 ? Array.from(pb.subarray(p * nb, (p + 1) * nb)) : undefined }]; }));
  const cellRec = Object.fromEntries(cells.map(([k, ix]) => [k, Array.from(ix, (i) => { const w = watch.get(i);
    return { i, rest: rest(i), drive: drv(i), first_ms: first[w] < 0 ? null : first[w] * dt, bins: nb > 1 ? Array.from(cb.subarray(w * nb, (w + 1) * nb)) : undefined, driven: drivenSet.has(i) || undefined }; })]));
  // input delivered by this condition's driven (non-background) sources to the target cells
  let inputRec;
  if (inputTargets.length && drivenSet.size) {
    const wv = effW(), sv = effSign(), tgt = new Map(); inputTargets.forEach(([, ix], t) => ix.forEach((i, j) => tgt.set(i, [t, j])));
    const acc = inputTargets.map(([, ix]) => ({ exc: new Float64Array(ix.length), inh: new Float64Array(ix.length) }));
    for (const s of drivenSet) { const sp = drv(s); if (!sp) continue;   // condition drives only (cue cells count even when they also carry background)
      for (let k = ip[s]; k < ip[s + 1]; k++) { const tj = tgt.get(IX[k]); if (!tj) continue; const v = sp / (driveMs / 1000) * wv[k] * sv[s];
        if (v >= 0) acc[tj[0]].exc[tj[1]] += v; else acc[tj[0]].inh[tj[1]] -= v; } }
    inputRec = Object.fromEntries(inputTargets.map(([k], t) => [k, { exc: Array.from(acc[t].exc), inh: Array.from(acc[t].inh) }]));
  }
  const sparseRec = sparseCells.length ? Object.fromEntries(sparseCells.map(([k, ix]) => { const ii = [], cc = []; for (const i of ix) { const d = drv(i); if (d > 0) { ii.push(i); cc.push(d); } } return [k, { n: ix.length, i: ii, c: cc }]; })) : undefined;
  let srcN = 0, srcSp = 0; for (const s of drivenSet) { srcN++; srcSp += drv(s); }
  let global = 0, globalFixed = 0, globalFixedRest = 0;
  for (let i = 0; i < N; i++) { if (!drivenSet.has(i)) global += drv(i); if (!globalExclude[i]) { globalFixed += drv(i); globalFixedRest += rest(i); } }
  out.write({ exp: M.name, method: group.id, index: gi, stim: cond.id, seed, gain: 1, tag: null, manifest_sha: mSha, panel_sha: panelSha,
    graph: G.src === 'native' ? 'native' : G.src.split('/').pop(), background: M.background || 'none', windows_ms: W, bins_ms: R.bins_ms,
    group_meta: group.meta, cond_meta: cond.meta, model: group.model, n_gain_edges: (group.edge_gain || []).length, n_floor_edges: model.nFloor || undefined,
    pools: poolRec, cells: cellRec, sparse: sparseRec, input: inputRec, sources: { n: srcN, drive_hz: srcN ? srcSp / srcN / (driveMs / 1000) : null }, global_nondriven_drive_spikes: global,
    global_fixed: R.global_exclude ? { drive_spikes: globalFixed, rest_spikes: globalFixedRest } : undefined,
    group_background: group.background_drives ? group.background_drives.map((d) => d.rate) : undefined });
  nRec++;
}

const T1 = Date.now();
for (let a = 0; a < items.length;) {
  const gi = items[a][0]; let z = a; while (z < items.length && items[z][0] === gi) z++;
  const group = M.groups[gi], conds = items.slice(a, z).map(([, ci]) => group.conditions[ci]);
  applyModel(group.model);
  applyGains(group.edge_gain, group.syn_floor);
  bg = bgOf(group);
  for (const seed of (group.seeds && !A.seeds ? group.seeds : seeds)) {   // group.seeds: per-group seed list (e.g. one seed per random lesion)
    const t0 = Date.now(), b = model.brain(seed, bg);
    if (group.oa_release) applyOA(b, group.oa_release);
    run(b, settleMs); const c0 = Uint32Array.from(b.spikeCount);
    run(b, restMs); const c1 = Uint32Array.from(b.spikeCount); simMs += settleMs + restMs;
    const snap = conds.length > 1 ? model.snapshot(b) : null;
    conds.forEach((cond, k) => { if (k) model.restore(b, snap); runCondition(b, cond, seed, group, c0, c1, gi); });
    if (!A.quiet) console.error(`${group.id} seed ${seed}: ${conds.length} conditions, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  }
  out.flush?.();
  a = z;
}
const runS = (Date.now() - T1) / 1000;
console.log(stringifyRounded({ out: out.path, manifest: A.manifest, manifest_sha: mSha, items: items.length, records: nRec, min_syn: minSyn, sim_s: simMs / 1000,
  setup_s: (T1 - T0) / 1000, run_s: runS, wall_per_sim_s: simMs ? runS / (simMs / 1000) : null }));
