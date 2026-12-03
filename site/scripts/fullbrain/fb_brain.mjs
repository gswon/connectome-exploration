// Brain-only LIF for fb_openloop.mjs: no FlyAgent, no MuJoCo, no eyes. The setup is
// scripts/calib_eval.mjs makeBrain, the protocol under which public/data/brain_params.json was fitted:
// flyvis-driven optic neurons masked as sensory and left undriven, the fed octopamine tone applied
// once (Neuromod.modulate), and per-stimulus background drive from the panel.
//
// One shared WebAssembly.Memory holds one graph and one brain. A gain change rewrites the graph block
// in place; a new seed builds a fresh LIFWasm at the same base. Read spike counts through copies
// (Uint32Array.from), never through two live brains (see calib_eval.mjs `sim`).
import { BRAIN_DEFAULTS, brainScales, applyClassPhysiology, modulatorySign, typeGains } from '../../src/brainmodel.js';
import { graphBytes, brainBytes, writeGraph, LIFWasm } from '../../src/lifwasm.js';
import { DEFAULTS as LIF_DEFAULTS } from '../../src/lif.js';
import { Neuromod } from '../../src/sim/neuromod.js';
import { poolMetrics } from '../../src/exp/pools.js';
import { AREAS, LEG_ORDER } from './fb_lib.mjs';
import fs from 'node:fs';

export class BrainModel {
  static async create(D, graph, panel, assets) {
    const m = new BrainModel(D, panel, assets);
    const pages = Math.ceil((graphBytes(D.N, D.E) + brainBytes(D.N) + (8 << 20)) / 65536);
    m.mem = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
    m.inst = (await WebAssembly.instantiate(assets.wasm, { env: { memory: m.mem } })).instance;
    m.setGraph(graph);
    return m;
  }
  constructor(D, panel, assets) {
    this.D = D; this.panel = panel;
    const calib = JSON.parse(fs.readFileSync(panel.model?.params || 'public/data/brain_params.json'));
    this.o0 = { ...BRAIN_DEFAULTS, ...calib };
    const base = { ...D, superclass: D.sc };
    const { inScale, sensoryMask } = brainScales(base, assets.size, this.o0);
    if (panel.model?.vision_mask !== false) for (const sd of ['L', 'R']) for (const [i] of assets.flyvisMap.eyes[sd].pairs) sensoryMask[i] = 1;
    this.inScale = inScale; this.sensoryMask = sensoryMask;
    this.preSign = modulatorySign(base, assets.sign, this.o0);   // depends on types/transmitters only, not on the graph
    this.outScale = typeGains(base, this.o0);
    this.gain = 1;
  }
  /** swap the graph (weights and/or targets) and rewrite the graph block at the current gain */
  setGraph(g) { this.graph = g; this.data = { ...this.D, weights: g.weights, indices: g.indices, superclass: this.D.sc }; this.setGain(this.gain); }
  /** one scalar on wSyn (the fixed gain grid of plan v2); rewrites the graph block */
  setGain(gain) {
    this.gain = gain; this.o = { ...this.o0, wSyn: this.o0.wSyn * gain };
    this.G = writeGraph(this.mem, 1024, this.data, { ...LIF_DEFAULTS, ...this.o }, this.inScale, this.sensoryMask, this.preSign, this.outScale);
    this.base = (this.G.end + 4095) & ~4095;
  }
  /** a fresh brain for one noise seed: class physiology, the static fed OA tone, then the background [{ix, rate}] */
  brain(seed, background = []) {
    const b = new LIFWasm({ instance: this.inst, memory: this.mem, graph: this.G, base: this.base, N: this.D.N, params: this.o, seed });
    applyClassPhysiology(b, this.data, this.o);
    if (this.o.neuromod && (this.panel.model?.neuromod ?? 'static-fed') === 'static-fed') new Neuromod(this.data, b, { minSyn: this.o.minSyn }).modulate();
    for (const { ix, rate } of background) b.setDrive(ix, rate);
    return b;
  }
  /** the complete dynamic state of brain b (its memory block holds the RNG, rings and driven list) */
  snapshot(b) { return { bytes: new Uint8Array(this.mem.buffer, b.hdr, b.end - b.hdr).slice(), t: b.t, driven: [...b.drivenSet] }; }
  restore(b, s) { new Uint8Array(this.mem.buffer, b.hdr, s.bytes.length).set(s.bytes); b.t = s.t; b.drivenSet = new Set(s.driven); b._drivenDirty = true; }
}

/** run ms of simulated time; onStep(firedList) after every 0.5 ms kernel step */
export function run(b, ms, onStep = null) {
  const n = Math.round(ms / b.p.dt);
  for (let s = 0; s < n; s++) { const f = b.step(); if (onStep) onStep(f, s); }
  return n;
}
/** boolean mask of every neuron with drive > 0 (stimulus and background): excluded from readouts */
export function drivenMask(b) { const m = new Uint8Array(b.N); for (const i of b.drivenSet) m[i] = 1; return m; }

/** Readout layout for one built panel. Raw quantities only (plan v2 §7.1): spike counts and sizes per
 *  pool, area, superclass and leg pool, the E3 excess sums, time-course counts. Contrasts, selectivity,
 *  ranks, shares and T are the stats script's. */
export class Readout {
  constructor(D, panel, sel) {
    this.D = D; this.sel = sel; const N = D.N;
    this.area = sel.area(); this.sc = D.sc; this.legpoolOf = sel.legpoolOf;
    const tIx = new Map(); this.typeOf = new Int32Array(N);
    for (let i = 0; i < N; i++) { const t = D.meta.types[i]; if (!tIx.has(t)) tIx.set(t, tIx.size); this.typeOf[i] = tIx.get(t); }
    this.typeNames = [...tIx.keys()]; this.nTypes = tIx.size;
    this.pools = Object.entries(panel.pools).map(([k, ix]) => [k, Int32Array.from(ix)]);
    this.U = Int32Array.from(panel.pools[panel.e3.U]);
    this.Eexcl = new Uint8Array(N); for (const i of panel.e3.E_excluded) this.Eexcl[i] = 1;
  }
  /** column orders of the array fields (written once as <out>.layout.json) */
  layout() {
    return { areas: AREAS.map(([k, l]) => [k, l]), superclasses: this.D.meta.superclasses, legpools: LEG_ORDER, pools: Object.fromEntries(this.pools.map(([k, ix]) => [k, ix.length])),
      units: 'rest_spikes/drive_spikes: spike counts summed over the non-driven members in the window (null when n = 0); n: non-driven members; pos_excess/neg_excess: sum over neurons of max(+-x, 0) with x = drive_spikes/drive_s - rest_spikes/rest_s (Hz); timecourse: spike counts per bin of non-driven neurons' };
  }
  /** binned spike counts of non-driven neurons per area and per leg pool, fed one fired list per step */
  static binner(ro, mask, nBins, binSteps) {
    const A = AREAS.length, area = new Float64Array(A * nBins), leg = new Float64Array(6 * nBins);
    let step = 0;
    return { area, leg, add(fired) {
      const bin = Math.floor(step++ / binSteps); if (bin >= nBins) return;
      for (let k = 0; k < fired.length; k++) { const i = fired[k]; if (mask[i]) continue; area[ro.area[i] * nBins + bin]++; if (ro.legpoolOf[i] >= 0) leg[ro.legpoolOf[i] * nBins + bin]++; }
    } };
  }
  /** a run record's readouts, from per-neuron counts in the rest and drive windows */
  compute({ cRest, cDrive, restMs, driveMs, mask, topTypes = 30 }) {
    const N = this.D.N, rS = restMs / 1000, dS = driveMs / 1000;
    const x = new Float64Array(N);   // per-neuron evoked rate (Hz), NaN = driven
    let nPos = 0, nSpk = 0, nOk = 0, rAll = 0, dAll = 0;
    const exc = { pos: { U: 0, E: 0 }, neg: { U: 0, E: 0 } };
    for (let i = 0; i < N; i++) {
      if (mask[i]) { x[i] = NaN; continue; }
      x[i] = cDrive[i] / dS - cRest[i] / rS;
      nOk++; rAll += cRest[i]; dAll += cDrive[i];
      if (x[i] > 0) nPos++;
      if (cRest[i] + cDrive[i] > 0) nSpk++;
      if (!this.Eexcl[i]) { if (x[i] > 0) exc.pos.E += x[i]; else exc.neg.E -= x[i]; }
    }
    for (const i of this.U) if (!mask[i]) { if (x[i] > 0) exc.pos.U += x[i]; else exc.neg.U -= x[i]; }
    const setCounts = (ix) => { let r = 0, d = 0, n = 0; for (const i of ix) if (!mask[i]) { r += cRest[i]; d += cDrive[i]; n++; }
      return { n, rest_spikes: n ? r : null, drive_spikes: n ? d : null }; };
    const byCode = (codes, K) => { const r = new Float64Array(K), d = new Float64Array(K), n = new Float64Array(K);
      for (let i = 0; i < N; i++) if (!mask[i] && codes[i] >= 0) { const c = codes[i]; r[c] += cRest[i]; d[c] += cDrive[i]; n[c]++; }
      return Array.from(n, (nk, k) => ({ n: nk, rest_spikes: nk ? r[k] : null, drive_spikes: nk ? d[k] : null })); };
    const types = byCode(this.typeOf, this.nTypes);
    const ev = (t) => t.drive_spikes / t.n / dS - t.rest_spikes / t.n / rS;
    const top = types.map((t, k) => [k, t]).filter(([, t]) => t.n).sort((p, q) => ev(q[1]) - ev(p[1])).slice(0, topTypes)
      .map(([k, t]) => [this.typeNames[k], t.n, t.rest_spikes, t.drive_spikes]);
    const all = { n: nOk, rest_spikes: rAll, drive_spikes: dAll };
    return { x, all, n_pos: nPos, n_total_spiking: nSpk, pos_excess: exc.pos, neg_excess: exc.neg,
      pools: Object.fromEntries(this.pools.map(([k, ix]) => [k, setCounts(ix)])),
      area: byCode(this.area, AREAS.length), superclass: byCode(this.sc, this.D.meta.superclasses.length), legpool: byCode(this.legpoolOf, 6), top_types: top };
  }
}

/** binned counts [g * nBins + b] -> [[counts per bin] per group] */
export function binRows(counts, G, nBins) { const out = []; for (let g = 0; g < G; g++) out.push(Array.from(counts.subarray(g * nBins, (g + 1) * nBins))); return out; }
/** per-neuron count of non-driven members of each group */
export function groupSizes(codes, K, mask) { const n = new Float64Array(K); for (let i = 0; i < codes.length; i++) if (!mask[i] && codes[i] >= 0) n[codes[i]]++; return n; }
/** leg-pool rhythm (src/exp/pools.js poolMetrics) from per-step pool spike counts in the drive window */
export function rhythmOf(stepCounts, nSteps, dtMs, binMs, poolSizes, startMs) {
  const binSteps = Math.max(1, Math.round(binMs / dtMs)), n = Math.floor(nSteps / binSteps), L = 6;
  const rate = new Float32Array(n * L);
  for (let b = 0; b < n; b++) for (let l = 0; l < L; l++) {
    let c = 0; for (let k = 0; k < binSteps; k++) c += stepCounts[(b * binSteps + k) * L + l];
    rate[b * L + l] = poolSizes[l] ? c / poolSizes[l] / (binSteps * dtMs / 1000) : 0;
  }
  return poolMetrics({ dtMs: binSteps * dtMs, pools: LEG_ORDER, rate }, { startMs });
}
