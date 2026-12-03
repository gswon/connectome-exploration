// E1 + E3 runner: brain-only stimulation of the built panel (config/fullbrain_panel.json) on one graph.
// Plan v2 (.conn-agents/tasks/fullbrain-plan-v2.md) §3 E1/E3 and §7.1, with the lead's decisions of
// 2026-11-12: raw quantities only, one fixed seed list for every graph, plain --gain, background per
// stimulus, windows from the panel (settle unrecorded, rest, drive).
//
// Per (stimulus, seed): reset, settle, rest (baseline), Poisson drive on the stimulus's `driven` set,
// with the stimulus's background on throughout. Every neuron driven in the run (stimulus and
// background) is excluded from that run's readouts. The settle+rest prefix is the same for all
// stimuli of a seed with the same background, so it runs once and the brain state (RNG included) is
// restored from a snapshot before each stimulus; --no-share-rest reruns it per stimulus and gives
// identical records.
//
// Output: one NDJSON line per (graph, stimulus, seed, gain), appended to --out (gzip when it ends in
// .gz); column orders of the array fields go to <out without .gz>.layout.json.
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs, numList, loadPanel, bandSeeds, nativeData, brainAssets, loadGraph, graphInfo, parseGain, makeSelectors, ndjsonOut, argPath, stringifyRounded, AREAS } from './fb_lib.mjs';
import { BrainModel, Readout, run, drivenMask, binRows, groupSizes, rhythmOf } from './fb_brain.mjs';

const USAGE = `node scripts/fullbrain/fb_openloop.mjs --graph native|PATH --out FILE.ndjson[.gz] [options]
  --graph native|PATH   PATH = <dir>/<method>.<index>[.u16|.dst.u32|.json]; whichever of .u16/.dst.u32 exist are applied
  --panel FILE          built panel (default config/fullbrain_panel.json; relative to the start dir, else the repo root)
  --seeds a,b,c         noise seeds (default: panel.seeds = 1101,1102,1103, the same for every graph)
  --band all|N|a,b      native only: descriptive extra seeds from panel.band.seeds (1104-1120), records get band:true
  --gain G              plain number, scales wSyn (default 1)
  --stimuli s1,s2 | --exp E1,E3 | --subset none|all|e3   which stimuli (default: all in the panel)
  --method M --index i --tag T   record labels (method/index default to the sidecar json or the file name)
  --map DIR             also write per-neuron evoked rate, Float32 Hz (NaN = driven): DIR/<method>.<index>.<stim>.s<seed>[.g<gain>][.<tag>].f32
  --resume              skip records already in --out
  --no-share-rest       rerun the settle+rest prefix for every stimulus (verification)
  --settle-ms --rest-ms --drive-ms X   override the panel windows for every stimulus (smoke tests only)`;
const A = parseArgs({ graph: 'native', panel: 'config/fullbrain_panel.json', seeds: '', band: '', gain: '1', out: '', method: '', index: '', tag: '',
  stimuli: '', exp: '', subset: 'all', map: '', resume: false, 'no-share-rest': false, 'settle-ms': '', 'rest-ms': '', 'drive-ms': '', quiet: false }, USAGE);
if (!A.out) throw new Error(`--out is required\n${USAGE}`);
const T0 = Date.now();
const { panel, sha: panelSha } = loadPanel(A.panel);
const D = nativeData(), assets = brainAssets();
const g = loadGraph(A.graph, D, { method: A.method || null, index: A.index === '' ? null : A.index });
const gain = parseGain(A.gain);
const len = (w) => w[1] - w[0], W = panel.windows_ms;
const settleMs = A['settle-ms'] !== '' ? Number(A['settle-ms']) : len(W.settle);
const restMs = A['rest-ms'] !== '' ? Number(A['rest-ms']) : len(W.rest);
const driveOf = (s) => (A['drive-ms'] !== '' ? Number(A['drive-ms']) : s.drive_ms ?? len(W.drive));
const override = A['settle-ms'] !== '' || A['rest-ms'] !== '' || A['drive-ms'] !== '';
const P = panel.protocol;

const seeds = A.seeds ? numList(A.seeds) : panel.seeds;
const band = bandSeeds(A.band, panel, g, seeds);
let stims = panel.stimuli;
if (A.stimuli) stims = A.stimuli.split(',').map((id) => stims.find((s) => s.id === id) || (() => { throw new Error(`unknown stimulus ${id}`); })());
if (A.exp) { const ex = A.exp.split(','); stims = stims.filter((s) => ex.includes(s.exp)); }
if (A.subset === 'none') stims = stims.filter((s) => !s.subset);
else if (A.subset !== 'all') stims = stims.filter((s) => !s.subset || s.subset === A.subset);
if (!stims.length) throw new Error('no stimuli selected');
const bgOf = (s) => (panel.backgrounds[s.background || 'none'] || []).map((b) => ({ ix: panel.pools[b.pool], rate: b.rate_hz }));

const model = await BrainModel.create(D, g, panel, assets);
if (gain !== 1) model.setGain(gain);
const sel = makeSelectors(D, panel), ro = new Readout(D, panel, sel);
const out = ndjsonOut(A.out, { resume: A.resume });
fs.writeFileSync(`${out.path.replace(/\.gz$/, '')}.layout.json`, JSON.stringify({ panel_sha: panelSha, windows_ms: W, protocol: P, ...ro.layout() }, null, 1));
if (A.map) fs.mkdirSync(argPath(A.map), { recursive: true });
const dt = model.o.dt ?? 0.5, binSteps = Math.round(P.bin_ms / dt);
const baseRec = { method: g.method, index: g.index, gain, tag: A.tag || null };
const info = { panel_sha: panelSha, graph: graphInfo(g), protocol_override: override || undefined };
let nRec = 0, simMs = 0;

/** settle (unrecorded) then rest; keeps the rest-window fired lists so each stimulus can bin them with its own mask */
function prefix(b) {
  const t0 = Date.now();
  run(b, settleMs);
  const c0 = Uint32Array.from(b.spikeCount), ev = [];
  run(b, restMs, (f) => ev.push(Int32Array.from(f)));
  simMs += settleMs + restMs;
  return { c0, c1: Uint32Array.from(b.spikeCount), ev, wall: Date.now() - t0 };
}

function driveStim(b, stim, pre, seed, isBand, shared) {
  const t0 = Date.now(), driveMs = driveOf(stim);
  b.setDrive(stim.driven, stim.rate_hz);
  const mask = drivenMask(b);
  const restBins = Math.floor(restMs / P.bin_ms), driveBins = Math.floor(driveMs / P.bin_ms);
  const rb = Readout.binner(ro, mask, restBins, binSteps);
  for (const f of pre.ev) rb.add(f);
  const db = Readout.binner(ro, mask, driveBins, binSteps);
  const nSteps = Math.round(driveMs / dt), pc = stim.pools ? new Float64Array(nSteps * 6) : null;
  let st = 0;
  run(b, driveMs, (f) => {
    db.add(f);
    if (pc) for (let k = 0; k < f.length; k++) { const i = f[k]; if (!mask[i] && ro.legpoolOf[i] >= 0) pc[st * 6 + ro.legpoolOf[i]]++; }
    st++;
  });
  simMs += driveMs;
  const c2 = b.spikeCount, N = D.N, cRest = new Float64Array(N), cDrive = new Float64Array(N);
  for (let i = 0; i < N; i++) { cRest[i] = pre.c1[i] - pre.c0[i]; cDrive[i] = c2[i] - pre.c1[i]; }
  const { x, ...r } = ro.compute({ cRest, cDrive, restMs, driveMs, mask, topTypes: P.top_types });
  const merge = (restC, driveC, G) => { const a = binRows(restC, G, restBins), d = binRows(driveC, G, driveBins); return a.map((row, k) => [...row, ...d[k]]); };
  const timecourse = { bin_ms: P.bin_ms, rest_bins: restBins, drive_bins: driveBins, area: merge(rb.area, db.area, AREAS.length), legpool: merge(rb.leg, db.leg, 6) };
  const rhythm = pc ? rhythmOf(pc, nSteps, dt, P.rhythm_bin_ms ?? 20, groupSizes(ro.legpoolOf, 6, mask), P.rhythm_start_ms ?? 0) : undefined;
  if (A.map) {
    const name = `${g.method}.${g.index}.${stim.id}.s${seed}${gain !== 1 ? `.g${gain}` : ''}${A.tag ? '.' + A.tag : ''}.f32`;
    fs.writeFileSync(path.join(argPath(A.map), name), Buffer.from(Float32Array.from(x).buffer));
  }
  out.write({ exp: stim.exp, ...baseRec, stim: stim.id, seed, band: isBand || undefined, rate_hz: stim.rate_hz, background: stim.background || 'none',
    windows_ms: { settle: [0, settleMs], rest: [settleMs, settleMs + restMs], drive: [settleMs + restMs, settleMs + restMs + driveMs] },
    n_driven: N - r.all.n, ...r, timecourse, rhythm, ...info, wall_ms: Date.now() - t0, prefix_wall_ms: pre.wall, prefix_shared: shared });
  nRec++;
  if (!A.quiet) console.error(`${g.method}.${g.index} ${stim.id} seed ${seed}: ${((Date.now() - t0) / 1000).toFixed(1)} s wall`);
}

const share = !A['no-share-rest'], T1 = Date.now();
for (const [seed, isBand] of [...seeds.map((s) => [s, false]), ...band.map((s) => [s, true])]) {
  const groups = new Map();   // stimuli sharing one prefix: same background (settle and rest are global)
  for (const s of stims) {
    if (out.has({ exp: s.exp, ...baseRec, seed, stim: s.id })) continue;
    const key = s.background || 'none';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }
  for (const todo of groups.values()) {
    const bg = bgOf(todo[0]);
    if (share) {
      const b = model.brain(seed, bg), pre = prefix(b), snap = todo.length > 1 ? model.snapshot(b) : null;
      todo.forEach((s, k) => { if (k) model.restore(b, snap); driveStim(b, s, pre, seed, isBand, true); });
    } else for (const s of todo) { const b = model.brain(seed, bg); driveStim(b, s, prefix(b), seed, isBand, false); }
  }
  out.flush();
}
const runS = (Date.now() - T1) / 1000;
console.log(stringifyRounded({ done: nRec, out: out.path, graph: graphInfo(g), gain, sim_s: simMs / 1000, setup_s: (T1 - T0) / 1000, run_s: runS, wall_per_sim_s: simMs ? runS / (simMs / 1000) : null }));
