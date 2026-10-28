// Newer-approach: headless closed-loop runs of one fly under native vs null weights (same seed, same
// scenario), recording which neurons fire during each behaviour label ("action").
// Setup mirrors scripts/run_fly.mjs. Writes public/data/nulls/actions.json.
// Usage: node scripts/nulls_record_actions.mjs [secs=3] [conditions=native,strength,histogram] (any name in public/data/nulls) [scenarios=nearodor,onfood,threat,default]
// A condition may carry a noise seed, e.g. native@8: same weights, different noise (the seed-to-seed baseline).
// Results are merged into an existing actions.json, keyed scenario/condition.
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadAll, loadNeuromod } from './lib_node.mjs';
import { FlyAgent } from '../src/sim/fly.js';
import { DEFAULT_ENV } from '../src/sim/world.js';
import { allocBrainMemory, attachBrain, attachEyes } from '../src/brainsetup.js';
import { parseFlyVis } from '../src/flyvis.js';

const [secsArg = '3', condArg = 'native,strength,histogram', scenArg = 'nearodor,onfood,threat,default'] = process.argv.slice(2);
const SECS = Number(secsArg), WINDOW = 50, TOP = 1500, DEFAULT_SEED = 7;
const conditions = condArg.split(','), scenarios = scenArg.split(',');

const D0 = loadAll();
const size = new Float32Array(fs.readFileSync('public/data/neuron_size.bin').buffer.slice(0));
const sign = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
const gait = JSON.parse(fs.readFileSync('public/body/gait.json'));
const flyXML = fs.readFileSync('public/body/fly_physics.xml', 'utf8');
const calib = JSON.parse(fs.readFileSync('public/data/brain_params.json'));
const fb = fs.readFileSync('public/vision/flyvis.bin');
const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))), map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
const mj = await loadMujoco();

const readArr = (path, T) => { const b = fs.readFileSync(path); const a = new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); if (a.length !== D0.E) throw new Error(`${path}: ${a.length} != ${D0.E}`); return a; };
// weight surrogates ship <cond>.u16; topology surrogates ship <cond>.dst.u32 (rewired targets, same row order, native weights)
function graphFor(cond) {
  const f = (ext) => `public/data/nulls/${cond}.${ext}`;
  if (cond === 'native') return {};
  if (fs.existsSync(f('dst.u32'))) return { indices: readArr(f('dst.u32'), Uint32Array) };
  return { weights: readArr(f('u16'), Uint16Array) };
}

const yawOf = (fly) => Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]);

async function run(condSpec, scenario) {
  const [cond, seedStr] = condSpec.split('@'), SEED = seedStr ? Number(seedStr) : DEFAULT_SEED;
  const D = { ...D0, ...graphFor(cond) }; const data = { ...D, superclass: D.sc };
  const env = structuredClone(DEFAULT_ENV);
  let pos = [0, 0], yaw = 0;
  if (scenario === 'onfood') pos = [env.food[0].x - 0.05, env.food[0].y];
  if (scenario === 'nearodor') pos = [0, 0.6];
  const mem = allocBrainMemory(data, size, sign, calib, 1, vision);
  const brain = await attachBrain(fs.readFileSync('public/lif.wasm'), mem, 0, data, SEED);
  const flyvis = { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: 150 };
  const fly = new FlyAgent({ mj, flyXML, env, data, size, sign, bodymap: D.bodymap, gait, pos, yaw, mode: 'descending', brainOpts: calib, neuromod: loadNeuromod(), vision: true, brain, flyvis });
  const prev = new Uint32Array(D.N), byAction = new Map(), timeline = [];
  let threat = null;
  for (let s = 1; s <= SECS * 1000; s++) {
    if (scenario === 'threat') {   // looming disc from run_fly.mjs, starts at 0.5 s
      const t0 = 500, dur = 700;
      if (s === t0) threat = { p: fly.state().pos, a: yawOf(fly) + 0.6 };
      const u = Math.min(1, Math.max(0, (s - t0) / dur)), k = u * u;
      env.threat = threat && s < t0 + dur + 600 ? { x: threat.p[0] + Math.cos(threat.a) * (3 * (1 - k) + 0.3 * k), y: threat.p[1] + Math.sin(threat.a) * (3 * (1 - k) + 0.3 * k), z: 1.6 * (1 - k) + 0.45 * k } : null;
    }
    fly.step();
    if (s % WINDOW) continue;
    const st = fly.state(), label = fly.behavior(st), sc = fly.brain.spikeCount;
    let a = byAction.get(label);
    if (!a) byAction.set(label, a = { ms: 0, spikes: new Float64Array(D.N) });
    let active = 0;
    for (let i = 0; i < D.N; i++) { const d = sc[i] - prev[i]; if (d) { a.spikes[i] += d; active++; } }
    a.ms += WINDOW; prev.set(sc);
    timeline.push([s, label, +st.pos[0].toFixed(3), +st.pos[1].toFixed(3), +yawOf(fly).toFixed(3), active]);
  }
  const actions = {};
  for (const [label, a] of byAction) {
    const rate = Array.from(a.spikes, (x) => x * 1000 / a.ms);
    const idx = rate.map((r, i) => i).filter((i) => rate[i] > 0).sort((i, j) => rate[j] - rate[i]);
    const scRate = new Array(D0.meta.superclasses.length).fill(0), scN = scRate.slice();
    for (let i = 0; i < D.N; i++) { scRate[D.sc[i]] += rate[i]; scN[D.sc[i]]++; }
    actions[label] = { ms: a.ms, activeNeurons: idx.length, top: idx.slice(0, TOP), topRate: idx.slice(0, TOP).map((i) => +rate[i].toFixed(1)),
      superclassRate: scRate.map((r, k) => +(r / Math.max(scN[k], 1)).toFixed(3)) };
  }
  return { timeline, actions };
}

const OUT = 'public/data/nulls/actions.json';
const out = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT)) : { secs: SECS, window: WINDOW, seed: DEFAULT_SEED, superclasses: D0.meta.superclasses, runs: {} };
if (out.secs !== SECS) throw new Error(`existing actions.json uses ${out.secs} s runs; rerun with the same duration`);
for (const scenario of scenarios) for (const cond of conditions) {
  const t = Date.now();
  const r = await run(cond, scenario);
  out.runs[`${scenario}/${cond}`] = r;
  fs.writeFileSync(OUT, JSON.stringify(out));   // save after every run so an interrupted batch keeps its progress
  console.log(scenario, cond, `${((Date.now() - t) / 1000).toFixed(1)}s`, Object.entries(r.actions).map(([k, v]) => `${k}:${v.ms}ms/${v.activeNeurons}`).join(' '));
}
fs.writeFileSync(OUT, JSON.stringify(out));
