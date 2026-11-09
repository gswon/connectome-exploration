// Autoresearch harness: one headless closed-loop run (LIF brain + MuJoCo body), same setup as
// scripts/nulls_record_actions.mjs, with an arbitrary wiring condition.
// Usage: node scripts/autoresearch/sim.mjs <out_prefix> <scenario> <seed> <secs> [cond_dir]
//   cond_dir (optional) holds any of: indices.u32 (rewired targets, same row order),
//   weights.u16 (synapse counts), edgegain.f32 (per-edge delivered-weight multiplier).
// Writes <out_prefix>.spikes.u32 (per-neuron spike counts) and <out_prefix>.json (timeline, timing).
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadAll, loadNeuromod } from '../lib_node.mjs';
import { FlyAgent } from '../../src/sim/fly.js';
import { DEFAULT_ENV } from '../../src/sim/world.js';
import { allocBrainMemory, attachBrain, attachEyes } from '../../src/brainsetup.js';
import { parseFlyVis } from '../../src/flyvis.js';

const [outPrefix, scenario = 'nearodor', seedArg = '1', secsArg = '2', condDir = ''] = process.argv.slice(2);
const SEED = Number(seedArg), SECS = Number(secsArg), WINDOW = 50;
const t0 = Date.now();
const D0 = loadAll();
const rd = (p, T, E = D0.E) => { const b = fs.readFileSync(p); const a = new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); if (E !== null && a.length !== E) throw new Error(`${p}: ${a.length} != ${E}`); return a; };
const size = new Float32Array(fs.readFileSync('public/data/neuron_size.bin').buffer.slice(0));
const sign = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
const gait = JSON.parse(fs.readFileSync('public/body/gait.json'));
const flyXML = fs.readFileSync('public/body/fly_physics.xml', 'utf8');
const calib = JSON.parse(fs.readFileSync('public/data/brain_params.json'));
const fb = fs.readFileSync('public/vision/flyvis.bin');
const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))), map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
const mj = await loadMujoco();

const over = {}; const opts = { ...calib };
if (condDir) {
  const f = (n) => `${condDir}/${n}`;
  // a full replacement CSR (indptr.u32 present) may change the edge count; otherwise rows are aligned with graph_w3.bin
  let E = D0.E;
  if (fs.existsSync(f('indptr.u32'))) { over.indptr = rd(f('indptr.u32'), Uint32Array, D0.N + 1); E = over.indptr[D0.N]; over.E = E; }
  if (fs.existsSync(f('indices.u32'))) over.indices = rd(f('indices.u32'), Uint32Array, E);
  if (fs.existsSync(f('weights.u16'))) over.weights = rd(f('weights.u16'), Uint16Array, E);
  if (fs.existsSync(f('edgegain.f32'))) opts.edgeGain = rd(f('edgegain.f32'), Float32Array, E);
  if (over.indptr && !(over.indices && over.weights)) throw new Error('indptr.u32 needs indices.u32 and weights.u16');
}
const D = { ...D0, ...over }; const data = { ...D, superclass: D.sc };
const env = structuredClone(DEFAULT_ENV);
let pos = [0, 0]; const yaw = 0;
if (scenario === 'onfood') pos = [env.food[0].x - 0.05, env.food[0].y];
if (scenario === 'nearodor') pos = [0, 0.6];
const mem = allocBrainMemory(data, size, sign, opts, 1, vision);
const brain = await attachBrain(fs.readFileSync('public/lif.wasm'), mem, 0, data, SEED);
const flyvis = { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: 150 };
const fly = new FlyAgent({ mj, flyXML, env, data, size, sign, bodymap: D.bodymap, gait, pos, yaw, mode: 'descending', brainOpts: opts, neuromod: loadNeuromod(), vision: true, brain, flyvis });
const yawOf = (fl) => Math.atan2(fl.mjd.xmat[fl.bid.thorax * 9 + 3], fl.mjd.xmat[fl.bid.thorax * 9]);
const tSetup = Date.now(); const timeline = []; let threat = null; const prev = new Uint32Array(D.N);
for (let s = 1; s <= SECS * 1000; s++) {
  if (scenario === 'threat') {
    const a0 = 500, dur = 700;
    if (s === a0) threat = { p: fly.state().pos, a: yawOf(fly) + 0.6 };
    const u = Math.min(1, Math.max(0, (s - a0) / dur)), k = u * u;
    env.threat = threat && s < a0 + dur + 600 ? { x: threat.p[0] + Math.cos(threat.a) * (3 * (1 - k) + 0.3 * k), y: threat.p[1] + Math.sin(threat.a) * (3 * (1 - k) + 0.3 * k), z: 1.6 * (1 - k) + 0.45 * k } : null;
  }
  fly.step();
  if (s % WINDOW) continue;
  const st = fly.state(), sc = fly.brain.spikeCount; let active = 0;
  for (let i = 0; i < D.N; i++) if (sc[i] !== prev[i]) active++;
  prev.set(sc);
  timeline.push([s, fly.behavior(st), +st.pos[0].toFixed(4), +st.pos[1].toFixed(4), +yawOf(fly).toFixed(4), active]);
}
fs.writeFileSync(`${outPrefix}.spikes.u32`, Buffer.from(new Uint32Array(fly.brain.spikeCount).buffer));
fs.writeFileSync(`${outPrefix}.json`, JSON.stringify({ scenario, seed: SEED, secs: SECS, cond: condDir, setup_s: (tSetup - t0) / 1000, sim_s: (Date.now() - tSetup) / 1000, timeline }));
console.log(`done setup=${((tSetup - t0) / 1000).toFixed(1)}s sim=${((Date.now() - tSetup) / 1000).toFixed(1)}s`);
