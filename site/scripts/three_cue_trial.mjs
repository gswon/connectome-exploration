// From site/: node scripts/three_cue_trial.mjs <output-root> <native|global> <seed> <loom|female|food|blank|pulse|pulseBlank>
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import { loadGraph } from './graph.mjs';
import { loadAll, loadNeuromod } from './lib_node.mjs';
import { allocBrainMemory, attachBrain, attachEyes } from '../src/brainsetup.js';
import { parseFlyVis } from '../src/flyvis.js';
import { FlyAgent } from '../src/sim/fly.js';
import { DEFAULT_ENV } from '../src/sim/world.js';
import { captureFlyPoses } from './three_cue_pose.mjs';

const [root, graphSpec, seedText, cue, maskPath] = process.argv.slice(2);
const seed = Number(seedText);
const pulse = cue === 'pulse' || cue === 'pulseBlank';
if (!root || !graphSpec || !Number.isSafeInteger(seed) || seed < 1 ||
    !['loom', 'female', 'food', 'blank', 'pulse', 'pulseBlank'].includes(cue)) {
  throw Error('Expected output root, native|global|draw path, positive seed, cue, and optional lesion mask JSON');
}
const json = name => JSON.parse(fs.readFileSync(name));
const bytes = name => Uint8Array.from(fs.readFileSync(name)).buffer;
const hash = data => createHash('sha256').update(data).digest('hex');
const mask = maskPath ? json(maskPath) : { name: 'intact', body_ids: [] };
if (!/^[A-Za-z0-9_]+$/.test(mask.name) || !Array.isArray(mask.body_ids) ||
    (mask.name === 'intact') !== (mask.body_ids.length === 0)) throw Error('Invalid lesion mask');
const manifestPath = path.join(root, 'dry_run.json');
if (fs.existsSync(manifestPath)) {
  const allowed = json(manifestPath).trials.some(t =>
    t.graph === graphSpec && t.seed === seed && t.cue === cue && t.lesion === mask.name);
  if (!allowed) {
    console.log('Skipped by dry-run manifest:', graphSpec, seed, cue, mask.name);
    process.exit(0);
  }
}
const data = loadAll();
data.superclass = data.sc;
const graph = loadGraph(graphSpec === 'global' ? 'public/data/nulls/global.u16' : graphSpec, data);
data.indices = graph.indices;
data.weights = graph.weights;
const wiring = graphSpec === 'native' ? 'native' : path.basename(graph.src);
const requested = new Set(mask.body_ids.map(String));
const silenced = [];
if (requested.size) {
  for (let i = 0; i < data.N; i++) if (requested.has(String(data.bodyIds[i]))) silenced.push(i);
}
if (silenced.length !== mask.body_ids.length) throw Error('Missing or duplicate lesion body IDs');
const trialKey = [wiring, seed, cue];
if (mask.name !== 'intact') trialKey.push(mask.name);
const out = path.join(root, trialKey.join('-'));
if (fs.existsSync(out)) throw Error('Trial already exists: ' + out);
const size = new Float32Array(bytes('public/data/neuron_size.bin'));
const sign = new Float32Array(bytes('public/data/ntsign.bin'));
const opts = json('public/data/brain_params.json');
const vision = {
  model: parseFlyVis(bytes('public/vision/flyvis.bin'), json('public/vision/flyvis.json'), json('public/vision/flyvis_inputs.json')),
  map: json('public/vision/flyvis_map.json'),
};
const mj = await loadMujoco();
const mem = allocBrainMemory(data, size, sign, opts, 1, vision);
const brain = await attachBrain(fs.readFileSync('public/lif.wasm'), mem, 0, data, seed);
const env = structuredClone(DEFAULT_ENV);
Object.assign(env, { obstacles: [], hazards: [], food: [], odors: [], bitterPatches: [] });
env.arena.radius = 6;
const fly = new FlyAgent({
  mj, flyXML: fs.readFileSync('public/body/fly_physics.xml', 'utf8'), env, data,
  bodymap: data.bodymap, gait: json('public/body/gait.json'), brain, brainOpts: opts,
  flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: 150 },
  seed, sex: 'm', mode: 'descending', neuromod: loadNeuromod(),
});
const yaw = () => Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]);
const delivered = new Float32Array(mem.memory.buffer, mem.graph.weights, data.E);
let cutEdges = 0;
const onset = pulse ? 4000 : 2000, binMs = 50;
const start = pulse ? 0 : onset - 1000, end = onset + (pulse ? 6000 : 1000);
if (pulse) env.vinegarPulse = { strength: 0, rates: { left: {}, right: {} } };
const driveLog = [];
const recorded = pulse ? data.meta.types.flatMap((type, i) => /^KCg(?:-|$)/.test(type) ? [i] : []) : null;
const width = recorded ? recorded.length : data.N;
if (!width) throw Error('Empty recorded population');
const bins = new Uint8Array((end - start) / binMs * width);
const previous = new Uint32Array(data.N);
const poses = [];
const foodSource = { x: 2, y: 0 }; // cm in arena coordinates, shared across all runs
const bearing = seed % 2 ? 0.6 : -0.6;
const poseStream = process.env.THREE_CUE_POSE_STREAM;
const capture = poseStream && captureFlyPoses(poseStream, fly, {
  cue, wiring, seed, lesion: mask.name, mujoco: mj.mj_versionString(),
});
let target;
for (let t = 0; t <= end; t++) {
  if (t === start) previous.set(brain.spikeCount);
  if (t >= start && (t - start) % binMs === 0) {
    const state = fly.state();
    poses.push({ ms: t - onset, xyz_cm: state.pos, yaw_rad: yaw(), behavior: fly.behavior(state),
      alive: fly.alive, court: fly.cmd?.court ?? 0, jumpT: fly.motor.jumpT });
    if (t > start) {
      const offset = ((t - start) / binMs - 1) * width;
      for (let col = 0; col < width; col++) {
        const i = recorded ? recorded[col] : col;
        const n = brain.spikeCount[i] - previous[i];
        if (n < 0 || n > 255) throw Error('Invalid 50 ms count');
        bins[offset + col] = n;
      }
      if (pulse) driveLog.push({ binEndMs: t - onset, strength: env.vinegarPulse.strength,
        ratesHz: structuredClone(env.vinegarPulse.rates) });
      previous.set(brain.spikeCount);
    }
  }
  if (t === onset) {
    for (const i of silenced) {
      const row = delivered.subarray(data.indptr[i], data.indptr[i + 1]);
      for (const w of row) if (w !== 0) cutEdges++;
      row.fill(0);
    }
    const [px, py] = poses.at(-1).xyz_cm;
    const a = yaw() + bearing;
    target = cue === 'food' ? foodSource : { x: px + 0.7 * Math.cos(a), y: py + 0.7 * Math.sin(a) };
    if (cue === 'loom') fly.launchThreat({ bearing, loomMs: 700, holdMs: 300 });
    if (cue === 'female') fly.others = [{ ...target, sex: 'f', yaw: a + Math.PI }];
    if (cue === 'food') env.odors = [{ ...target, odor: 'vinegar', strength: 1, sigma: 0.9 }];
  }
  if (pulse) env.vinegarPulse.strength = cue === 'pulse' && t >= onset && t < onset + 3000 ? 1 : 0;
  if (capture && t % 25 === 0) capture(t - onset, target);
  if (t < end) fly.step();
}
if (silenced.length && !cutEdges) throw Error('Lesion removed no effective edges');
for (const i of silenced) {
  if (delivered.subarray(data.indptr[i], data.indptr[i+1]).some(w => w !== 0)) {
    throw Error('Lesioned outgoing transmission was restored during the trial');
  }
}
fly.dispose();
fs.mkdirSync(root, { recursive: true });
const tmp = fs.mkdtempSync(path.join(root, '.trial-'));
fs.writeFileSync(path.join(tmp, 'counts.u8.gz'), gzipSync(bins));
fs.writeFileSync(path.join(tmp, 'trial.json'), JSON.stringify({
  wiring, seed, cue, onset, binMs, N: data.N, shape: [(end-start)/binMs, width], firstBinStartMs: start-onset,
  ...(pulse ? { gammaBodyIds: recorded.map(i => String(data.bodyIds[i])), driveLog } : {}),
  lesion: mask.name, lesion_body_ids: mask.body_ids, lesion_onset_ms: onset, lesion_method: "zero outgoing effective weights", cut_edges: cutEdges,
  indices_sha256: hash(data.indices), counts_sha256: hash(bins),
  weights_sha256: hash(data.weights), neuron_ids_sha256: hash(data.bodyIds),
  ...(pulse ? {} : { bearing, target, foodSource }), poses, mujoco: mj.mj_versionString(),
}, null, 2));
fs.renameSync(tmp, out);
console.log(out);
