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

import { loomCues, pursuitCues, protocol, retinalScreen } from './retinal_benchmarks.mjs';

const [root, graphSpec, seedText, cue, maskPath, state = 'baseline'] = process.argv.slice(2);
const seed = Number(seedText);
const pulse = cue === 'pulse' || cue === 'pulseBlank';
const visual = [...loomCues, ...pursuitCues].includes(cue);
if (!(state === 'baseline' || (state === 'courtshipProxy' && pursuitCues.includes(cue)))) throw Error('Invalid state');
if (!root || !graphSpec || !Number.isSafeInteger(seed) || seed < 1 ||
    !['loom', 'female', 'food', 'blank', 'pulse', 'pulseBlank', ...loomCues, ...pursuitCues].includes(cue)) {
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
const graphHashes = { weights_sha256: hash(data.weights), indices_sha256: hash(data.indices) };
let wiring = graphSpec === 'native' ? 'native' : path.basename(graph.src);
if ((pulse || visual) && !['native', 'global'].includes(graphSpec)) {
  wiring += '-' + hash(JSON.stringify(graphHashes)).slice(0, 16);
}
const requested = new Set(mask.body_ids.map(String));
const silenced = [];
if (requested.size) {
  for (let i = 0; i < data.N; i++) if (requested.has(String(data.bodyIds[i]))) silenced.push(i);
}
if (silenced.length !== mask.body_ids.length) throw Error('Missing or duplicate lesion body IDs');
const trialKey = [wiring, seed, cue];
if (mask.name !== 'intact') trialKey.push(mask.name);
if (state !== 'baseline') trialKey.push(state);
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
const start = pulse || visual ? 0 : onset - 1000;
const end = onset + (pulse ? 6000 : visual ? Math.ceil(protocol(cue, 0).offset / binMs) * binMs + 1000 : 1000);
const stateIndices = state === 'courtshipProxy' ? data.meta.types.flatMap((v,i) => /^pC1_/.test(v) ? [i] : []) : [];
if (state === 'courtshipProxy') {
  if (!stateIndices.length) throw Error('Empty proxy population');
  env.stateDrive = {indices: stateIndices, hz: 100};
}
const retina = [], directions = ['L','R'].flatMap(s => vision.map.eyes[s].dirs);
if (visual) env.retinalScreen = lum => {
  const ms = fly.t - onset;
  const frame = retinalScreen(cue, directions, lum, ms);
  if (retina.at(-1)?.ms !== ms) retina.push({...frame, luminance_sha256: hash(lum)});
};
if (pulse) env.vinegarPulse = { strength: 0, rates: { left: {}, right: {} } };
const driveLog = [];
const gammaBodyIds = pulse
  ? data.meta.types.flatMap((type, i) => /^KCg(?:-|$)/.test(type) ? [String(data.bodyIds[i])] : [])
  : [];
if (pulse && !gammaBodyIds.length) throw Error('Empty gamma Kenyon-cell population');
const width = data.N;
const bins = new Uint8Array((end - start) / binMs * width);
const previous = new Uint32Array(data.N);
const poses = [];
const foodSource = { x: 2, y: 0 }; // cm in arena coordinates, shared across all runs
const bearing = seed % 2 ? 0.6 : -0.6;
fs.mkdirSync(root, { recursive: true });
const tmp = fs.mkdtempSync(path.join(root, '.trial-'));
const poseStream = visual || pulse ? path.join(tmp, 'poses.ndjson') : process.env.THREE_CUE_POSE_STREAM;
const context = {
  cue, wiring, seed, lesion: mask.name, mujoco: mj.mj_versionString(),
};
const capture = poseStream && captureFlyPoses(poseStream, fly, context);
const mirror = process.env.THREE_CUE_POSE_STREAM && poseStream !== process.env.THREE_CUE_POSE_STREAM &&
  captureFlyPoses(process.env.THREE_CUE_POSE_STREAM, fly, context);
let target;
for (let t = 0; t <= end; t++) {
  if (t === start) previous.set(brain.spikeCount);
  if (t >= start && (t - start) % binMs === 0) {
    const state = fly.state();
    poses.push({ ms: t - onset, xyz_cm: state.pos, yaw_rad: yaw(), behavior: fly.behavior(state),
      alive: fly.alive, takeoffs: fly.flights, jumps: fly.jumps, court: fly.cmd?.court ?? 0, jumpT: fly.motor.jumpT });
    if (t > start) {
      const offset = ((t - start) / binMs - 1) * width;
      for (let i = 0; i < width; i++) {
        const n = brain.spikeCount[i] - previous[i];
        if (n < 0 || n > 255) throw Error('Invalid 50 ms count');
        bins[offset + i] = n;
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
  if (capture && t % 25 === 0) {
    capture(t - onset, target);
    if (mirror) mirror(t - onset, target);
  }
  if (t < end) fly.step();
}
if (silenced.length && !cutEdges) throw Error('Lesion removed no effective edges');
for (const i of silenced) {
  if (delivered.subarray(data.indptr[i], data.indptr[i+1]).some(w => w !== 0)) {
    throw Error('Lesioned outgoing transmission was restored during the trial');
  }
}
fly.dispose();
if ((visual || pulse) && poseStream) {
  fs.writeFileSync(path.join(tmp, 'poses.ndjson.gz'), gzipSync(fs.readFileSync(poseStream)));
  fs.unlinkSync(poseStream);
}
fs.writeFileSync(path.join(tmp, 'counts.u8.gz'), gzipSync(bins));
fs.writeFileSync(path.join(tmp, 'trial.json'), JSON.stringify({
  benchmark: pulse ? 'vinegar' : loomCues.includes(cue) ? 'looming' : pursuitCues.includes(cue) ? 'pursuit' : undefined,
  graphSpec, graphDrawSeed: process.env.BENCHMARK_DRAW_SEED ? Number(process.env.BENCHMARK_DRAW_SEED) : null,
  state, stateDrive: {hz: env.stateDrive?.hz || 0, startMs: -onset, endMs: end-onset,
    bodyIds: stateIndices.map(i => String(data.bodyIds[i]))},
  ...(visual ? {retina, countPopulation: 'all', visualPath: 'FlyVis retinal columns and photoreceptors',
    directVisualPopulationIndices: fly.fv.pairs.flatMap(p => Array.from(p.neuron)).filter(i => ['LPLC2','LC10a'].includes(data.meta.types[i]))} : {}),
  wiring, seed, cue, onset, binMs, N: data.N, shape: [(end-start)/binMs, width], firstBinStartMs: start-onset,
  ...(pulse ? { countPopulation: "all", gammaBodyIds, driveLog } : {}),
  lesion: mask.name, lesion_body_ids: mask.body_ids, lesion_onset_ms: onset, lesion_method: "zero outgoing effective weights", cut_edges: cutEdges,
  indices_sha256: hash(data.indices), counts_sha256: hash(bins),
  weights_sha256: hash(data.weights), neuron_ids_sha256: hash(data.bodyIds),
  ...(pulse || visual ? {} : { bearing, target, foodSource }), poses, mujoco: mj.mj_versionString(),
}, null, 2));
fs.renameSync(tmp, out);
console.log(out);
