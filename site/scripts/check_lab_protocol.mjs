// Replay archived trials through the live lab's protocol module (src/three-cue-protocol.js) and
// confirm the spike counts and body poses match the recordings made by three_cue_trial.mjs.
// From site/: node scripts/check_lab_protocol.mjs ../results/three_cue_fixed_food/native-701-blank [...]
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import { loadGraph } from './graph.mjs';
import { loadAll, loadNeuromod } from './lib_node.mjs';
import { allocBrainMemory, attachBrain, attachEyes } from '../src/brainsetup.js';
import { parseFlyVis } from '../src/flyvis.js';
import { FlyAgent } from '../src/sim/fly.js';
import { DEFAULT_ENV } from '../src/sim/world.js';
import { ThreeCueTrial, maskIndices, prepareEnv } from '../src/three-cue-protocol.js';

const json = name => JSON.parse(fs.readFileSync(name));
const bytes = name => Uint8Array.from(fs.readFileSync(name)).buffer;
const hash = data => createHash('sha256').update(data).digest('hex');
const maskFile = name => ['three_cue_masks', 'benchmark_masks'].map(folder => `../config/${folder}/${name}.json`)
  .find(file => fs.existsSync(file));
const mj = await loadMujoco();
const size = new Float32Array(bytes('public/data/neuron_size.bin'));
const sign = new Float32Array(bytes('public/data/ntsign.bin'));
const opts = json('public/data/brain_params.json');
const vision = {
  model: parseFlyVis(bytes('public/vision/flyvis.bin'), json('public/vision/flyvis.json'), json('public/vision/flyvis_inputs.json')),
  map: json('public/vision/flyvis_map.json'),
};
let failures = 0;

for (const dir of process.argv.slice(2)) {
  const archived = json(path.join(dir, 'trial.json'));
  const { cue, seed, lesion, state = 'baseline' } = archived;
  const spec = archived.graphSpec ?? archived.wiring;
  if (!['native', 'global'].includes(spec) && !archived.graphSpec) throw Error(`${dir}: unknown graph`);
  const data = loadAll();
  data.superclass = data.sc;
  const graph = loadGraph(spec === 'global' ? 'public/data/nulls/global.u16' : spec, data);
  data.indices = graph.indices;
  data.weights = graph.weights;
  const mask = lesion === 'intact' ? { name: 'intact', body_ids: [] } : json(maskFile(lesion));
  const mem = allocBrainMemory(data, size, sign, opts, 1, vision);
  const brain = await attachBrain(fs.readFileSync('public/lif.wasm'), mem, 0, data, seed);
  const env = prepareEnv(structuredClone(DEFAULT_ENV));
  const fly = new FlyAgent({
    mj, flyXML: fs.readFileSync('public/body/fly_physics.xml', 'utf8'), env, data,
    bodymap: data.bodymap, gait: json('public/body/gait.json'), brain, brainOpts: opts,
    flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: 150 },
    seed, sex: 'm', mode: 'descending', neuromod: loadNeuromod(),
  });
  const trial = new ThreeCueTrial({ fly, env, data, mem, cue, seed, silenced: maskIndices(mask, data), state, hash,
    directions: ['L', 'R'].flatMap(s => vision.map.eyes[s].dirs) });
  const started = Date.now();
  while (!trial.done) trial.step();
  trial.finish();
  fly.dispose();
  const counts = hash(trial.bins) === hash(gunzipSync(fs.readFileSync(path.join(dir, 'counts.u8.gz'))));
  const poses = trial.poses.length === archived.poses.length &&
    archived.poses.every((p, i) => Object.keys(p).every(k => JSON.stringify(p[k]) === JSON.stringify(trial.poses[i][k])));
  const retina = !archived.retina || JSON.stringify(archived.retina) === JSON.stringify(trial.retina);
  const edges = (archived.cut_edges ?? 0) === trial.cutEdges;
  const ok = counts && poses && retina && edges;
  if (!ok) failures++;
  console.log(`${ok ? 'match' : 'DIFFERS'} ${dir} · counts ${counts} · poses ${poses} · retina ${retina} · cut edges ${edges} · ${((Date.now() - started) / 1000).toFixed(0)} s`);
}
process.exit(failures ? 1 : 0);
