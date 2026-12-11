// One lab lane: a spiking MaleCNS brain in a MuJoCo 3.13.0 body, driven through one trial by the
// same protocol code as scripts/three_cue_trial.mjs. Streams body poses, stimulus state and 50 ms
// spike counts to the page.
import loadMujoco from '@mujoco/mujoco';
import { allocBrainMemory, attachBrain, attachEyes } from '../brainsetup.js';
import { parseFlyVis } from '../flyvis.js';
import { FlyAgent } from '../sim/fly.js';
import { DEFAULT_ENV } from '../sim/world.js';
import { applyGraphDraw, connectome } from '../connectome-data.js';
import { ThreeCueTrial, maskIndices, prepareEnv, protocol, trialTiming } from '../three-cue-protocol.js';

const FRAME_MS = 10;
let base = './';
let shared;     // parsed files reused across runs
let run = null; // the trial in progress
let generation = 0; // bumped by every start and stop, so a superseded setup abandons itself

const post = (message, transfer = []) => self.postMessage(message, transfer);
const progress = text => post({ type: 'progress', text });

async function fetchOk(path, kind = 'arrayBuffer') {
  const response = await fetch(new URL(path, base));
  if (!response.ok) throw Error(`${path}: HTTP ${response.status}`);
  return response[kind]();
}

async function loadShared() {
  if (shared) return shared;
  progress('Loading connectome, body and eyes');
  const [meta, neurons, graph, bodymap, size, sign, params, neuromod, fvBin, fvJson, fvInputs, fvMap, flyXML, gait, lif, mj] =
    await Promise.all([
      fetchOk('data/meta.json', 'json'), fetchOk('data/neurons.bin'), fetchOk(`data/graph_w3.bin`),
      fetchOk('data/bodymap.json', 'json'), fetchOk('data/neuron_size.bin'), fetchOk('data/ntsign.bin'),
      fetchOk('data/brain_params.json', 'json'), fetchOk('data/neuromod.json', 'json'),
      fetchOk('vision/flyvis.bin'), fetchOk('vision/flyvis.json', 'json'), fetchOk('vision/flyvis_inputs.json', 'json'),
      fetchOk('vision/flyvis_map.json', 'json'), fetchOk('body/fly_physics.xml', 'text'), fetchOk('body/gait.json', 'json'),
      fetchOk('lif.wasm').then(bytes => WebAssembly.compile(bytes)), loadMujoco(),
    ]);
  if (meta.minWeight !== 3) throw Error('The lab expects graph_w3.bin');
  shared = { meta, neurons, graph, bodymap, size: new Float32Array(size), sign: new Float32Array(sign), params,
    neuromod: { calib: neuromod }, vision: { model: parseFlyVis(fvBin, fvJson, fvInputs), map: fvMap }, flyXML, gait, lif, mj };
  return shared;
}

function bodyList(fly) {
  const { model } = fly;
  return Array.from({ length: model.nbody }, (_, id) => [model.body(id).name, id])
    .filter(([name]) => name !== 'world' && name !== 'threat' && !name.startsWith('proxy'));
}

async function start(config) {
  stop();
  const gen = ++generation;
  const lane = config.lane;
  const s = await loadShared();
  if (gen !== generation) return;
  progress('Building the brain');
  const data = connectome(s.meta, s.neurons, s.graph, s.bodymap);
  data.superclass = data.sc;
  const draw = config.graph || {};
  if (draw.weightsUrl || draw.partnersUrl) progress('Loading wiring ' + config.wiringLabel);
  applyGraphDraw(data, {
    weights: draw.weights || (draw.weightsUrl ? await fetchOk(draw.weightsUrl) : null),
    partners: draw.partners || (draw.partnersUrl ? await fetchOk(draw.partnersUrl) : null),
  });
  const digest = async array => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', array)),
    byte => byte.toString(16).padStart(2, '0')).join('');
  const hashes = { weights_sha256: await digest(data.weights), indices_sha256: await digest(data.indices) };
  if (gen !== generation) return;
  const silenced = maskIndices(config.mask, data);
  const { visual, pulse } = trialTiming(config.cue);
  const mem = allocBrainMemory(data, s.size, s.sign, s.params, 1, s.vision);
  const brain = await attachBrain(s.lif, mem, 0, data, config.seed);
  if (gen !== generation) return;
  const env = prepareEnv(structuredClone(DEFAULT_ENV));
  progress('Compiling MuJoCo');
  const fly = new FlyAgent({
    mj: s.mj, flyXML: s.flyXML, env, data, bodymap: s.bodymap, gait: s.gait, brain, brainOpts: s.params,
    flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: s.vision.map, gain: 150 },
    seed: config.seed, sex: 'm', mode: 'descending', neuromod: s.neuromod,
  });
  const bodies = bodyList(fly);
  const packed = new Float32Array(bodies.length * 7);
  const me = { lane, fly, paused: !!config.paused, stopped: false, wake: null };
  const trial = new ThreeCueTrial({
    fly, env, data, mem, cue: config.cue, seed: config.seed, silenced, state: config.state,
    directions: ['L', 'R'].flatMap(side => s.vision.map.eyes[side].dirs),
    onBin: (index, counts) => post({ type: 'bin', lane, index, ms: (index + 1) * trial.binMs + trial.start - trial.onset,
      counts: counts.slice() }),
  });
  me.trial = trial;
  run = me;
  post({ type: 'ready', lane, bodies: bodies.map(([name]) => name), onset: trial.onset, start: trial.start, end: trial.end,
    binMs: trial.binMs, offsetMs: visual ? protocol(config.cue, 0).offset : pulse ? 3000 : null, cutCandidates: silenced.length,
    retinal: visual ? { columns: s.vision.map.eyes.L.dirs.length } : null, hashes,
    fingerprint: (await digest(new TextEncoder().encode(JSON.stringify(hashes)))).slice(0, 16) });

  const frame = wallMs => {
    const { mjd } = fly, st = fly.state();
    bodies.forEach(([, id], k) => {
      packed.set(mjd.xpos.subarray(3 * id, 3 * id + 3), 7 * k);
      packed.set(mjd.xquat.subarray(4 * id, 4 * id + 4), 7 * k + 3);
    });
    const t = Math.min(trial.t, trial.end), ms = t - trial.onset, threat = env.threat, cue = config.cue;
    const message = {
      type: 'frame', lane, t, ms, wallMs, bodies: packed.slice(),
      center: Array.from(mjd.xpos.subarray(3 * fly.bid.thorax, 3 * fly.bid.thorax + 3)), yaw: trial.yaw(),
      behavior: fly.behavior(st), alive: fly.alive, takeoffs: fly.flights, jumps: fly.jumps, court: fly.cmd?.court ?? 0,
      marker: threat ? [threat.x, threat.y, threat.z] : trial.target && ['food', 'female'].includes(cue) ? [trial.target.x, trial.target.y, 0] : null,
      target: trial.target || null, female: fly.others[0] || null, odor: env.odors[0] || null,
      pulse: env.vinegarPulse ? { strength: env.vinegarPulse.strength, rates: env.vinegarPulse.rates } : null,
      cutEdges: trial.cutEdges,
    };
    if (visual) {
      message.screen = protocol(cue, ms);
      message.luminance = fly.fv.lum.slice();
    }
    post(message);
  };

  try {
    let clock = performance.now();
    while (!trial.done && !me.stopped) {
      if (me.paused) {
        await new Promise(resolve => { me.wake = resolve; });
        clock = performance.now();
        continue;
      }
      const steps = me.single ? 1 : FRAME_MS;
      for (let k = 0; k < steps && !trial.done; k++) trial.step();
      if (me.single) { me.paused = true; me.single = false; }
      const now = performance.now();
      frame((now - clock) / steps);
      clock = now;
      await new Promise(resolve => setTimeout(resolve, 0));
    }
    if (me.stopped) return;
    trial.finish();
    post({ type: 'done', lane, cutEdges: trial.cutEdges, poses: trial.poses });
  } catch (error) {
    post({ type: 'error', lane, message: error.message });
  } finally {
    if (run === me) run = null;
    fly.dispose();
  }
}

function stop() {
  generation++;
  if (!run) return;
  run.stopped = true;
  run.wake?.();
  run = null;
}

self.onmessage = async ({ data: message }) => {
  try {
    if (message.type === 'init') {
      base = message.base;
      await loadShared();
      post({ type: 'loaded', E: new Uint32Array(shared.graph, 0, 2)[1] });
    } else if (message.type === 'start') {
      await start(message.config);
    } else if (message.type === 'pause' && run) {
      run.paused = true;
    } else if (message.type === 'resume' && run) {
      run.paused = false;
      run.wake?.();
    } else if (message.type === 'step' && run) {
      run.single = true;
      run.paused = false;
      run.wake?.();
    } else if (message.type === 'stop') {
      stop();
      post({ type: 'stopped', lane: message.lane });
    }
  } catch (error) {
    post({ type: 'error', lane: message.config?.lane ?? message.lane, message: error.message });
  }
};
