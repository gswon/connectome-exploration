// Reproducible closed-loop behaviour runs for the adoption review (.conn-agents/tasks/adoption-review-plan.md, R0c / E4).
// Same scenarios as scripts/behavior_report.mjs (which is unchanged), plus: an explicit model artifact (with its edge-gain
// rule), an explicit seed that fixes every random draw in the process (brain noise, controllers, physics helpers: Math.random
// is replaced by a seeded generator), start-position/heading jitter drawn from a separate seed-only stream so that every
// model gets the same starts for the same seed, a sham threat scenario, and one JSON line of defined endpoints per run.
//
//   node scripts/lesion/behavior_pilot.mjs --model ../results/lesion/modelcheck/models/intact.json --seed 1 --scenario forage --out runs.ndjson
//
// Endpoints (sampled every 20 ms):
//   forage / onfood / bitter: reachedFood (labellum-free criterion: body centre within food radius), tReach_ms, eaten (fly.eaten),
//     feedMs (behaviour 'feeding'), tFirstFeed_ms, maxMN9_Hz.
//   threat / threat_sham (identical except the looming object is absent in the sham): escape = a jump, an 'escape jump'/'taking off'
//     label or active flight within [onset, onset + 1300 ms); tEscape_ms from onset; speed and behaviour mix in the 1000 ms before
//     onset and the 1300 ms after it.
//   heat: inHeatMs (body centre inside the hazard radius), tExit_ms (first sample outside after starting inside; null if never),
//     health at the end.
//   all: behaviour time by label, path length, end position, upright (thorax z-axis), jumps, energy, health, wall time.
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadAll, loadNeuromod } from '../lib_node.mjs';
import { FlyAgent } from '../../src/sim/fly.js';
import { DEFAULT_ENV } from '../../src/sim/world.js';
import { allocBrainMemory, attachBrain, attachEyes } from '../../src/brainsetup.js';
import { parseFlyVis } from '../../src/flyvis.js';
import { loadModel } from './model_artifact.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const modelFile = arg('model'), seed = +arg('seed', NaN), only = arg('scenario', ''), outFile = arg('out', '');
if (!modelFile || !Number.isInteger(seed) || seed < 0) { console.error('usage: --model FILE --seed INT [--scenario NAME] [--out FILE]'); process.exit(2); }
const mulberry32 = (a) => () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

const model = loadModel(modelFile);
const D = loadAll(); const data = { ...D, superclass: D.sc };
const size = new Float32Array(fs.readFileSync('public/data/neuron_size.bin').buffer.slice(0)); const sign = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
const params = model.params;
const gait = JSON.parse(fs.readFileSync('public/body/gait.json')); const flyXML = fs.readFileSync('public/body/fly_physics.xml', 'utf8');
const fb = fs.readFileSync('public/vision/flyvis.bin'); const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))), map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
const mj = await loadMujoco(); const wasm = fs.readFileSync('public/lif.wasm');
// the edge gain goes only into the shared graph; FlyAgent's brainOpts never carries it
const mem = allocBrainMemory(data, size, sign, { ...params, edgeGain: model.edgeGain }, 1, vision);
const FVGAIN = +(process.env.FVGAIN || 150), LOOM_MS = +(process.env.LOOM_MS || 700);

const scenarios = {
  forage: { secs: 12, setup: env => [[-0.2, 0.6], 0], note: 'food + vinegar 1.2 cm ahead' },
  onfood: { secs: 4, setup: env => [[env.food[0].x - 0.05, env.food[0].y], 0], note: 'standing on sugar' },
  threat: { secs: 4, setup: env => [[0, 0], 0], threat: 2000, note: 'dark object looms from front-left at 2 s' },
  threat_sham: { secs: 4, setup: env => [[0, 0], 0], threat: 2000, sham: true, note: 'as threat, object absent' },
  heat: { secs: 4, setup: env => [[env.hazards[0].x, env.hazards[0].y], 0], note: 'placed on a hot patch' },
  bitter: { secs: 4, setup: env => [[env.bitterPatches[0].x - 0.05, env.bitterPatches[0].y], 0], note: 'standing on bitter' },
};
const ESC = /taking off|escape jump/;   // fly.behavior labels for jumps; flight is read from fly.flight.active
const names = Object.keys(scenarios).filter(n => !only || n === only);
if (!names.length) { console.error(`unknown scenario ${only}`); process.exit(2); }
for (const name of names) {
  const sc = scenarios[name];
  // starts depend on (seed, scenario) only; all other randomness on (seed, scenario) through Math.random
  const sIdx = Object.keys(scenarios).indexOf(name.replace('_sham', '')), jit = mulberry32(seed * 7919 + sIdx * 104729 + 1);
  const dx = (jit() - 0.5) * 0.1, dy = (jit() - 0.5) * 0.1, dyaw = (jit() - 0.5) * 0.6;
  Math.random = mulberry32(seed * 2654435761 + sIdx * 40503 + 17);
  const env = structuredClone(DEFAULT_ENV); const [p0, yaw0] = sc.setup(env); const pos = [p0[0] + dx, p0[1] + dy], yaw = yaw0 + dyaw;
  const brain = await attachBrain(wasm, mem, 0, data, (seed * 1000003 + sIdx) >>> 0); brain.reset();
  const fly = new FlyAgent({ mj, flyXML, env, data, size, sign, bodymap: D.bodymap, gait, brain, brainOpts: params, neuromod: loadNeuromod(), pos, yaw, vision: true,
    flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: FVGAIN } });
  const counts = {}, pre = {}, post = {}; let maxMN9 = 0, feedMs = 0, tFirstFeed = null, tReach = null, inHeat = 0, tExit = null, wasIn = false;
  let tEscape = null, jumps0 = null, preDist = 0, postDist = 0, lastPos = null; const t0 = Date.now(); let H = null;
  const food = env.food[0], hz = env.hazards[0];
  for (let s = 1; s <= sc.secs * 1000; s++) {
    if (sc.threat) { if (s === sc.threat) { const st = fly.state(); H = { p: st.pos, a: Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]) + 0.6 }; jumps0 = fly.jumps; }
      const u = H ? Math.min(1, (s - sc.threat) / LOOM_MS) : 0, k = u * u;
      env.threat = H && !sc.sham && s < sc.threat + 1300 ? { x: H.p[0] + Math.cos(H.a) * (3 * (1 - k) + 0.3 * k), y: H.p[1] + Math.sin(H.a) * (3 * (1 - k) + 0.3 * k), z: 1.6 * (1 - k) + 0.45 * k } : null; }
    fly.step();
    if (s % 20 === 0) {
      const st = fly.state(); const b = fly.behavior(st); counts[b] = (counts[b] || 0) + 20;
      const step = lastPos ? Math.hypot(st.pos[0] - lastPos[0], st.pos[1] - lastPos[1]) : 0; lastPos = st.pos.slice(0, 2);
      if (b === 'feeding') { feedMs += 20; if (tFirstFeed === null) tFirstFeed = s; }
      maxMN9 = Math.max(maxMN9, fly.motor.mean(D.byType('MN9')));
      if (food && tReach === null && Math.hypot(st.pos[0] - food.x, st.pos[1] - food.y) < food.r) tReach = s;
      if (hz) { const inside = Math.hypot(st.pos[0] - hz.x, st.pos[1] - hz.y) < hz.r; if (inside) inHeat += 20; if (s === 20) wasIn = inside; if (wasIn && !inside && tExit === null) tExit = s; }
      if (sc.threat) {
        if (s >= sc.threat - 1000 && s < sc.threat) { pre[b] = (pre[b] || 0) + 20; preDist += step; }
        if (s >= sc.threat && s < sc.threat + 1300) { post[b] = (post[b] || 0) + 20; postDist += step;
          if (tEscape === null && (ESC.test(b) || fly.flight?.active || fly.jumps > jumps0)) tEscape = s - sc.threat; }
      }
    }
  }
  const st = fly.state();
  const rec = { model: model.id, seed, scenario: name, note: sc.note, secs: sc.secs, start: { pos, yaw },
    settings: { FVGAIN, LOOM_MS, scaffolds: params.scaffolds ?? {}, intrinsic: true, edgeGainEdges: model.edgeGain ? model.artifact.edgeGainCount : 0, edgeGainHash: model.artifact.edgeGainHash ?? null },
    behaviourMs: counts, pathCm: +fly.dist.toFixed(3), end: st.pos.slice(0, 2).map(v => +v.toFixed(3)), upright: +fly.mjd.xmat[fly.bid.thorax * 9 + 8].toFixed(3), jumps: fly.jumps,
    energy: +fly.energy.toFixed(4), health: +fly.health.toFixed(4), eaten: +(fly.eaten * 1000).toFixed(3), feedMs, tFirstFeed_ms: tFirstFeed, maxMN9_Hz: +maxMN9.toFixed(1),
    reachedFood: tReach !== null, tReach_ms: tReach, inHeatMs: hz ? inHeat : null, tExit_ms: tExit,
    ...(sc.threat ? { escape: tEscape !== null, tEscape_ms: tEscape, preMs: pre, postMs: post, preSpeed: +(preDist / 1).toFixed(3), postSpeed: +(postDist / 1.3).toFixed(3) } : {}),
    wall_s: +((Date.now() - t0) / 1000).toFixed(1) };
  const line = JSON.stringify(rec);
  if (outFile) fs.appendFileSync(outFile, line + '\n'); console.log(line);
}
