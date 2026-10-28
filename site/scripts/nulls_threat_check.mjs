// Newer-approach: headless check of the sim-time looming threat (FlyAgent.launchThreat) under each
// weight condition. One fly, one process, threats at the given sim times; reports escapes and the
// peak giant-fibre / takeoff-DN rates during each loom.
// Usage: node scripts/nulls_threat_check.mjs [conditions=native,strength,histogram] [secs=7] [threatsMs=2000,5000] [seed=7] [preset]
//   preset: an arena world (src/sim/world.js PRESETS, e.g. foraging) instead of DEFAULT_ENV, started where the arena starts fly 0
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { loadAll, loadNeuromod } from './lib_node.mjs';
import { FlyAgent } from '../src/sim/fly.js';
import { DEFAULT_ENV, PRESETS } from '../src/sim/world.js';
import { allocBrainMemory, attachBrain, attachEyes } from '../src/brainsetup.js';
import { parseFlyVis } from '../src/flyvis.js';

const [condArg = 'native,strength,histogram', secsArg = '7', thArg = '2000,5000', seedArg = '7', presetArg = ''] = process.argv.slice(2);
const D0 = loadAll();
const size = new Float32Array(fs.readFileSync('public/data/neuron_size.bin').buffer.slice(0));
const sign = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
const gait = JSON.parse(fs.readFileSync('public/body/gait.json'));
const flyXML = fs.readFileSync('public/body/fly_physics.xml', 'utf8');
const calib = JSON.parse(fs.readFileSync('public/data/brain_params.json'));
const fb = fs.readFileSync('public/vision/flyvis.bin');
const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))), map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
const mj = await loadMujoco(), wasm = fs.readFileSync('public/lif.wasm');
const threats = thArg.split(',').map(Number);

function weightsFor(cond) {
  if (cond === 'native' || !fs.existsSync(`public/data/nulls/${cond}.u16`)) return D0.weights;   // topology surrogates: native weights
  const b = fs.readFileSync(`public/data/nulls/${cond}.u16`);
  return new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

for (const cond of condArg.split(',')) {
  const data = { ...D0, weights: weightsFor(cond), superclass: D0.sc };
  if (fs.existsSync(`public/data/nulls/${cond}.dst.u32`)) {   // topology surrogates: rewired targets, same row order
    const b = fs.readFileSync(`public/data/nulls/${cond}.dst.u32`);
    data.indices = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  }
  const mem = allocBrainMemory(data, size, sign, calib, 1, vision);
  const brain = await attachBrain(wasm, mem, 0, data, Number(seedArg));
  const P = presetArg && PRESETS[presetArg], env = P ? P.env() : structuredClone(DEFAULT_ENV);
  const st0 = P?.flySpots?.[0] ? [...P.flySpots[0].pos, P.flySpots[0].yaw] : P?.start || [0, 0, 0];
  const fly = new FlyAgent({ mj, flyXML, env, data, size, sign, bodymap: D0.bodymap, gait, pos: [st0[0], st0[1]], yaw: st0[2], id: 0, mode: 'descending', brainOpts: calib, neuromod: loadNeuromod(), vision: true, brain, flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: vision.map, gain: 150 } });
  const rows = [];
  // TYPES=LPLC2,LC4: mean rate (Hz) of those cell types in the 500 ms before vs the 700 ms loom of each threat
  const watch = (process.env.TYPES || '').split(',').filter(Boolean).map((t) => [t, D0.byType(t)]);
  const spikesOf = (ix) => ix.reduce((a, i) => a + brain.spikeCount[i], 0);
  let cur = null, labels = {}; const pendingPre = {};
  for (let s = 1; s <= Number(secsArg) * 1000; s++) {
    for (const r of rows) for (const [t, ix] of watch) {
      if (s === r.at + 700) { r.rates ||= {}; const n = spikesOf(ix); r.rates[t] = { pre: +((r._pre[t][1] - r._pre[t][0]) / ix.length * 2).toFixed(1), loom: +((n - r._pre[t][1]) / ix.length / 0.7).toFixed(1) }; }
    }
    for (const th of threats) if (s === th - 500) for (const [t, ix] of watch) ((pendingPre[th] ||= {})[t] = [spikesOf(ix)]);
    if (threats.includes(s)) { fly.launchThreat(); cur = { at: s, behaviorAtLaunch: fly.behavior(fly.state()), gfMax: 0, toMax: 0, jumps0: fly.jumps, flights0: fly.flights, _pre: pendingPre[s] || {} }; for (const [t, ix] of watch) if (cur._pre[t]) cur._pre[t].push(spikesOf(ix)); rows.push(cur); }
    fly.step();
    if (cur && s - cur.at < 1300) {   // per-step escape-detector state (src/sim/scaffold/plugins/escapeJump.js)
      const m = fly.motor, g = fly.scaffolds.escapeGate;
      cur.gfBurstMax = Math.max(cur.gfBurstMax || 0, m.gfTimes?.length || 0);
      cur.toOverSlowMax = Math.max(cur.toOverSlowMax || 0, (m.cmd.takeoff || 0) / Math.max(1e-6, m.toSlow || 1));
      const gated = g && (fly.t - g.lastTouch < g.params.touchMs || fly.t - g.lastPivot < g.params.pivotMs);
      cur.gatedMs = (cur.gatedMs || 0) + (gated ? 1 : 0);
      if (process.env.WHY) { const st = fly.state(), why = cur.why ||= {};   // which veto signal is up
        for (const [k, v] of Object.entries({ frontTouch: st.frontTouch.left || st.frontTouch.right, nearAhead: st.nearAhead, bodyContact: st.bodyContact.left || st.bodyContact.right,
          avoiding: !!fly.intrinsic?.avoid, grooming: !!fly.cmd?.grooming, pivot: !!fly.motor.pivot })) if (v) why[k] = (why[k] || 0) + 1; }
    }
    if (s % 20 === 0) {
      const b = fly.behavior(fly.state()); labels[b] = (labels[b] || 0) + 20;
      if (cur && s - cur.at < 1300) { cur.gfMax = Math.max(cur.gfMax, fly.motor.cmd.escape || 0); cur.toMax = Math.max(cur.toMax, fly.motor.cmd.takeoff || 0); cur.escaped = fly.jumps > cur.jumps0 || fly.flights > cur.flights0; cur.cause = fly.motor.jumpCause; }
    }
  }
  console.log(JSON.stringify({ cond, jumps: fly.jumps, flights: fly.flights, labelsMs: labels, threats: rows.map(({ jumps0, flights0, _pre, ...r }) => ({ ...r, gfMax: +r.gfMax.toFixed(1), toOverSlowMax: +(r.toOverSlowMax || 0).toFixed(2), toMax: +r.toMax.toFixed(1) })) }));
  fly.dispose?.();
}
