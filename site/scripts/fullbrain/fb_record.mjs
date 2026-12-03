// E4 recorder (illustration only, plan §3 E4): headless closed-loop runs of one fly on one graph,
// recording which neurons fire during each behaviour label. Logic and output schema of
// scripts/nulls_record_actions.mjs (actions.json), with the graph from --graph instead of
// public/data/nulls/ and wSyn scaled by a plain --gain. Writes to --out (never to public/data/nulls/),
// merging into an existing file keyed "<scene>/<cond>"; saved after every run.
//
// Additive to the actions.json schema: per action `areaRate` (mean Hz per neuron in each area of
// src/nulls/areas.js), top-level `areas`, and `meta["<scene>/<cond>"] = {graph, gain, seed, panel_sha}`.
import fs from 'node:fs';
import { parseArgs, loadPanel, nativeData, loadGraph, graphInfo, parseGain, argPath, makeFly, AREAS } from './fb_lib.mjs';
import { areaIndex } from '../../src/nulls/areas.js';

const USAGE = `node scripts/fullbrain/fb_record.mjs --graph native|PATH --out FILE.json [options]
  --panel FILE      default config/fullbrain_panel.json (section "record")
  --cond NAME       run key "<scene>/<cond>" (default: the graph's method name)
  --seed S          noise seed (default: first of panel.seeds, 1101)
  --gain G          plain number, scales wSyn (default 1)
  --secs S --scenes a,b   override panel.record (scenes: nearodor, onfood, threat, default)
  --method M --index i   labels (default: sidecar json or file name)`;
const A = parseArgs({ graph: 'native', panel: 'config/fullbrain_panel.json', out: '', cond: '', seed: '', gain: '1', secs: '', scenes: '', method: '', index: '' }, USAGE);
if (!A.out) throw new Error(`--out is required\n${USAGE}`);
const { panel, sha: panelSha } = loadPanel(A.panel);
const R = { secs: 4, scenes: ['nearodor', 'onfood', 'threat', 'default'], window_ms: 50, top: 1500, ...panel.record };
if (A.secs !== '') R.secs = Number(A.secs);
if (A.scenes) R.scenes = A.scenes.split(',');
const D = nativeData();
const g = loadGraph(A.graph, D, { method: A.method || null, index: A.index === '' ? null : A.index });
const gain = parseGain(A.gain), seed = A.seed !== '' ? Number(A.seed) : panel.seeds[0], cond = A.cond || g.method;
const { DEFAULT_ENV } = await import('../../src/sim/world.js');
const area = areaIndex(D.N, D.cls, D.sc, D.meta.classes, D.meta.superclasses), areaN = new Float64Array(AREAS.length);
for (let i = 0; i < D.N; i++) areaN[area[i]]++;
const yawOf = (fly) => Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]);

async function run(scene) {
  const env = structuredClone(DEFAULT_ENV);
  let pos = [0, 0];
  if (scene === 'onfood') pos = [env.food[0].x - 0.05, env.food[0].y];
  if (scene === 'nearodor') pos = [0, 0.6];
  const { fly } = await makeFly(D, g, { seed, gain, env, pos, yaw: 0, params: panel.model?.params });
  const prev = new Uint32Array(D.N), byAction = new Map(), timeline = [];
  let threat = null;
  for (let s = 1; s <= R.secs * 1000; s++) {
    if (scene === 'threat') {   // looming disc of nulls_record_actions.mjs, starts at 0.5 s
      const t0 = 500, dur = 700;
      if (s === t0) threat = { p: fly.state().pos, a: yawOf(fly) + 0.6 };
      const u = Math.min(1, Math.max(0, (s - t0) / dur)), k = u * u;
      env.threat = threat && s < t0 + dur + 600 ? { x: threat.p[0] + Math.cos(threat.a) * (3 * (1 - k) + 0.3 * k), y: threat.p[1] + Math.sin(threat.a) * (3 * (1 - k) + 0.3 * k), z: 1.6 * (1 - k) + 0.45 * k } : null;
    }
    fly.step();
    if (s % R.window_ms) continue;
    const st = fly.state(), label = fly.behavior(st), sc = fly.brain.spikeCount;
    let a = byAction.get(label);
    if (!a) byAction.set(label, (a = { ms: 0, spikes: new Float64Array(D.N) }));
    let active = 0;
    for (let i = 0; i < D.N; i++) { const d = sc[i] - prev[i]; if (d) { a.spikes[i] += d; active++; } }
    a.ms += R.window_ms; prev.set(sc);
    timeline.push([s, label, +st.pos[0].toFixed(3), +st.pos[1].toFixed(3), +yawOf(fly).toFixed(3), active]);
  }
  fly.dispose?.();
  const actions = {};
  for (const [label, a] of byAction) {
    const rate = Array.from(a.spikes, (x) => (x * 1000) / a.ms);
    const idx = rate.map((r, i) => i).filter((i) => rate[i] > 0).sort((i, j) => rate[j] - rate[i]);
    const scRate = new Array(D.meta.superclasses.length).fill(0), scN = scRate.slice(), ar = new Array(AREAS.length).fill(0);
    for (let i = 0; i < D.N; i++) { scRate[D.sc[i]] += rate[i]; scN[D.sc[i]]++; ar[area[i]] += rate[i]; }
    actions[label] = { ms: a.ms, activeNeurons: idx.length, top: idx.slice(0, R.top), topRate: idx.slice(0, R.top).map((i) => +rate[i].toFixed(1)),
      superclassRate: scRate.map((r, k) => +(r / Math.max(scN[k], 1)).toFixed(3)), areaRate: ar.map((r, k) => +(r / Math.max(areaN[k], 1)).toFixed(3)) };
  }
  return { timeline, actions };
}

const OUT = argPath(A.out);
const out = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT)) : { secs: R.secs, window: R.window_ms, seed, superclasses: D.meta.superclasses, areas: AREAS, runs: {}, meta: {} };
if (out.secs !== R.secs) throw new Error(`${OUT} uses ${out.secs} s runs; rerun with the same duration`);
out.meta ||= {};
for (const scene of R.scenes) {
  const t = Date.now(), r = await run(scene), key = `${scene}/${cond}`;
  out.runs[key] = r;
  out.meta[key] = { graph: graphInfo(g), method: g.method, index: g.index, gain, seed, panel_sha: panelSha, wall_ms: Date.now() - t };
  fs.writeFileSync(OUT, JSON.stringify(out));
  console.error(key, `${((Date.now() - t) / 1000).toFixed(1)} s wall`, Object.entries(r.actions).map(([k, v]) => `${k}:${v.ms}ms/${v.activeNeurons}`).join(' '));
}
