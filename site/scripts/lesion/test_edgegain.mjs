// Contract test (adoption review R0d): the closed-loop runtime path (brainsetup.allocBrainMemory with a model artifact's resolved
// edge gain) writes exactly the same graph (delivered weights and presynaptic signs) as the calibration path (calib_eval makeBrain
// with edgeGainFile), for the gain-bearing and the gain-free artifacts; and a tampered artifact is refused.
//   node scripts/lesion/test_edgegain.mjs ../results/lesion/modelcheck
import fs from 'node:fs';
import path from 'node:path';
import { makeBrain, D } from '../calib_eval.mjs';
import { allocBrainMemory } from '../../src/brainsetup.js';
import { parseFlyVis } from '../../src/flyvis.js';
import { loadModel } from './model_artifact.mjs';
import { edgeGainForModel } from '../../src/edgegain.js';

const root = process.argv[2]; let fail = 0;
const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'} ${m}`); if (!c) fail++; };
const size = new Float32Array(fs.readFileSync('public/data/neuron_size.bin').buffer.slice(0)), sign = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
const fb = fs.readFileSync('public/vision/flyvis.bin');
const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))), map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
const data = { ...D, superclass: D.sc };
for (const id of ['refitv2_N1_r3_mu', 'refitv2_none_mu', 'intact']) {
  const m = loadModel(path.join(root, 'models', `${id}.json`));
  const gf = m.artifact.edgeGainName ? path.join(root, 'manifest', `gain_${m.artifact.edgeGainName}.json`) : null;
  const b = makeBrain({ ...m.params, ...(gf ? { edgeGainFile: gf } : {}), seed: 1 });
  const wCal = Float32Array.from(new Float32Array(b.mem.buffer, b.graph.weights, D.E)), sCal = Float32Array.from(new Float32Array(b.mem.buffer, b.graph.sign, D.N));
  const mem = allocBrainMemory(data, size, sign, { ...m.params, edgeGain: m.edgeGain }, 1, vision);
  const wRun = new Float32Array(mem.memory.buffer, mem.graph.weights, D.E), sRun = new Float32Array(mem.memory.buffer, mem.graph.sign, D.N);
  let dw = 0, ds = 0, nz = 0; for (let k = 0; k < D.E; k++) { if (wCal[k] !== wRun[k]) dw++; if (wCal[k] !== 0) nz++; } for (let i = 0; i < D.N; i++) if (sCal[i] !== sRun[i]) ds++;
  ok(dw === 0 && ds === 0 && nz > 0, `${id}: runtime graph == calibration graph (${nz} delivered edges, ${dw} weight / ${ds} sign mismatches)`);
}
// N1 gains actually change the graph relative to the same parameters without them
{ const m = loadModel(path.join(root, 'models', 'refitv2_N1_r3_mu.json'));
  const a = allocBrainMemory(data, size, sign, { ...m.params }, 1, vision), b = allocBrainMemory(data, size, sign, { ...m.params, edgeGain: m.edgeGain }, 1, vision);
  const wa = new Float32Array(a.memory.buffer, a.graph.weights, D.E), wb = new Float32Array(b.memory.buffer, b.graph.weights, D.E);
  let changed = 0, wrong = 0; for (let k = 0; k < D.E; k++) if (wa[k] !== wb[k]) { changed++; if (Math.abs(wb[k] - Math.fround(wa[k] * Math.fround(0.1))) > 1e-6 * Math.abs(wa[k])) wrong++; }
  ok(changed > 0 && changed <= m.artifact.edgeGainCount && wrong === 0, `N1 on vs off: ${changed} delivered edges scaled by 0.1 (${wrong} wrong; <= ${m.artifact.edgeGainCount} rule edges, the rest are gated or sensory-masked)`); }
// refusals
{ const a = JSON.parse(fs.readFileSync(path.join(root, 'models', 'refitv2_N1_r3_mu.json'), 'utf8'));
  const sg = new Float32Array(fs.readFileSync('public/data/ntsign.bin').buffer.slice(0));
  const tries = { hash: { ...a, edgeGainHash: '0'.repeat(16) }, count: { ...a, edgeGainCount: a.edgeGainCount + 1 }, version: { ...a, edgeGainRule: { ...a.edgeGainRule, version: 2 } },
    double: { ...a, params: { ...a.params, edgeGainFile: 'x' } }, hashOnly: { ...a, edgeGainRule: undefined } };
  for (const [k, t] of Object.entries(tries)) { let threw = false; try { edgeGainForModel(t, D, D.meta.classes, sg); } catch { threw = true; } ok(threw, `refuses tampered artifact (${k})`); } }
console.log(fail ? `${fail} FAILED` : 'all passed'); process.exit(fail ? 1 : 0);
