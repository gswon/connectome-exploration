// Frozen model artifacts for the adoption review (.conn-agents/tasks/adoption-review-plan.md, R0d).
//
// An artifact holds the exact evaluated parameter set (copied from manifest/cfgs_ho.json, the configs scored on the
// held-out panel), its edge-gain rule with the resolved count and hash, and its provenance. Loading resolves the rule
// again and refuses to run if the edges differ.
//
//   node scripts/lesion/model_artifact.mjs build ../results/lesion/modelcheck     writes models/*.json, checks vs gain_*.json
//   node scripts/lesion/model_artifact.mjs check ../results/lesion/modelcheck/models/refitv2_N1_r3_mu.json
import fs from 'node:fs';
import path from 'node:path';
import { loadAll } from '../lib_node.mjs';
import { RULES, resolveEdgeGain, edgeGainForModel } from '../../src/edgegain.js';

let CACHE = null;
function graph() {
  if (CACHE) return CACHE;
  const D = loadAll();
  const sb = fs.readFileSync('public/data/ntsign.bin'), sign = new Float32Array(sb.buffer.slice(sb.byteOffset, sb.byteOffset + sb.byteLength));
  return (CACHE = { D, sign, classes: D.meta.classes });
}

/** -> { id, params (plain brain params; no gain fields), edgeGain: Float32Array | null, artifact } */
export function loadModel(file) {
  const a = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (a.schema !== 'connectome-model/1') throw new Error(`${file}: unknown schema ${a.schema}`);
  const { D, sign, classes } = graph();
  const edgeGain = edgeGainForModel(a, D, classes, sign);
  return { id: a.id, params: { ...a.params }, edgeGain, artifact: a };
}

// Frozen identities (plan v2): selected N1 = median held-out N1 search; control = median control search, tie -> lower restart.
const FROZEN = { intact: { rule: null, role: 'deployed default (site/public/data/brain_params.json)' },
  refitv2_N1_r3_mu: { rule: 'N1', role: 'selected N1 variant', search: 'refitv2_N1_r3' },
  refitv2_none_mu: { rule: null, role: 'control (intact connectivity, same objective and budget)', search: 'refitv2_none' } };

function build(root) {
  const cfgs = JSON.parse(fs.readFileSync(path.join(root, 'manifest/cfgs_ho.json'), 'utf8'));
  const { D, sign, classes } = graph();
  const out = path.join(root, 'models'); fs.mkdirSync(out, { recursive: true });
  const bp = JSON.parse(fs.readFileSync('public/data/brain_params.json', 'utf8'));
  for (const [id, f] of Object.entries(FROZEN)) {
    const { edgeGainFile, ...params } = cfgs[id];
    // the evaluated gain file must equal what the rule resolves to (or be empty for rule-less models)
    const file = edgeGainFile ? path.join(root, 'manifest', path.basename(edgeGainFile)) : null;
    const listed = file ? JSON.parse(fs.readFileSync(file, 'utf8')) : [];
    const a = { schema: 'connectome-model/1', id, role: f.role, params };
    if (f.rule) {
      const r = resolveEdgeGain(D, classes, sign, RULES[f.rule]);
      const want = new Map(listed.map(([k, g]) => [k, g]));
      if (want.size !== listed.length) throw new Error(`${file}: duplicate edges`);
      let bad = 0; for (let k = 0; k < D.E; k++) { const g = want.has(k) ? Math.fround(want.get(k)) : 1; if (r.gain[k] !== g) bad++; }
      if (bad || r.n !== want.size) throw new Error(`${id}: rule resolves ${r.n} edges, ${path.basename(file)} has ${want.size}; ${bad} differ`);
      Object.assign(a, { edgeGainName: f.rule, edgeGainRule: RULES[f.rule], edgeGainCount: r.n, edgeGainHash: r.hash });
      console.log(`${id}: rule ${f.rule} = ${path.basename(file)} exactly (${r.n} edges, hash ${r.hash})`);
    } else if (listed.length) throw new Error(`${id}: rule-less model but ${file} has ${listed.length} gains`);
    if (id === 'intact') for (const k of Object.keys(params)) if (JSON.stringify(params[k]) !== JSON.stringify(bp[k])) throw new Error(`intact.${k} differs from brain_params.json`);
    a.provenance = {
      params_from: 'results/lesion/modelcheck/manifest/cfgs_ho.json (configs scored on held-out panel 2000-2011)',
      search: f.search ? `results/lesion/modelcheck/${f.search}/mu.json (final-generation mean; CEM 25 gens x 32; objective v2 site/scripts/lesion/calib_eval_v2.mjs; search seeds not logged)` : 'calib_search.mjs, promoted by calib_promote.mjs (see brain_params.json _source)',
      selection: 'adoption-review-plan.md v2: median held-out v2 search per arm; tie -> lower restart index',
      seeds_used: { search_scoring: '1000-1011', selection: '2000-2011', confirmation: '3000-3011 (reserved)', stability: '3100+ (reserved)' },
      graph: { N: D.N, E: D.E, minWeight: D.meta.minWeight },
    };
    fs.writeFileSync(path.join(out, `${id}.json`), JSON.stringify(a, null, 1) + '\n');
    loadModel(path.join(out, `${id}.json`));   // round trip
  }
  console.log(`wrote ${Object.keys(FROZEN).length} artifacts to ${out}`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [cmd, arg] = process.argv.slice(2);
  if (cmd === 'build') build(arg);
  else if (cmd === 'check') { const m = loadModel(arg); console.log(JSON.stringify({ id: m.id, gainEdges: m.edgeGain ? m.edgeGain.filter(g => g !== 1).length : 0 })); }
  else { console.error('usage: build ROOT | check FILE'); process.exit(2); }
}
