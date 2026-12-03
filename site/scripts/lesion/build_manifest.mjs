// Build and check the Stage 1 lesion manifests of .conn-agents/tasks/lesion-controls-plan.md (v2):
//   C1  input-matched partial GF afferent lesions (arm A: LPLC2/LC4 -> GF; arm B: active excitatory non-loom -> GF)
//   C2  single-type lesions of LPLC2/LC4 input to loom-recipient descending neuron types
// Delivered input of an edge = synapses x the source's measured raw drive-window spike rate (frozen rate file from
// fb_lesion.mjs --export-rates; driven loom neurons included). Synapse count stands in for the model coupling because
// every candidate excitatory GF edge has the same effective/raw ratio here (Codex check, conn-codex-ctrlplan.md).
//
//   node scripts/lesion/build_manifest.mjs --rates RATES_BASE --outdir DIR
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath } from '../fullbrain/fb_lib.mjs';

const A = parseArgs({ rates: '', outdir: '', 'base-seed': '11', doses: '150000,300000,450000', tol: '0.03', 'n-per': '30', 'min-evoked': '5',
  'max-attempts': '1000', 'c1-seeds': '1101,1102,1103', 'c2-seeds': '1101,1102,1103,1104,1105,1106,1107,1108,1109,1110' }, 'see header');
if (!A.rates || !A.outdir) throw new Error('--rates and --outdir are required');
const D = nativeData(), N = D.N, ip = D.indptr, ix = D.indices, W = D.weights, T = D.meta.types, minSyn = 6;
const meta = JSON.parse(fs.readFileSync(argPath(`${A.rates}.json`)));
const rbuf = fs.readFileSync(argPath(`${A.rates}.f32`));
const rateSha = crypto.createHash('sha256').update(rbuf).digest('hex');
if (rateSha !== meta.sha256) throw new Error('rate file hash mismatch');
const R = new Float32Array(rbuf.buffer.slice(rbuf.byteOffset, rbuf.byteOffset + rbuf.byteLength));
const drive = R.subarray(0, N), rest = R.subarray(N, 2 * N);
const sgB = fs.readFileSync('public/data/ntsign.bin'), sign = new Float32Array(sgB.buffer.slice(sgB.byteOffset, sgB.byteOffset + sgB.byteLength));
const of = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); return r; };
const GF = of('DNp01'), isLoom = new Uint8Array(N); for (const i of of('LPLC2', 'LC4')) isLoom[i] = 1;
const outdir = argPath(A.outdir); fs.mkdirSync(outdir, { recursive: true });
const hashOf = (edges) => crypto.createHash('sha256').update([...edges].sort((a, b) => a - b).join(',')).digest('hex').slice(0, 16);
function rng(str) {   // mulberry32 seeded by an FNV-1a hash of str
  let h = 2166136261 >>> 0; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
  let s = h; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ---------------------------------------------------------------- C1
const gfEdges = [];   // {k, src, cell, w, input}
for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) {
  const c = GF.indexOf(ix[k]); if (c < 0 || W[k] < minSyn) continue;
  gfEdges.push({ k, src: s, cell: c, w: W[k], input: W[k] * drive[s], loom: isLoom[s] === 1, exc: sign[s] > 0, evoked: drive[s] - rest[s] });
}
const ARMS = { A: gfEdges.filter((e) => e.loom), B: gfEdges.filter((e) => !e.loom && e.exc && e.evoked >= Number(A['min-evoked'])) };
if (!ARMS.A.every((e) => e.exc)) throw new Error('arm A has non-excitatory edges');
const capacity = Object.fromEntries(Object.entries(ARMS).map(([a, es]) => [a, GF.map((_, c) => es.filter((e) => e.cell === c).reduce((t, e) => t + e.input, 0))]));
const l3Input = capacity.A, frac = l3Input.map((v) => v / (l3Input[0] + l3Input[1]));
const doses = A.doses.split(',').map(Number), tol = Number(A.tol), nPer = Number(A['n-per']), maxAtt = Number(A['max-attempts']);
const c1 = [], checks = {};
for (const [arm, es] of Object.entries(ARMS)) for (const dose of doses) {
  const target = frac.map((f) => f * dose);
  const incl = new Map(), lesions = [];
  for (let n = 0; n < nPer; n++) {
    const id = `C1.${arm}.${dose}.${n}`, rand = rng(`${A['base-seed']}|${id}`);
    let edges = null, achieved = null, att = 0;
    for (; att < maxAtt && !edges; att++) {
      const pick = [], got = [0, 0]; let ok = true;
      for (let c = 0; c < GF.length; c++) {
        const p = es.filter((e) => e.cell === c);
        for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
        for (const e of p) { if (got[c] >= target[c] * (1 - tol)) break; if (got[c] + e.input <= target[c] * (1 + tol)) { pick.push(e); got[c] += e.input; } }
        if (got[c] < target[c] * (1 - tol)) { ok = false; break; }
      }
      if (ok) { edges = pick; achieved = got; }
    }
    if (!edges) { lesions.push({ id, family: 'C1', infeasible: true, attempts: att }); continue; }
    for (const e of edges) incl.set(e.k, (incl.get(e.k) || 0) + 1);
    const total = achieved[0] + achieved[1], sources = [...new Set(edges.map((e) => e.src))];
    lesions.push({ id, family: 'C1', what: `arm ${arm}: ${arm === 'A' ? 'LPLC2/LC4' : 'active excitatory non-loom'} -> GF, input ${dose} syn*Hz`,
      edges: edges.map((e) => e.k), sources,
      meta: { arm, dose, target_per_cell: target, achieved_per_cell: achieved, achieved_total: total, n_edges: edges.length, n_sources: sources.length,
        synapses: edges.reduce((t, e) => t + e.w, 0), largest_edge_share: Math.max(...edges.map((e) => e.input)) / total, edge_hash: hashOf(edges.map((e) => e.k)),
        rng: `${A['base-seed']}|${id}`, attempts: att } });
  }
  // diversity: mean pairwise Jaccard of edge sets, inclusion frequency over the arm's pool
  const ok = lesions.filter((l) => !l.infeasible), sets = ok.map((l) => new Set(l.edges));
  let jac = 0, np = 0; for (let i = 0; i < sets.length; i++) for (let j = i + 1; j < sets.length; j++) { let inter = 0; for (const k of sets[i]) if (sets[j].has(k)) inter++; jac += inter / (sets[i].size + sets[j].size - inter); np++; }
  const freq = es.map((e) => (incl.get(e.k) || 0) / Math.max(ok.length, 1));
  checks[`${arm}.${dose}`] = { feasible: ok.length, infeasible: lesions.length - ok.length, pool_edges: es.length, mean_jaccard: np ? jac / np : null,
    edges_per_lesion: [Math.min(...ok.map((l) => l.meta.n_edges)), Math.max(...ok.map((l) => l.meta.n_edges))],
    max_largest_edge_share: Math.max(...ok.map((l) => l.meta.largest_edge_share)), inclusion_freq: { min: Math.min(...freq), max: Math.max(...freq), never: freq.filter((f) => f === 0).length },
    max_rel_error: Math.max(...ok.flatMap((l) => l.meta.achieved_per_cell.map((v, c) => Math.abs(v / l.meta.target_per_cell[c] - 1)))) };
  c1.push(...lesions);
}

// ---------------------------------------------------------------- C2
const C2_TYPES = ['DNp02', 'DNp04', 'DNp11', 'DNp103', 'DNg40', 'DNp06', 'DNp03', 'DNpe056', 'DNp05', 'DNpe025', 'DNpe042', 'DNpe045', 'DNp70', 'DNp71', 'DNp35'];
const ELIG = new Set(['DNp02', 'DNp04', 'DNp11', 'DNp103', 'DNg40', 'DNp06', 'DNp03', 'DNpe056', 'DNp05', 'DNpe025', 'DNpe042', 'DNpe045']);
const c2 = C2_TYPES.map((t) => {
  const cells = new Set(of(t)), edges = [], srcs = new Set(); let syn = 0, loomIn = 0, excIn = 0, excSyn = 0;
  for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) {
    if (!cells.has(ix[k]) || W[k] < minSyn) continue;
    if (sign[s] > 0) { excIn += W[k] * drive[s]; excSyn += W[k]; }
    if (isLoom[s]) { edges.push(k); srcs.add(s); syn += W[k]; loomIn += W[k] * drive[s]; }
  }
  return { id: `C2.${t}`, family: 'C2', what: `LPLC2/LC4 -> ${t}`, edges, sources: [...srcs],
    meta: { type: t, cells: cells.size, eligible_both_criteria: ELIG.has(t), synapses: syn, loom_input: loomIn, loom_input_share_of_exc: excIn ? loomIn / excIn : null,
      loom_syn_share_of_exc: excSyn ? syn / excSyn : null, intact_drive_hz: [...cells].reduce((a, i) => a + drive[i], 0) / cells.size,
      intact_evoked_hz: [...cells].reduce((a, i) => a + drive[i] - rest[i], 0) / cells.size, edge_hash: hashOf(edges) } };
});

const common = { graph: 'native', stim: 'loom_both', rate_file: { base: A.rates, sha256: rateSha, seeds: meta.seeds }, min_syn: minSyn, built: new Date().toISOString() };
fs.writeFileSync(`${outdir}/c1.json`, JSON.stringify({ ...common, seeds: A['c1-seeds'].split(',').map(Number), doses, tol, n_per: nPer,
  cell_fraction: frac, l3_input_per_cell: l3Input, capacity, checks, lesions: c1 }));
fs.writeFileSync(`${outdir}/c2.json`, JSON.stringify({ ...common, seeds: A['c2-seeds'].split(',').map(Number), types: C2_TYPES, lesions: c2 }));
const rnd = (v) => Math.round(v);
console.log(JSON.stringify({ l3_input_per_cell: l3Input.map(rnd), cell_fraction: frac.map((f) => +f.toFixed(4)), capacity: Object.fromEntries(Object.entries(capacity).map(([a, v]) => [a, v.map(rnd)])),
  arm_pool_edges: { A: ARMS.A.length, B: ARMS.B.length }, checks }, null, 1));
console.log('C2', JSON.stringify(c2.map((l) => [l.meta.type, l.meta.cells, l.meta.synapses, rnd(l.meta.loom_input), +(l.meta.loom_input_share_of_exc ?? 0).toFixed(3), rnd(l.meta.intact_evoked_hz)])));
