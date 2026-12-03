// Build the Phase A manifests (.conn-agents/tasks/phaseA-plan.md v2) for scripts/lesion/fb_screen.mjs.
//   a1.json      GF final-afferent screen: 205 non-loom input types, cut in L0 and L3 contexts; + operating-region map
//   a2_pilot.json dopamine dose pilot (interventions 5/20/50 Hz on blank, weak and strong cue)
//   a3.json      sparse loom patterns (100 subsets per fraction per type, all/none, matched pairs), seeds 1101-1103
//   a3_pairs.json the matched pairs only, fresh seeds 1111-1115
// Frozen inputs: Stage 1 intact rate file (loom_both, ORN 6 Hz) for predicted input; a blank no-background rate pass
// (computed here, 2 seeds) for matching neutral control sets.
//   node scripts/lesion/build_phaseA.mjs --rates RATES_BASE --outdir DIR
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath, loadPanel, brainAssets, loadGraph } from '../fullbrain/fb_lib.mjs';
import { BrainModel, run } from '../fullbrain/fb_brain.mjs';

const A = parseArgs({ rates: '', outdir: '', seed: '23' }, 'see header');
const D = nativeData(), N = D.N, T = D.meta.types, SC = D.meta.superclasses, ip = D.indptr, ix = D.indices, W = D.weights, minSyn = 6;
const { panel } = loadPanel('config/fullbrain_panel.json');
const outdir = argPath(A.outdir); fs.mkdirSync(outdir, { recursive: true });
const rb = fs.readFileSync(argPath(`${A.rates}.f32`)), rateSha = crypto.createHash('sha256').update(rb).digest('hex');
const RF = new Float32Array(rb.buffer.slice(rb.byteOffset, rb.byteOffset + rb.byteLength)), driveHz = RF.subarray(0, N);
const sgB = fs.readFileSync('public/data/ntsign.bin'), sign = new Float32Array(sgB.buffer.slice(sgB.byteOffset, sgB.byteOffset + sgB.byteLength));
const of = (re) => { const r = []; for (let i = 0; i < N; i++) if (re.test(T[i])) r.push(i); return r; };
const ofT = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); return r; };
function rng(str) { let h = 2166136261 >>> 0; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
  let s = h; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const shuffle = (a, r) => { const p = a.slice(); for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } return p; };
const write = (name, obj) => { const txt = JSON.stringify(obj); fs.writeFileSync(`${outdir}/${name}`, txt); return crypto.createHash('sha256').update(txt).digest('hex').slice(0, 16); };

const GF = ofT('DNp01'), LPLC2 = ofT('LPLC2'), LC4 = ofT('LC4'), isGF = new Set(GF), loom = new Set([...LPLC2, ...LC4]);
const DN15 = ['DNp02', 'DNp04', 'DNp11', 'DNp103', 'DNg40', 'DNp06', 'DNp03', 'DNpe056', 'DNp05', 'DNpe025', 'DNpe042', 'DNpe045', 'DNp70', 'DNp71', 'DNp35'];
const SEEDS = [1101, 1102, 1103];
const info = {};

// ---------------------------------------------------------------- A1
const gfIn = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (isGF.has(ix[k]) && W[k] >= minSyn) gfIn.push({ s, k });
const L3 = gfIn.filter((e) => loom.has(e.s)).map((e) => [e.k, 0]);
const byType = new Map(); for (const e of gfIn) { if (loom.has(e.s)) continue; const t = T[e.s]; if (!byType.has(t)) byType.set(t, { edges: [], cells: new Set(), syn: 0, input: 0, sign: sign[e.s] });
  const v = byType.get(t); v.edges.push(e.k); v.cells.add(e.s); v.syn += W[e.k]; v.input += W[e.k] * driveHz[e.s]; }
const loomConds = [{ id: 'lplc2', drives: [{ cells: LPLC2, rate: 100 }] }, { id: 'lc4', drives: [{ cells: LC4, rate: 100 }] }, { id: 'both', drives: [{ cells: [...LPLC2, ...LC4], rate: 100 }] }];
const a1groups = [{ id: 'L0', meta: { context: 'L0', cut_type: null }, conditions: loomConds }, { id: 'L3', meta: { context: 'L3', cut_type: null }, edge_gain: L3, conditions: loomConds }];
for (const [t, v] of [...byType].sort((a, b) => b[1].input - a[1].input)) {
  const meta = { cut_type: t, sign: v.sign > 0 ? '+' : '-', cells: v.cells.size, synapses: v.syn, predicted_input: v.input, edges: v.edges.length };
  a1groups.push({ id: `L0+${t}`, meta: { ...meta, context: 'L0' }, edge_gain: v.edges.map((k) => [k, 0]), conditions: loomConds });
  a1groups.push({ id: `L3+${t}`, meta: { ...meta, context: 'L3' }, edge_gain: [...L3, ...v.edges.map((k) => [k, 0])], conditions: loomConds });
}
const excE = gfIn.filter((e) => sign[e.s] > 0).map((e) => e.k), inhE = gfIn.filter((e) => sign[e.s] < 0).map((e) => e.k), l3set = new Set(L3.map(([k]) => k));
for (const ctx of ['L0', 'L3']) for (const [sg, edges] of [['exc', excE], ['inh', inhE]]) for (const f of [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0, 1.2]) {
  const g = edges.map((k) => [k, ctx === 'L3' && l3set.has(k) ? 0 : f]); if (ctx === 'L3') for (const [k] of L3) if (!edges.includes(k)) g.push([k, 0]);
  a1groups.push({ id: `map.${ctx}.${sg}.${f}`, meta: { context: ctx, map_sign: sg, scale: f }, edge_gain: g, conditions: [loomConds[2]] });
}
const readGF = { types: ['DNp01', 'DNp02', 'DNp04', 'DNp11'], cells: { gf: GF }, bins_ms: [0, 100, 1000] };
info.a1 = { types: byType.size, groups: a1groups.length, items: a1groups.reduce((a, g) => a + g.conditions.length, 0),
  sha: write('a1.json', { name: 'A1', graph: 'native', seeds: SEEDS, background: 'orn6', readout: readGF, groups: a1groups, rate_file_sha256: rateSha }) };

// ---------------------------------------------------------------- A2 pilot
const PAM = of(/^PAM\d/), PPL1 = of(/^PPL1/), DAN = new Set([...PAM, ...PPL1]);
const SUGAR = panel.stimuli.find((s) => s.id === 's9').driven, ODOR = ofT('ORN_DM1', 'ORN_VA2');
// blank, no-background rates for neutral matching
const model = await BrainModel.create(D, loadGraph('native', D), panel, brainAssets());
const blank = new Float64Array(N);
for (const s of [1101, 1102]) { const b = model.brain(s, []); run(b, 700); const c0 = Uint32Array.from(b.spikeCount); run(b, 1000); for (let i = 0; i < N; i++) blank[i] += (b.spikeCount[i] - c0[i]) / 2; }
const outSyn = new Float64Array(N); for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn) outSyn[s] += W[k];
const sensory = (i) => /sensory/.test(SC[D.sc[i]]);
const cueCells = new Set([...SUGAR, ...ODOR, ...LPLC2, ...LC4, ...of(/^ORN_/)]);
function neutralSet(fam, tag) {   // per DAN cell: same superclass, outgoing synapses within +-25%, blank rate within +-2 Hz, not DAN/sensory/cue
  const r = rng(`${A.seed}|neutral|${tag}`), used = new Set(), out = [], miss = [];
  for (const d of fam) {
    const cand = []; for (let i = 0; i < N; i++) if (!DAN.has(i) && !used.has(i) && !cueCells.has(i) && !sensory(i) && D.sc[i] === D.sc[d]
      && outSyn[i] >= 0.75 * outSyn[d] && outSyn[i] <= 1.25 * outSyn[d] && Math.abs(blank[i] - blank[d]) <= 2) cand.push(i);
    if (!cand.length) { miss.push(d); continue; }
    const pick = cand[Math.floor(r() * cand.length)]; used.add(pick); out.push(pick);
  }
  return { cells: out, unmatched: miss.length, out_syn_ratio: out.reduce((a, i) => a + outSyn[i], 0) / fam.reduce((a, i) => a + outSyn[i], 0) };
}
const nPAM = [0, 1, 2].map((j) => neutralSet(PAM, `PAM${j}`)), nPPL1 = [0, 1, 2].map((j) => neutralSet(PPL1, `PPL1${j}`));
const PAM16 = shuffle(PAM, rng(`${A.seed}|pam16`)).slice(0, PPL1.length);
const interventions = { PAM, PPL1, PAM16, nPAM0: nPAM[0].cells, nPPL1_0: nPPL1[0].cells };
const cues = { blank: [], sugar25: [{ cells: SUGAR, rate: 25 }], odor100: [{ cells: ODOR, rate: 100 }] };
const pilotConds = [];
for (const [cid, cd] of Object.entries(cues)) { pilotConds.push({ id: `${cid}|none`, meta: { cue: cid, iv: 'none', dose: 0 }, drives: cd });
  for (const [iv, cells] of Object.entries(interventions)) for (const dose of [5, 20, 50]) pilotConds.push({ id: `${cid}|${iv}|${dose}`, meta: { cue: cid, iv, dose }, drives: [...cd, { cells, rate: dose }] }); }
const KCT = [...new Set(of(/^KC/).map((i) => T[i]))], MBONT = [...new Set(of(/^MBON/).map((i) => T[i]))], PAMT = [...new Set(PAM.map((i) => T[i]))], PPL1T = [...new Set(PPL1.map((i) => T[i]))];
const readA2 = { types: [...PAMT, ...PPL1T, ...MBONT, ...KCT, 'DM1_lPN', 'VA2_adPN', 'V_ilPN', 'V_l2PN', 'DA2_lPN', 'MN9', 'DNp01', ...DN15],
  pools: { PAM_all: PAM, PPL1_all: PPL1, MBON_all: of(/^MBON/), KC_all: of(/^KC/), leg: panel.pools.leg, wing_song: panel.pools.wing_song, MM: panel.pools.MM,
    nPAM0: nPAM[0].cells, nPPL1_0: nPPL1[0].cells, PAM16 }, bins_ms: [0, 100, 1000] };
info.a2 = { neutral: { PAM: nPAM.map((x) => ({ n: x.cells.length, unmatched: x.unmatched, out_syn_ratio: +x.out_syn_ratio.toFixed(3) })), PPL1: nPPL1.map((x) => ({ n: x.cells.length, unmatched: x.unmatched, out_syn_ratio: +x.out_syn_ratio.toFixed(3) })) },
  items: pilotConds.length, sha: write('a2_pilot.json', { name: 'A2pilot', graph: 'native', seeds: SEEDS, background: 'none', readout: readA2,
    groups: [{ id: 'none', meta: { cut: null }, conditions: pilotConds }], neutral_sets: { nPAM, nPPL1 }, sets: { PAM16, SUGAR, ODOR } }) };

// ---------------------------------------------------------------- A3
const gfSyn = (c) => GF.map((g) => { let s = 0; for (let k = ip[c]; k < ip[c + 1]; k++) if (ix[k] === g && W[k] >= minSyn) s += W[k]; return s; });
const sideOf = (i) => (D.side[i] === 1 ? 'L' : D.side[i] === 2 ? 'R' : 'M');
const predIn = (sub) => GF.map((_, j) => sub.reduce((a, c) => a + gfSyn(c)[j] * driveHz[c], 0));
const a3conds = [], pairConds = [];
for (const [tn, pool] of [['LPLC2', LPLC2], ['LC4', LC4]]) {
  for (const fr of [0.05, 0.1, 0.25, 0.5, 0.75]) for (let n = 0; n < 100; n++) {
    const sub = shuffle(pool, rng(`${A.seed}|${tn}|${fr}|${n}`)).slice(0, Math.max(1, Math.round(fr * pool.length))).sort((a, b) => a - b);
    a3conds.push({ id: `${tn}.${fr}.${n}`, meta: { type: tn, fraction: fr, subset: `${tn}.${fr}.${n}`, n_cells: sub.length, left: sub.filter((c) => sideOf(c) === 'L').length,
      predicted_gf_input: predIn(sub) }, drives: [{ cells: sub, rate: 100 }] });
  }
  a3conds.push({ id: `${tn}.all`, meta: { type: tn, fraction: 1, subset: `${tn}.all` }, drives: [{ cells: pool, rate: 100 }] });
  // matched pairs at 25%: same left count, predicted input per GF cell within 3%, Jaccard <= 0.5
  const k = Math.round(0.25 * pool.length), cand = [];
  for (let n = 0; n < 3000; n++) { const sub = shuffle(pool, rng(`${A.seed}|${tn}|pairpool|${n}`)).slice(0, k).sort((a, b) => a - b);
    cand.push({ sub, set: new Set(sub), left: sub.filter((c) => sideOf(c) === 'L').length, p: predIn(sub) }); }
  const used = new Set(); let np = 0;
  for (let a = 0; a < cand.length && np < 40; a++) { if (used.has(a)) continue;
    for (let b = a + 1; b < cand.length; b++) { if (used.has(b)) continue; const x = cand[a], y = cand[b];
      if (x.left !== y.left || !x.p.every((v, j) => Math.abs(v - y.p[j]) <= 0.03 * Math.max(v, y.p[j]))) continue;
      let inter = 0; for (const c of x.sub) if (y.set.has(c)) inter++; if (inter / (2 * k - inter) > 0.5) continue;
      used.add(a); used.add(b);
      for (const [lab, z] of [['a', x], ['b', y]]) pairConds.push({ id: `${tn}.pair${np}.${lab}`, meta: { type: tn, fraction: 0.25, pair: `${tn}.pair${np}`, side: lab, subset: `${tn}.pair${np}.${lab}`,
        n_cells: k, left: z.left, predicted_gf_input: z.p, jaccard: inter / (2 * k - inter) }, drives: [{ cells: z.sub, rate: 100 }] });
      np++; break; } }
  info[`a3_pairs_${tn}`] = np;
}
a3conds.push({ id: 'none', meta: { type: null, fraction: 0, subset: 'none' }, drives: [] });
const readA3 = { types: ['DNp01', ...DN15], cells: { gf: GF }, bins_ms: [0, 100, 1000], input_targets: { gf: GF, dn: DN15.flatMap((t) => ofT(t)) } };
info.a3 = { items: a3conds.length + pairConds.length, sha: write('a3.json', { name: 'A3', graph: 'native', seeds: SEEDS, background: 'orn6', readout: readA3,
  groups: [{ id: 'native', meta: {}, conditions: [...a3conds, ...pairConds] }], rate_file_sha256: rateSha }) };
info.a3_pairs = { items: pairConds.length, sha: write('a3_pairs.json', { name: 'A3pairs', graph: 'native', seeds: [1111, 1112, 1113, 1114, 1115], background: 'orn6', readout: readA3,
  groups: [{ id: 'native', meta: {}, conditions: pairConds }], rate_file_sha256: rateSha }) };
console.log(JSON.stringify(info, null, 1));
