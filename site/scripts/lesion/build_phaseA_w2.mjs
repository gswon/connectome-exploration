// Phase A wave 2 manifests (.conn-agents/tasks/phaseA-plan.md v2), built from wave 1's frozen selections
// (results/lesion/phaseA/selection_w2.json, written by scripts/22_phaseA_stats.py):
//   a1_pairs.json  the selected GF input types: all pairs + singles + baseline, L0 and L3 contexts, 3 stimuli, seeds 1111-1115
//   a2_main.json   dopamine screen at the chosen dose: 5 cues x 4 doses + blank (+ DM1, VA2 alone); interventions: none, PAM, PPL1,
//                  PAM16 (size-matched), 3 neutral sets per family (driven), PAM and PPL1 outputs cut (equilibrated lesion); seeds 1101-1105
//   node scripts/lesion/build_phaseA_w2.mjs --dir ../results/lesion/phaseA
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath } from '../fullbrain/fb_lib.mjs';

const A = parseArgs({ dir: '' }, 'see header');
const dir = argPath(A.dir), sel = JSON.parse(fs.readFileSync(`${dir}/selection_w2.json`));
const a1 = JSON.parse(fs.readFileSync(`${dir}/manifest/a1.json`)), p2 = JSON.parse(fs.readFileSync(`${dir}/manifest/a2_pilot.json`));
const D = nativeData(), N = D.N, T = D.meta.types, ip = D.indptr, ix = D.indices, W = D.weights;
const ofT = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); return r; };
const of = (re) => { const r = []; for (let i = 0; i < N; i++) if (re.test(T[i])) r.push(i); return r; };
const write = (name, obj) => { const txt = JSON.stringify(obj); fs.writeFileSync(`${dir}/manifest/${name}`, txt); return crypto.createHash('sha256').update(txt).digest('hex').slice(0, 16); };
const info = {};

// ---------------------------------------------------------------- A1 pairs
const gL0 = new Map(a1.groups.filter((g) => g.meta?.cut_type && g.meta.context === 'L0').map((g) => [g.meta.cut_type, g.edge_gain]));
const L3 = a1.groups.find((g) => g.id === 'L3').edge_gain, loomConds = a1.groups[0].conditions;
const types = sel.a1_pairs.map((s) => s.type), groups = [];
const mk = (ctx, cut, label) => ({ id: `${ctx}+${label}`, meta: { context: ctx, cut }, edge_gain: [...(ctx === 'L3' ? L3 : []), ...cut.flatMap((t) => gL0.get(t))], conditions: loomConds });
for (const ctx of ['L0', 'L3']) {
  groups.push({ id: ctx, meta: { context: ctx, cut: [] }, edge_gain: ctx === 'L3' ? L3 : [], conditions: loomConds });
  for (const t of types) groups.push(mk(ctx, [t], t));
  for (let i = 0; i < types.length; i++) for (let j = i + 1; j < types.length; j++) groups.push(mk(ctx, [types[i], types[j]], `${types[i]}&${types[j]}`));
}
info.a1_pairs = { types, groups: groups.length, items: groups.length * 3,
  sha: write('a1_pairs.json', { name: 'A1pairs', graph: 'native', seeds: [1111, 1112, 1113, 1114, 1115], background: 'orn6', readout: a1.readout, groups, selection: sel.a1_pairs }) };

// ---------------------------------------------------------------- A2 main
const dose = sel.a2_dose, S = p2.sets, NS = p2.neutral_sets;
const PAM = of(/^PAM\d/), PPL1 = of(/^PPL1/);
const cueSets = { sugar: S.SUGAR, odor: S.ODOR, co2: ofT('ORN_V'), geosmin: ofT('ORN_DA2'), loom: [...ofT('LPLC2'), ...ofT('LC4')] };
const cues = [{ id: 'blank', drives: [] }];
for (const [c, cells] of Object.entries(cueSets)) for (const hz of [25, 50, 100, 160]) cues.push({ id: `${c}${hz}`, drives: [{ cells, rate: hz }] });
cues.push({ id: 'dm1_100', drives: [{ cells: ofT('ORN_DM1'), rate: 100 }] }, { id: 'va2_100', drives: [{ cells: ofT('ORN_VA2'), rate: 100 }] });
const drivers = { none: null, PAM, PPL1, PAM16: S.PAM16, nPAM0: NS.nPAM[0].cells, nPAM1: NS.nPAM[1].cells, nPAM2: NS.nPAM[2].cells,
  nPPL1_0: NS.nPPL1[0].cells, nPPL1_1: NS.nPPL1[1].cells, nPPL1_2: NS.nPPL1[2].cells };
const cond = (cue, iv, cells) => ({ id: `${cue.id}|${iv}`, meta: { cue: cue.id, iv, dose: cells ? dose : 0 }, drives: [...cue.drives, ...(cells ? [{ cells, rate: dose }] : [])] });
const outEdges = (cells) => cells.flatMap((s) => { const e = []; for (let k = ip[s]; k < ip[s + 1]; k++) e.push([k, 0]); return e; });
const g2 = [{ id: 'intact', meta: { cut: null }, conditions: cues.flatMap((c) => Object.entries(drivers).map(([iv, cells]) => cond(c, iv, cells))) },
  { id: 'PAMcut', meta: { cut: 'PAM outputs (equilibrated lesion)' }, edge_gain: outEdges(PAM), conditions: cues.map((c) => cond(c, 'PAMcut', null)) },
  { id: 'PPL1cut', meta: { cut: 'PPL1 outputs (equilibrated lesion)' }, edge_gain: outEdges(PPL1), conditions: cues.map((c) => cond(c, 'PPL1cut', null)) }];
const readout = { ...p2.readout, pools: { ...p2.readout.pools, nPAM1: NS.nPAM[1].cells, nPAM2: NS.nPAM[2].cells, nPPL1_1: NS.nPPL1[1].cells, nPPL1_2: NS.nPPL1[2].cells } };
info.a2_main = { dose, cues: cues.length, items: g2.reduce((a, g) => a + g.conditions.length, 0),
  sha: write('a2_main.json', { name: 'A2main', graph: 'native', seeds: [1101, 1102, 1103, 1104, 1105], background: 'none', readout, groups: g2 }) };
console.log(JSON.stringify(info, null, 1));
