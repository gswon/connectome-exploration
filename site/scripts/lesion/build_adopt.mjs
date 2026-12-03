// Adoption review R1 manifests and configs (.conn-agents/tasks/adoption-review-plan.md v2, frozen contract R0a).
// Models come only from the frozen artifacts (results/lesion/modelcheck/models/*.json): parameters from the artifact, edge gains
// from the artifact's rule through src/edgegain.js (hash-checked). Nothing here reads candidate tables or gain files by name.
//
//   node scripts/lesion/build_adopt.mjs --root ../results/lesion/modelcheck [--hpcroot $CONN_ROOT/results/lesion/modelcheck]
// writes manifest/adopt_E12_cfgs.json (calibration configs for E1/E2), manifest/mc_AS05.json, mc_AS025.json (E3 stability, dt 0.5 / 0.25),
// mc_AB05.json, mc_AB025.json (E3 response/selectivity battery), mc_AK.json (E3 KC, 400 ms window), mc_AL.json (E3 lesions),
// manifest/adopt_E4_tasks.json (behaviour pilot task list), and manifest/adopt_index.json (sha of every file + model hashes).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath, loadPanel } from '../fullbrain/fb_lib.mjs';
import { loadModel } from './model_artifact.mjs';

const A = parseArgs({ root: '', hpcroot: process.env.CONN_ROOT ? `${process.env.CONN_ROOT}/results/lesion/modelcheck` : '' }, 'see header');
if (!A.hpcroot) throw new Error('set --hpcroot or $CONN_ROOT (the cluster path the job manifests point at)');
const root = argPath(A.root), man = path.join(root, 'manifest'), mdir = path.join(root, 'models');
const D = nativeData(), N = D.N, T = D.meta.types, C = D.meta.classes, ip = D.indptr, ix = D.indices, W = D.weights;
const { panel } = loadPanel('config/fullbrain_panel.json');
const sgB = fs.readFileSync('public/data/ntsign.bin'), sign = new Float32Array(sgB.buffer.slice(sgB.byteOffset, sgB.byteOffset + sgB.byteLength));
const BP = JSON.parse(fs.readFileSync('public/data/brain_params.json', 'utf8'));
const ofClass = (c) => { const r = []; for (let i = 0; i < N; i++) if (C[D.cls[i]] === c) r.push(i); return r; };
const ofT = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); if (!r.length) throw new Error(`no cells of ${t}`); return r; };
const ofRe = (re) => { const r = []; for (let i = 0; i < N; i++) if (re.test(T[i])) r.push(i); return r; };
const mask = (a) => { const m = new Uint8Array(N); for (const i of a) m[i] = 1; return m; };
const index = {};
const write = (name, obj) => { const txt = JSON.stringify(obj); fs.writeFileSync(path.join(man, name), txt); index[name] = crypto.createHash('sha256').update(txt).digest('hex').slice(0, 16); };

// ---- frozen models
const KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
const FIXED = ['coba', 'neuromod', 'minSyn'];
const MODELS = {};
for (const id of ['intact', 'refitv2_N1_r3_mu', 'refitv2_none_mu']) {
  const m = loadModel(path.join(mdir, `${id}.json`));
  for (const k of FIXED) if (m.params[k] !== BP[k]) throw new Error(`${id}.${k} = ${m.params[k]} differs from brain_params (${BP[k]}); fb_screen cannot represent it`);
  if (m.params.minSyn !== 6) throw new Error('minSyn must be 6');
  const eg = []; if (m.edgeGain) for (let k = 0; k < D.E; k++) if (m.edgeGain[k] !== 1) eg.push([k, m.edgeGain[k]]);
  MODELS[id] = { id, params: m.params, eg, model: id === 'intact' ? undefined : Object.fromEntries(KEYS.map((k) => [k, m.params[k]])), artifact: m.artifact };
}
const N1 = 'refitv2_N1_r3_mu', CTRL = 'refitv2_none_mu', ALL3 = ['intact', N1, CTRL];

// ---- populations and stimuli (definitions as in build_modelcheck.mjs S2 / F / R1)
const ORN = panel.pools.orn_background, PN = ofClass('ALPN'), LN = ofClass('ALLN'), LNexc = LN.filter((i) => sign[i] > 0);
const PN_TYPES = [...new Set(ofRe(/^[A-Z0-9]+_[a-z0-9]*PN$/).map((i) => T[i]))].sort();
const AL_TYPES = [...new Set([...PN, ...LN].map((i) => T[i]))].sort();
const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2');
const odB = ofT('ORN_DL5', 'ORN_DM3', 'ORN_VA6', 'ORN_DC1', 'ORN_VA3', 'ORN_DL1'), odC = ofT('ORN_VM7d', 'ORN_DA3', 'ORN_VC1', 'ORN_DL3', 'ORN_VA7l', 'ORN_DM5');
const DM1 = ofT('ORN_DM1'), VA2 = ofT('ORN_VA2'), GEOS = ofT('ORN_DA2');
const SUGAR = panel.stimuli.find((x) => x.id === 's9').driven, LOOM = [...ofT('LPLC2'), ...ofT('LC4')];
const DNG100 = panel.stimuli.find((x) => x.id === 's1').driven, MDNd = panel.stimuli.find((x) => x.id === 's4').driven;
const LEG = ofT('LgLG3', 'LgLG4', 'LgAG2'), BITTER = ofT('LB1a', 'LB1b', 'LB1c', 'LB1d');
const seeds = (a, n) => Array.from({ length: n }, (_, i) => a + i);

// ---- E1/E2: calibration configs (calib_eval_v2: v1 terms + noPersist). bgOrn 6 = E1; 0/1/6 = E2; gain on/off at 0 and 6.
{ const cfgs = {}, gainFile = path.join(A.hpcroot, 'manifest', 'gain_N1.json');
  const cfgOf = (id, gain) => ({ ...MODELS[id].params, ...(gain ? { edgeGainFile: gainFile } : {}) });
  for (const bg of [0, 1, 6]) for (const id of ALL3) cfgs[`${id}@bg${bg}`] = { ...cfgOf(id, MODELS[id].eg.length > 0), bgOrn: bg, alState: true };
  for (const bg of [0, 6]) { cfgs[`${N1}_nogain@bg${bg}`] = { ...cfgOf(N1, false), bgOrn: bg, alState: true }; cfgs[`${CTRL}_N1gain@bg${bg}`] = { ...cfgOf(CTRL, true), bgOrn: bg, alState: true }; }
  write('adopt_E12_cfgs.json', cfgs);
  index._E12 = { configs: Object.keys(cfgs).length, seeds: seeds(3000, 12), gain_file: gainFile, gain_N1_sha256: crypto.createHash('sha256').update(fs.readFileSync(path.join(man, 'gain_N1.json'))).digest('hex') }; }

// ---- E3 stability (10 s windows, last second scored = bin 3), 60 seeds 3100-3159
function stability(dt, models) {
  const groups = [];
  for (const id of models) { const M = MODELS[id];
    groups.push({ id: `${id}|bg0`, meta: { model: id, background_hz: 0 }, edge_gain: M.eg, model: M.model, conditions: [
      { id: 'blank', meta: { protocol: 'B0_blank', gated_ln: true }, drives: [] },
      { id: 'dm1_pulse', meta: { protocol: 'B0_DM1_pulse', gated_ln: true }, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] },
      { id: 'food_pulse', meta: { protocol: 'B0_food_pulse', gated_ln: true }, drives: [{ cells: food, rate: 25, off_ms: 100 }] }] });
    groups.push({ id: `${id}|bg1`, meta: { model: id, background_hz: 1 }, edge_gain: M.eg, model: M.model, background_drives: [{ cells: ORN, rate: 1 }], conditions: [
      { id: 'blank', meta: { protocol: 'B1_blank', gated_ln: false }, drives: [] }] });
    groups.push({ id: `${id}|bg6`, meta: { model: id, background_hz: 6 }, edge_gain: M.eg, model: M.model, background_drives: [{ cells: ORN, rate: 6 }], conditions: [
      { id: 'blank', meta: { protocol: 'B6_blank', gated_ln: false }, drives: [] },
      { id: 'bg_off', meta: { protocol: 'B6_off', gated_ln: true }, drives: [{ cells: ORN, rate: 0 }] }] });
  }
  const readout = { types: [...AL_TYPES, 'FR1', 'SLP314'], pools: { PN_all: PN, LN_all: LN, LN_exc: LNexc, KC_all: ofRe(/^KC/), PPL1_all: ofRe(/^PPL1/), CX: ofClass('CX'),
    DLMn: ofRe(/^DLMn/), DVMn: ofRe(/^DVMn/) }, bins_ms: [0, 100, 1000, 9000, 10000], global_exclude: ORN };
  return { name: `MCAS_dt${dt}`, graph: 'native', dt, seeds: seeds(3100, 60), background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 10700] },
    readout, groups, models, al_types: AL_TYPES, rule: 'R0a gate 1' };
}
write('mc_AS05.json', stability(0.5, ALL3));
write('mc_AS025.json', stability(0.25, [N1]));

// ---- E3 battery (B0, 1 s, 12 seeds 3200-3211): floors, selectivity on fixed cue/doses, ledger cues
function battery(dt, models) {
  const cues = [['blank', [], 0], ['sugar100', SUGAR, 100], ['loom100', LOOM, 100], ['dng100', DNG100, 100], ['mdn100', MDNd, 100], ['DM1+15', DM1, 15],
    ['VA2+11', VA2, 11], ['GEOSMIN+15', GEOS, 15], ['legsugar150', LEG, 150], ['bitter100', BITTER, 100]];
  const conds = cues.map(([id, cells, rate]) => ({ id, meta: { cue: id }, drives: cells.length ? [{ cells, rate }] : [] }));
  const groups = models.map((id) => ({ id, meta: { model: id, background_hz: 0 }, edge_gain: MODELS[id].eg, model: MODELS[id].model, conditions: conds }));
  const readout = { types: [...PN_TYPES, 'MN9', 'DNp01', 'MDN'], pools: { PN_all: PN, LN_exc: LNexc, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/),
    leg: panel.pools.leg, leg_T1: panel.pools.leg_T1, leg_T3: panel.pools.leg_T3 }, bins_ms: [0, 100, 1000],
    global_exclude: [...new Set([...ORN, ...SUGAR, ...LOOM, ...DNG100, ...MDNd, ...LEG, ...BITTER])] };
  return { name: `MCAB_dt${dt}`, graph: 'native', dt, seeds: seeds(3200, 12), background: 'none', readout, groups, models, pn_types: PN_TYPES,
    targets: { 'VA2+11': ['VA2_adPN'], 'GEOSMIN+15': ['DA2_lPN'] }, rule: 'R0a gates 2-3' };
}
write('mc_AB05.json', battery(0.5, ALL3));
write('mc_AB025.json', battery(0.25, ['intact', N1]));

// ---- E3 KC (B0, 400 ms drive window, 12 seeds 3200-3211; sparse per-KC counts)
{ const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }, { id: 'food+15', meta: { kind: 'odour' }, drives: [{ cells: food, rate: 15 }] },
    { id: 'odB+15', meta: { kind: 'odour' }, drives: [{ cells: odB, rate: 15 }] }, { id: 'odC+15', meta: { kind: 'odour' }, drives: [{ cells: odC, rate: 15 }] }];
  const groups = ALL3.map((id) => ({ id, meta: { model: id, background_hz: 0 }, edge_gain: MODELS[id].eg, model: MODELS[id].model, conditions: conds }));
  const readout = { types: ['APL'], pools: { PN_all: PN, KC_all: ofRe(/^KC/) }, sparse_cells: { KC: ofRe(/^KC/) }, bins_ms: [0, 100, 400] };
  write('mc_AK.json', { name: 'MCAK', graph: 'native', seeds: seeds(3200, 12), background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 1100] },
    readout, groups, models: ALL3, n_kc: ofRe(/^KC/).length, rule: 'R0a gate 4' }); }

// ---- E3 lesions (ORN 6 Hz, loom_both, 12 seeds 3300-3311): L0, L3, L4 as stage F
{ const LPLC2 = mask(ofT('LPLC2')), LC4 = mask(ofT('LC4')), GF = mask(ofT('DNp01')), DNX = mask(ofT('DNp02', 'DNp04', 'DNp11')), loom = (s) => LPLC2[s] || LC4[s];
  const cut = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= 6 && pred(s, ix[k])) e.push([k, 0]); return e; };
  const LES = { L0: [], L3: cut((s, t) => loom(s) && GF[t]), L4: cut((s, t) => loom(s) && DNX[t]) };
  const conds = [{ id: 'blank', meta: {}, drives: [] }, { id: 'loom_both', meta: {}, drives: [{ cells: LOOM, rate: 100 }] }];
  const groups = [];
  for (const id of ALL3) for (const [L, e] of Object.entries(LES)) {
    const ks = new Set(MODELS[id].eg.map(([k]) => k)); if (e.some(([k]) => ks.has(k))) throw new Error('lesion edge overlaps a gain edge');
    groups.push({ id: `${id}|${L}`, meta: { model: id, lesion: L, n_cut: e.length }, edge_gain: [...MODELS[id].eg, ...e], model: MODELS[id].model, background_drives: [{ cells: ORN, rate: 6 }], conditions: conds }); }
  const readout = { types: ['DNp01', 'DNp02', 'DNp04', 'DNp11'], pools: { PN_all: PN, LN_exc: LNexc }, bins_ms: [0, 100, 500, 1000] };
  write('mc_AL.json', { name: 'MCAL', graph: 'native', seeds: seeds(3300, 12), background: 'none', readout, groups, models: ALL3, cuts: Object.fromEntries(Object.entries(LES).map(([k, v]) => [k, v.length])), rule: 'R0a gate 5' }); }

// ---- E4 behaviour pilot task list: model x seed x scenario (task index = position)
{ const SC = ['forage', 'onfood', 'threat', 'threat_sham', 'heat', 'bitter'], tasks = [];
  for (const sc of SC) for (let s = 1; s <= 10; s++) for (const id of ALL3) tasks.push({ model: id, seed: s, scenario: sc });
  write('adopt_E4_tasks.json', tasks); index._E4 = { tasks: tasks.length }; }

index._models = Object.fromEntries(Object.entries(MODELS).map(([k, m]) => [k, { gain_edges: m.eg.length, hash: m.artifact.edgeGainHash ?? null, params: m.params }]));
const items = (f) => { const m = JSON.parse(fs.readFileSync(path.join(man, f))); return m.groups.reduce((a, g) => a + g.conditions.length, 0) * m.seeds.length; };
index._runs = Object.fromEntries(['mc_AS05.json', 'mc_AS025.json', 'mc_AB05.json', 'mc_AB025.json', 'mc_AK.json', 'mc_AL.json'].map((f) => [f, items(f)]));
fs.writeFileSync(path.join(man, 'adopt_index.json'), JSON.stringify(index, null, 1) + '\n');
console.log(JSON.stringify(index._runs), JSON.stringify(index._E12), JSON.stringify(index._E4));
