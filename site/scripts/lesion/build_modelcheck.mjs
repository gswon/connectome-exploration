// Model-check manifests (.conn-agents/tasks/model-check-plan.md v2) for fb_screen.mjs.
//   --stage D   ignition-loop diagnosis: 12 interventions (intact, 9 pathway cuts, preInh at 2 levels) x 3 backgrounds
//               (0 Hz with a 100 ms DM1 pulse; 1 and 6 Hz with the ORN background switched off at drive onset) + blanks
// Populations: ORN = all odour ORNs (panel orn_background); AL PNs = class ALPN; AL LNs = class ALLN; "AL" = ORN + ALPN + ALLN.
// Excitatory / inhibitory = sign of the presynaptic cell's graded effective sign (public/data/ntsign.bin), not the label.
//   node scripts/lesion/build_modelcheck.mjs --stage D --outdir DIR
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath, loadPanel } from '../fullbrain/fb_lib.mjs';

const A = parseArgs({ stage: '', outdir: '', gO: '1', kc: '7.319', gE: '0.1', models: '', tag: '', tag2: '', cfgfile: 'refit_cfgs.json' }, 'see header');
const D = nativeData(), N = D.N, T = D.meta.types, C = D.meta.classes, ip = D.indptr, ix = D.indices, W = D.weights, minSyn = 6;
const { panel } = loadPanel('config/fullbrain_panel.json');
const outdir = argPath(A.outdir); fs.mkdirSync(outdir, { recursive: true });
const sgB = fs.readFileSync('public/data/ntsign.bin'), sign = new Float32Array(sgB.buffer.slice(sgB.byteOffset, sgB.byteOffset + sgB.byteLength));
const ofClass = (c) => { const r = []; for (let i = 0; i < N; i++) if (C[D.cls[i]] === c) r.push(i); return r; };
const ofT = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); return r; };
const ofRe = (re) => { const r = []; for (let i = 0; i < N; i++) if (re.test(T[i])) r.push(i); return r; };
const write = (name, obj) => { const txt = JSON.stringify(obj); fs.writeFileSync(`${outdir}/${name}`, txt); return crypto.createHash('sha256').update(txt).digest('hex').slice(0, 16); };

const ORN = panel.pools.orn_background, PN = ofClass('ALPN'), LN = ofClass('ALLN');
const mask = (a) => { const m = new Uint8Array(N); for (const i of a) m[i] = 1; return m; };
const isORN = mask(ORN), isPN = mask(PN), isLN = mask(LN), isAL = mask([...ORN, ...PN, ...LN]);
const exc = (s) => sign[s] > 0, inh = (s) => sign[s] < 0;
function edges(pred) { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push([k, 0]); return e; }
const cuts = {
  ORN_to_PN: edges((s, t) => isORN[s] && isPN[t]),
  ORN_to_LN: edges((s, t) => isORN[s] && isLN[t]),
  PN_to_LN: edges((s, t) => isPN[s] && isLN[t]),
  excLN_to_PN: edges((s, t) => isLN[s] && exc(s) && isPN[t]),
  inhLN_to_PN: edges((s, t) => isLN[s] && inh(s) && isPN[t]),
  inhLN_to_LN: edges((s, t) => isLN[s] && inh(s) && isLN[t]),
  excLN_to_LN: edges((s, t) => isLN[s] && exc(s) && isLN[t]),
  outside_to_AL: edges((s, t) => !isAL[s] && (isPN[t] || isLN[t])),
  AL_to_outside: edges((s, t) => (isPN[s] || isLN[s]) && !isAL[t]),
};
const groupsFor = (bgHz) => {
  const bgD = bgHz > 0 ? [{ cells: ORN, rate: bgHz }] : [];
  const conds = bgHz > 0
    ? [{ id: 'blank', meta: { protocol: `bg${bgHz}_steady` }, drives: [] }, { id: 'bg_off', meta: { protocol: `bg${bgHz}_off_at_onset` }, drives: [{ cells: ORN, rate: 0 }] }]
    : [{ id: 'blank', meta: { protocol: 'bg0_blank' }, drives: [] }, { id: 'dm1_pulse', meta: { protocol: 'bg0_DM1_+25Hz_100ms' }, drives: [{ cells: ofT('ORN_DM1'), rate: 25, off_ms: 100 }] }];
  const gs = [{ id: `bg${bgHz}|intact`, meta: { background_hz: bgHz, intervention: 'intact' }, background_drives: bgD, conditions: conds }];
  for (const [k, e] of Object.entries(cuts)) gs.push({ id: `bg${bgHz}|cut_${k}`, meta: { background_hz: bgHz, intervention: `cut_${k}`, edges: e.length }, background_drives: bgD, edge_gain: e, conditions: conds });
  for (const p of [0.1, 1.0]) gs.push({ id: `bg${bgHz}|preInh_${p}`, meta: { background_hz: bgHz, intervention: `preInh_${p}` }, background_drives: bgD, model: { preInh: p }, conditions: conds });
  return gs;
};
const CANDS_N = { N1: { gEA: 0.1, gO: 1 }, N1o2: { gEA: 0.1, gO: 2 }, N2: { gEall: 0.1, gO: 1 }, N2o2: { gEall: 0.1, gO: 2 } };
const CANDS = { A: { gE: 0.1, gO: 2, gK: 1, kc: 0 }, B: { gE: 0.1, gO: 1.5, gK: 2, kc: 3 }, C: { gE: 0.1, gO: 1, gK: 3, kc: 3 }, M: { gE: 0.1, gO: 1, gK: 1, kc: 7.319 } };
if (A.stage === 'S1') { stageS1(); process.exit(0); }
if (A.stage === 'S2') { stageS2(); process.exit(0); }
if (A.stage === 'K1') { stageK1(); process.exit(0); }
if (A.stage === 'L') { stageL(); process.exit(0); }
if (A.stage === 'V') { stageV(); process.exit(0); }
if (A.stage === 'K2') { stageK2(); process.exit(0); }
if (A.stage === 'K3') { stageK3(); process.exit(0); }
if (A.stage === 'C') { stageC(); process.exit(0); }
if (A.stage === 'P') { stageP(); process.exit(0); }
if (A.stage === 'P2') { stageP2(); process.exit(0); }
if (A.stage === 'H') { stageH(); process.exit(0); }
if (A.stage === 'O') { stageO(); process.exit(0); }
if (A.stage === 'V2') { stageV2(); process.exit(0); }
if (A.stage === 'U') { stageU(); process.exit(0); }
if (A.stage === 'R1' || A.stage === 'R2') { stageR(A.stage); process.exit(0); }
if (A.stage === 'D2') { stageD2(); process.exit(0); }
if (A.stage === 'MD') { stageMD(); process.exit(0); }
if (A.stage === 'D3') { stageD3(); process.exit(0); }
if (A.stage === 'S1L') { stageS1L(); process.exit(0); }
if (A.stage === 'N0') { stageN0(); process.exit(0); }
if (A.stage === 'D4') { stageD4(); process.exit(0); }
if (A.stage === 'F') { stageF(); process.exit(0); }
if (A.stage === 'X2F') { stageX2F(); process.exit(0); }
if (A.stage === 'MT') { stageMT(); process.exit(0); }
if (A.stage === 'AP') { stageAP(); process.exit(0); }
if (A.stage === 'GN') { for (const [k, c] of Object.entries(CANDS_N)) write(`gain_${k}.json`, candGainsN(c)); console.log(JSON.stringify({ stage: 'GN', wrote: Object.keys(CANDS_N) })); process.exit(0); }
if (A.stage === 'G') { for (const [k, c] of Object.entries(CANDS)) write(`gain_${k}.json`, candGains(c)); write('gain_none.json', []); console.log(JSON.stringify({ stage: 'G', wrote: Object.keys(CANDS) })); process.exit(0); }
if (A.stage === 'L2') { stageL2(); process.exit(0); }
if (A.stage !== 'D') throw new Error('--stage D|S1');
const groups = [0, 1, 6].flatMap(groupsFor);
const bins = Array.from({ length: 21 }, (_, i) => i * 50);
const readout = { types: ['DM1_lPN', 'VA2_adPN', 'V_ilPN', 'V_l2PN', 'DA2_lPN', 'lLN1_bc', 'MN9'],
  pools: { PN_all: PN, LN_all: LN, LN_exc: LN.filter(exc), LN_inh: LN.filter(inh), KC_all: ofRe(/^KC/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/) },
  bins_ms: bins, global_exclude: ORN };
const sha = write('mc_D.json', { name: 'MCD', graph: 'native', seeds: [1131, 1132, 1133, 1134, 1135], background: 'none', readout, groups,
  populations: { ORN: ORN.length, PN: PN.length, LN: LN.length, LN_exc: LN.filter(exc).length, LN_inh: LN.filter(inh).length } });
console.log(JSON.stringify({ groups: groups.length, items: groups.length * 2, cut_edges: Object.fromEntries(Object.entries(cuts).map(([k, v]) => [k, v.length])),
  populations: { ORN: ORN.length, PN: PN.length, LN: LN.length, LN_exc: LN.filter(exc).length, LN_inh: LN.filter(inh).length }, sha }));

// ---------------------------------------------------------------- S1: stability screen (.conn-agents/tasks/model-check-S-plan.md v2)
function stageS1() {
  const gEdges = (name, pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges('excLN_PN', (s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges('ORN_PN', (s, t) => isORN[s] && isPN[t]),
    PN_LN: gEdges('PN_LN', (s, t) => isPN[s] && isLN[t]), inhLN_PN: gEdges('inhLN_PN', (s, t) => isLN[s] && inh(s) && isPN[t]), ORN_LN: gEdges('ORN_LN', (s, t) => isORN[s] && isLN[t]) };
  const gain = (spec) => Object.entries(spec).filter(([, f]) => f !== 1).flatMap(([k, f]) => E[k].map((e) => [e, f]));
  const settings = [];
  for (const gE of [1, 0.75, 0.5, 0.35, 0.25, 0.1, 0]) for (const gO of [1, 1.5, 2, 3]) settings.push({ id: `gE${gE}_gO${gO}`, gE, gO, edge: { excLN_PN: gE, ORN_PN: gO } });
  settings.push({ id: 'alt_PNLN0.5', gE: 1, gO: 1, edge: { PN_LN: 0.5 } });
  settings.push({ id: 'alt_inhLNPN1.5_gE0.5', gE: 0.5, gO: 1, edge: { excLN_PN: 0.5, inhLN_PN: 1.5 } });
  settings.push({ id: 'alt_preInh1_gE0.5', gE: 0.5, gO: 1, edge: { excLN_PN: 0.5 }, model: { preInh: 1.0 } });
  settings.push({ id: 'alt_ORNLN1.5_gE0.5', gE: 0.5, gO: 1, edge: { excLN_PN: 0.5, ORN_LN: 1.5 } });
  const DM1 = ofT('ORN_DM1'), VA2 = ofT('ORN_VA2'), groups = [];
  for (const st of settings) {
    const eg = gain(st.edge), base = { setting: st.id, gE: st.gE, gO: st.gO, edge: st.edge, model: st.model || null };
    groups.push({ id: `${st.id}|bg0`, meta: { ...base, background_hz: 0 }, edge_gain: eg, model: st.model, conditions: [
      { id: 'blank', meta: { challenge: 'B0_blank' }, drives: [] },
      { id: 'dm1_pulse', meta: { challenge: 'B0_DM1_pulse' }, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] },
      { id: 'va2_pulse', meta: { challenge: 'B0_VA2_pulse' }, drives: [{ cells: VA2, rate: 25, off_ms: 100 }] }] });
    for (const bg of [1, 6]) groups.push({ id: `${st.id}|bg${bg}`, meta: { ...base, background_hz: bg }, edge_gain: eg, model: st.model,
      background_drives: [{ cells: ORN, rate: bg }], conditions: [
        { id: 'blank', meta: { challenge: `B${bg}_blank` }, drives: [] },
        { id: 'bg_off', meta: { challenge: `B${bg}_off` }, drives: [{ cells: ORN, rate: 0 }] }] });
  }
  const readout = { types: ['DM1_lPN', 'VA2_adPN', 'V_ilPN', 'V_l2PN', 'DA2_lPN'], pools: { PN_all: PN, LN_exc: LN.filter(exc), LN_inh: LN.filter(inh) },
    bins_ms: [0, 100, 500, 1000], global_exclude: ORN };
  const items = groups.reduce((a, g) => a + g.conditions.length, 0);
  const sha = write('mc_S1.json', { name: 'MCS1', graph: 'native', seeds: [1151, 1152, 1153, 1154, 1155, 1156, 1157, 1158, 1159, 1160], background: 'none', readout, groups,
    edges: Object.fromEntries(Object.entries(E).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'S1', settings: settings.length, groups: groups.length, items, items_per_setting: 7, edges: Object.fromEntries(Object.entries(E).map(([k, v]) => [k, v.length])), sha }));
}

// ---------------------------------------------------------------- S2: response battery for the S1 advancers + intact, B = 0 Hz
function stageS2() {
  const s1 = JSON.parse(fs.readFileSync(`${outdir}/../summary_S1.json`));
  const gEdges = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges((s, t) => isORN[s] && isPN[t]) };
  const settings = [{ id: 'intact', gE: 1, gO: 1 }, ...s1.advance.map((id) => { const m = id.match(/^gE([\d.]+)_gO([\d.]+)$/); return { id, gE: +m[1], gO: +m[2] }; })];
  const gain = (st) => [...(st.gE !== 1 ? E.excLN_PN.map((e) => [e, st.gE]) : []), ...(st.gO !== 1 ? E.ORN_PN.map((e) => [e, st.gO]) : [])];
  const ORNC = { DM1: ofT('ORN_DM1'), VA2: ofT('ORN_VA2'), CO2: ofT('ORN_V'), GEOSMIN: ofT('ORN_DA2') }; ORNC.DM1VA2 = [...ORNC.DM1, ...ORNC.VA2];
  const SUGAR = panel.stimuli.find((x) => x.id === 's9').driven, LOOM = [...ofT('LPLC2'), ...ofT('LC4')];
  const DNG100 = panel.stimuli.find((x) => x.id === 's1').driven, MDN = panel.stimuli.find((x) => x.id === 's4').driven;
  const doses = [1, 2, 3, 4, 6, 8, 11, 15, 19, 25];
  const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }];
  for (const [cue, cells] of Object.entries(ORNC)) for (const d of doses) conds.push({ id: `${cue}+${d}`, meta: { kind: 'odour', cue, inc: d }, drives: [{ cells, rate: d }] });
  conds.push({ id: 'sugar100', meta: { kind: 'pres', test: 'sugar_MN9' }, drives: [{ cells: SUGAR, rate: 100 }] },
    { id: 'loom100', meta: { kind: 'pres', test: 'loom_GF' }, drives: [{ cells: LOOM, rate: 100 }] },
    { id: 'dng100', meta: { kind: 'pres', test: 'DNg100_leg' }, drives: [{ cells: DNG100, rate: 100 }] },
    { id: 'mdn100', meta: { kind: 'pres', test: 'MDN_T3' }, drives: [{ cells: MDN, rate: 100 }] });
  const PN_TYPES = [...new Set(ofRe(/^[A-Z0-9]+_[a-z0-9]*PN$/).map((i) => T[i]))].sort();
  const readout = { types: [...PN_TYPES, 'MN9', 'DNp01'], pools: { PN_all: PN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/),
    leg: panel.pools.leg, leg_T1: panel.pools.leg_T1, leg_T3: panel.pools.leg_T3 }, bins_ms: [0, 100, 1000],
    global_exclude: [...new Set([...ORN, ...SUGAR, ...LOOM, ...DNG100, ...MDN])] };
  const groups = settings.map((st) => ({ id: st.id, meta: { setting: st.id, gE: st.gE, gO: st.gO, background_hz: 0 }, edge_gain: gain(st), conditions: conds }));
  const sha = write('mc_S2.json', { name: 'MCS2', graph: 'native', seeds: [1161, 1162, 1163, 1164, 1165], background: 'none', readout, groups, pn_types: PN_TYPES,
    targets: { DM1: ['DM1_lPN'], VA2: ['VA2_adPN'], DM1VA2: ['DM1_lPN', 'VA2_adPN'], CO2: ['V_ilPN', 'V_l2PN'], GEOSMIN: ['DA2_lPN'] }, s1_advance: s1.advance });
  console.log(JSON.stringify({ stage: 'S2', settings: settings.map((x) => x.id), conditions_per_setting: conds.length, items: conds.length * settings.length, pn_types: PN_TYPES.length, sha }));
}

// ---------------------------------------------------------------- K1: Kenyon-cell threshold sweep on the selective (gE 0.1) AL, B = 0 Hz
// Exploratory (5-hour autonomous block, user request 2026-11-22). kcThreshold (mV added to the KC spike threshold; calibrated 7.319)
// x gO at gE 0.1, plus the intact model. Per-cell KC counts (sparse) give effective fraction and DM1/VA2 overlap; MBON/DAN types per type.
function stageK1() {
  const gEdges = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges((s, t) => isORN[s] && isPN[t]) };
  const gain = (st) => [...(st.gE !== 1 ? E.excLN_PN.map((e) => [e, st.gE]) : []), ...(st.gO !== 1 ? E.ORN_PN.map((e) => [e, st.gO]) : [])];
  const settings = [{ id: 'intact', gE: 1, gO: 1, kc: 7.319 }];
  for (const gO of [1, 1.5, 2]) for (const kc of [7.319, 6, 5, 4, 3, 2, 1, 0]) settings.push({ id: `gE0.1_gO${gO}_kc${kc}`, gE: 0.1, gO, kc });
  const ORNC = { DM1: ofT('ORN_DM1'), VA2: ofT('ORN_VA2'), CO2: ofT('ORN_V'), GEOSMIN: ofT('ORN_DA2') };
  const SUGAR = panel.stimuli.find((x) => x.id === 's9').driven, LOOM = [...ofT('LPLC2'), ...ofT('LC4')];
  const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }];
  for (const [cue, d] of [['DM1', 8], ['DM1', 15], ['DM1', 25], ['VA2', 8], ['VA2', 15], ['VA2', 25], ['CO2', 25], ['GEOSMIN', 25]]) conds.push({ id: `${cue}+${d}`, meta: { kind: 'odour', cue, inc: d }, drives: [{ cells: ORNC[cue], rate: d }] });
  conds.push({ id: 'DM1VA2+15', meta: { kind: 'odour', cue: 'DM1VA2', inc: 15 }, drives: [{ cells: [...ORNC.DM1, ...ORNC.VA2], rate: 15 }] });
  conds.push({ id: 'sugar100', meta: { kind: 'pres' }, drives: [{ cells: SUGAR, rate: 100 }] }, { id: 'loom100', meta: { kind: 'pres' }, drives: [{ cells: LOOM, rate: 100 }] });
  const KC = ofRe(/^KC/), MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: ['DM1_lPN', 'VA2_adPN', 'V_ilPN', 'V_l2PN', 'DA2_lPN', 'MN9', 'DNp01', 'APL', 'DPM', ...MBON_T, ...DAN_T],
    pools: { PN_all: PN, LN_all: LN, KC_all: KC, KCab: ofRe(/^KCab/), KCg: ofRe(/^KCg/), KCapbp: ofRe(/^KCa'b'/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/) },
    sparse_cells: { KC: KC }, bins_ms: [0, 100, 500, 1000], global_exclude: [...new Set([...ORN, ...SUGAR, ...LOOM])] };
  const groups = settings.map((st) => ({ id: st.id, meta: { setting: st.id, gE: st.gE, gO: st.gO, kcThreshold: st.kc, background_hz: 0 }, edge_gain: gain(st), model: { kcThreshold: st.kc }, conditions: conds }));
  const sha = write('mc_K1.json', { name: 'MCK1', graph: 'native', seeds: [1171, 1172, 1173, 1174, 1175], background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'K1', settings: settings.length, conditions: conds.length, items: conds.length * settings.length, KC: KC.length, mbon_types: MBON_T.length, dan_types: DAN_T.length, sha }));
}

// ---------------------------------------------------------------- L: headline lesions (X1: L0-L5, fb_lesion definitions) under the intact
// model and a candidate (gE, gO, kcThreshold from --gE --gO --kc), each at ORN 6 Hz (the original X1 protocol) and 0 Hz; seeds 1101-1110.
function stageL() {
  const gEdges = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges((s, t) => isORN[s] && isPN[t]) };
  const gE = +A.gE, gO = +A.gO, kc = +A.kc;
  const cand = [...(gE !== 1 ? E.excLN_PN.map((e) => [e, gE]) : []), ...(gO !== 1 ? E.ORN_PN.map((e) => [e, gO]) : [])];
  const LPLC2 = mask(ofT('LPLC2')), LC4 = mask(ofT('LC4')), GF = mask(ofT('DNp01')), DNX = mask(ofT('DNp02', 'DNp04', 'DNp11'));
  const loom = (s) => LPLC2[s] || LC4[s];
  const cut = (pred) => gEdges(pred).map((e) => [e, 0]);
  const LES = { L0: [], L1: cut((s, t) => LPLC2[s] && GF[t]), L2: cut((s, t) => LC4[s] && GF[t]), L3: cut((s, t) => loom(s) && GF[t]),
    L4: cut((s, t) => loom(s) && DNX[t]), L5: cut((s) => GF[s]) };
  const models = [{ id: 'intact', edge: [], model: undefined }, { id: `cand_gE${gE}_gO${gO}_kc${kc}`, edge: cand, model: { kcThreshold: kc } }];
  const conds = [['loom_lplc2', ofT('LPLC2')], ['loom_lc4', ofT('LC4')], ['loom_both', [...ofT('LPLC2'), ...ofT('LC4')]]].map(([id, c]) => ({ id, meta: { stim: id }, drives: [{ cells: c, rate: 100 }] }));
  conds.unshift({ id: 'blank', meta: { stim: 'blank' }, drives: [] });
  const groups = [];
  for (const m of models) for (const bg of [6, 0]) for (const [L, e] of Object.entries(LES))
    groups.push({ id: `${m.id}|bg${bg}|${L}`, meta: { model: m.id, background_hz: bg, lesion: L, n_cut: e.length }, edge_gain: [...m.edge, ...e], model: m.model,
      background_drives: bg ? [{ cells: ORN, rate: bg }] : [], conditions: conds });
  const readout = { types: ['DNp01', 'DNp02', 'DNp04', 'DNp11', 'DNp70', 'PVLP122', 'PVLP151'], pools: { PN_all: PN, KC_all: ofRe(/^KC/), PPL1_all: ofRe(/^PPL1/) },
    bins_ms: [0, 100, 500, 1000], global_exclude: [...ORN, ...ofT('LPLC2'), ...ofT('LC4')] };
  const sha = write('mc_L.json', { name: 'MCL', graph: 'native', seeds: [1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110], background: 'none', readout, groups,
    lesions: Object.fromEntries(Object.entries(LES).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'L', groups: groups.length, items: groups.length * conds.length, lesions: Object.fromEntries(Object.entries(LES).map(([k, v]) => [k, v.length])), cand_edges: cand.length, sha }));
}

// ---------------------------------------------------------------- V: reward vs threat recruitment (exploratory) under intact and a candidate, B = 0 Hz.
// Cues: appetitive odours (DM1, VA2, DM1+VA2), aversive odours (CO2, geosmin), sugar GRNs, bitter GRNs, loom, blank. Pathway cuts locate the route:
// KC outputs cut (mushroom-body path), PN outputs to non-KC, non-AL targets cut (lateral-horn path). Acute recruitment only (no plasticity).
function stageV() {
  const gEdges = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges((s, t) => isORN[s] && isPN[t]) };
  const gE = +A.gE, gO = +A.gO, kc = +A.kc;
  const cand = [...(gE !== 1 ? E.excLN_PN.map((e) => [e, gE]) : []), ...(gO !== 1 ? E.ORN_PN.map((e) => [e, gO]) : [])];
  const KCm = mask(ofRe(/^KC/));
  const CUT = { none: [], cut_KC_out: gEdges((s) => KCm[s]).map((e) => [e, 0]), cut_PN_to_LH: gEdges((s, t) => isPN[s] && !KCm[t] && !isAL[t]).map((e) => [e, 0]) };
  const ORNC = { DM1: ofT('ORN_DM1'), VA2: ofT('ORN_VA2'), CO2: ofT('ORN_V'), GEOSMIN: ofT('ORN_DA2') };
  const cues = [['blank', [], 0, 'blank'], ['DM1+15', ORNC.DM1, 15, 'app_odour'], ['VA2+15', ORNC.VA2, 15, 'app_odour'], ['DM1VA2+15', [...ORNC.DM1, ...ORNC.VA2], 15, 'app_odour'],
    ['CO2+25', ORNC.CO2, 25, 'av_odour'], ['GEOSMIN+25', ORNC.GEOSMIN, 25, 'av_odour'], ['sugar100', ofT('LB3b', 'LB3c'), 100, 'app_taste'], ['bitter100', ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), 100, 'av_taste'],
    ['loom100', [...ofT('LPLC2'), ...ofT('LC4')], 100, 'threat_visual']];
  const conds = cues.map(([id, cells, rate, kind]) => ({ id, meta: { kind }, drives: cells.length ? [{ cells, rate }] : [] }));
  const models = [{ id: 'intact', edge: [], model: undefined }, { id: `cand_gE${gE}_gO${gO}_kc${kc}`, edge: cand, model: { kcThreshold: kc } }];
  const groups = [];
  for (const m of models) for (const [c, e] of Object.entries(CUT)) groups.push({ id: `${m.id}|${c}`, meta: { model: m.id, cut: c, n_cut: e.length }, edge_gain: [...m.edge, ...e], model: m.model, conditions: conds });
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: ['DM1_lPN', 'VA2_adPN', 'V_ilPN', 'V_l2PN', 'DA2_lPN', 'MN9', 'DNp01', 'APL', 'DPM', ...MBON_T, ...DAN_T],
    pools: { PN_all: PN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/), PPL2_all: ofRe(/^PPL2/), PAL_all: ofRe(/^PAL/) },
    sparse_cells: { KC: ofRe(/^KC/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_V.json', { name: 'MCV', graph: 'native', seeds: [1181, 1182, 1183, 1184, 1185, 1186, 1187, 1188, 1189, 1190], background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T,
    cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'V', groups: groups.length, items: groups.length * conds.length, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), sha }));
}

// ---------------------------------------------------------------- K2: combinatorial odours. Kenyon cells need coincident input from several
// glomeruli, so single-glomerulus cues under-test the MB. Random sets of k ORN types (k = 1, 2, 4, 8, 16; 3 draws each, mulberry32 seed 2211)
// at +15 Hz per ORN, plus DM1+VA2 and a 6-type food-like set, on intact and gE 0.1 with gO {1, 2} x kcThreshold {7.319, 3, 0}; B = 0 Hz.
// Also a stability check of the gE 0.1 AL under broad input (S1 only tested single-glomerulus pulses).
function stageK2(K3 = false) {
  const gEdges = (pred) => { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; };
  const E = { excLN_PN: gEdges((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges((s, t) => isORN[s] && isPN[t]) };
  const gain = (st) => [...(st.gE !== 1 ? E.excLN_PN.map((e) => [e, st.gE]) : []), ...(st.gO !== 1 ? E.ORN_PN.map((e) => [e, st.gO]) : [])];
  const settings = [{ id: 'intact', gE: 1, gO: 1, kc: 7.319 }];
  for (const gO of [1, 2]) for (const kc of [7.319, 3, 0]) settings.push({ id: `gE0.1_gO${gO}_kc${kc}`, gE: 0.1, gO, kc });
  const ornTypes = [...new Set(ORN.map((i) => T[i]))].filter((t) => /^ORN_/.test(t)).sort();
  let a = 2211 >>> 0; const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const draw = (k) => { const p = [...ornTypes]; for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } return p.slice(0, k).sort(); };
  const conds = [{ id: 'blank', meta: { kind: 'blank', k: 0, types: [] }, drives: [] }];
  for (const k of [1, 2, 4, 8, 16]) for (let d = 0; d < 3; d++) { const ts = draw(k); conds.push({ id: `rand${k}_${d}`, meta: { kind: 'random', k, draw: d, types: ts }, drives: [{ cells: ofT(...ts), rate: 15 }] }); }
  const food = ['ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'].filter((t) => ornTypes.includes(t));
  conds.push({ id: 'DM1VA2+15', meta: { kind: 'named', k: 2, types: ['ORN_DM1', 'ORN_VA2'] }, drives: [{ cells: ofT('ORN_DM1', 'ORN_VA2'), rate: 15 }] });
  conds.push({ id: 'foodlike+15', meta: { kind: 'named', k: food.length, types: food, note: 'approximate vinegar-like glomerular set, not from measured ORN data' }, drives: [{ cells: ofT(...food), rate: 15 }] });
  const KC = ofRe(/^KC/), MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: ['APL', 'DPM', ...MBON_T, ...DAN_T], pools: { PN_all: PN, LN_all: LN, KC_all: KC, MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/) },
    sparse_cells: { KC, PN }, bins_ms: [0, 100, 500, 1000], global_exclude: ORN };
  if (K3) return { conds, readout, MBON_T, DAN_T, ornTypes, E };
  const groups = settings.map((st) => ({ id: st.id, meta: { setting: st.id, gE: st.gE, gO: st.gO, kcThreshold: st.kc, background_hz: 0 }, edge_gain: gain(st), model: { kcThreshold: st.kc }, conditions: conds }));
  const sha = write('mc_K2.json', { name: 'MCK2', graph: 'native', seeds: [1191, 1192, 1193, 1194, 1195], background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T, orn_types: ornTypes });
  console.log(JSON.stringify({ stage: 'K2', settings: settings.length, conditions: conds.length, items: conds.length * settings.length, orn_types: ornTypes.length, food, sha }));
}

// ---------------------------------------------------------------- K3: alternative routes to a sparse, odour-specific KC code on the gE 0.1 AL.
// Same 18 cues and seeds as K2. Knobs: gO (ORN->PN), gK (ALPN->KC edge gain), kcThreshold.
function stageK3() {
  const { conds, readout, MBON_T, DAN_T, ornTypes, E } = stageK2(true);
  const KCm = mask(ofRe(/^KC/)), PK = []; for (let s = 0; s < N; s++) if (isPN[s]) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && KCm[ix[k]]) PK.push(k);
  const S = [[2, 1, 1], [2.5, 1, 0], [3, 1, 0], [1, 1.5, 7.319], [1, 2, 7.319], [1, 3, 7.319], [1, 2, 3], [1, 3, 3], [2, 1.5, 3], [2, 1.5, 7.319], [1.5, 2, 3]];
  const groups = S.map(([gO, gK, kc]) => { const id = `gE0.1_gO${gO}_gK${gK}_kc${kc}`;
    const eg = [...E.excLN_PN.map((e) => [e, 0.1]), ...(gO !== 1 ? E.ORN_PN.map((e) => [e, gO]) : []), ...(gK !== 1 ? PK.map((e) => [e, gK]) : [])];
    return { id, meta: { setting: id, gE: 0.1, gO, gK, kcThreshold: kc, background_hz: 0 }, edge_gain: eg, model: { kcThreshold: kc }, conditions: conds }; });
  const sha = write('mc_K3.json', { name: 'MCK3', graph: 'native', seeds: [1191, 1192, 1193, 1194, 1195], background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T, orn_types: ornTypes, pn_kc_edges: PK.length });
  console.log(JSON.stringify({ stage: 'K3', settings: groups.length, items: groups.length * conds.length, pn_kc_edges: PK.length, sha }));
}

// candidate settings used by C and P (from K2/K3): gE on excLN->PN, gO on ORN->PN, gK on ALPN->KC, kcThreshold
function candGains(c) {
  const KCm = mask(ofRe(/^KC/)), eg = [];
  for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) { if (W[k] < minSyn) continue; const t = ix[k];
    if (isLN[s] && exc(s) && isPN[t] && c.gE !== 1) eg.push([k, c.gE]); else if (isORN[s] && isPN[t] && c.gO !== 1) eg.push([k, c.gO]); else if (isPN[s] && KCm[t] && c.gK !== 1) eg.push([k, c.gK]); }
  return eg;
}
// ---------------------------------------------------------------- C: long-window stability confirmation of candidates A, B, C (and M, the minimal gE-only change).
// 5 s drive windows (late = last second), 30 seeds (1201-1230). Challenges: B0 blank; B0 DM1 / VA2 / food-like +25 Hz for 100 ms then off;
// B0 food-like +15 Hz sustained; B1 blank; B1 off; B6 blank; B6 off; B6 food-like +15 Hz sustained. Ignition = last-second all-PN mean > 20 Hz.
function stageC() {
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), DM1 = ofT('ORN_DM1'), VA2 = ofT('ORN_VA2'), groups = [];
  for (const [name, c] of Object.entries(CANDS)) { const eg = candGains(c), base = { cand: name, ...c };
    groups.push({ id: `${name}|bg0`, meta: { ...base, background_hz: 0 }, edge_gain: eg, model: { kcThreshold: c.kc }, conditions: [
      { id: 'blank', meta: { challenge: 'B0_blank' }, drives: [] }, { id: 'dm1_pulse', meta: { challenge: 'B0_DM1_pulse' }, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] },
      { id: 'va2_pulse', meta: { challenge: 'B0_VA2_pulse' }, drives: [{ cells: VA2, rate: 25, off_ms: 100 }] }, { id: 'food_pulse', meta: { challenge: 'B0_food_pulse' }, drives: [{ cells: food, rate: 25, off_ms: 100 }] },
      { id: 'food_on', meta: { challenge: 'B0_food_sustained' }, drives: [{ cells: food, rate: 15 }] }] });
    for (const bg of [1, 6]) groups.push({ id: `${name}|bg${bg}`, meta: { ...base, background_hz: bg }, edge_gain: eg, model: { kcThreshold: c.kc }, background_drives: [{ cells: ORN, rate: bg }],
      conditions: [{ id: 'blank', meta: { challenge: `B${bg}_blank` }, drives: [] }, { id: 'bg_off', meta: { challenge: `B${bg}_off` }, drives: [{ cells: ORN, rate: 0 }] },
        ...(bg === 6 ? [{ id: 'food_on', meta: { challenge: 'B6_food_sustained' }, drives: [{ cells: food, rate: 6 + 15 }] }] : [])] });
  }
  const readout = { types: ['DM1_lPN', 'VA2_adPN'], pools: { PN_all: PN, LN_all: LN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/) }, bins_ms: [0, 100, 1000, 4000, 5000], global_exclude: ORN };
  const seeds = Array.from({ length: 30 }, (_, i) => 1201 + i);
  const sha = write('mc_C.json', { name: 'MCC', graph: 'native', seeds, background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 5700] }, readout, groups, cands: CANDS });
  console.log(JSON.stringify({ stage: 'C', groups: groups.length, items: groups.reduce((a, g) => a + g.conditions.length, 0), conds_per_group: groups.map((g) => g.conditions.length), sha }));
}
// ---------------------------------------------------------------- P: why is PAM silent? Drive each of the top-20 non-KC presynaptic types of PAM (by synapses, w >= minSyn)
// at 100 Hz, all 20 together, PAM itself (positive control), sugar and bitter GRNs; intact and candidate A; B = 0 Hz; 5 seeds.
function stageP() {
  const PAMm = mask(ofRe(/^PAM\d/)), KCm = mask(ofRe(/^KC/)), syn = new Map();
  for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && PAMm[ix[k]] && !KCm[s] && !PAMm[s]) syn.set(T[s], (syn.get(T[s]) || 0) + W[k]);
  const top = [...syn.entries()].sort((a, b) => b[1] - a[1]).slice(0, 20).map(([t]) => t);
  const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }, { id: 'sugar100', meta: { kind: 'taste' }, drives: [{ cells: ofT('LB3b', 'LB3c'), rate: 100 }] },
    { id: 'bitter100', meta: { kind: 'taste' }, drives: [{ cells: ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), rate: 100 }] },
    { id: 'PAM_self', meta: { kind: 'control' }, drives: [{ cells: ofRe(/^PAM\d/).slice(0, 0).concat(ofT('PAM01')), rate: 100 }] },
    ...top.map((t) => ({ id: `up_${t}`, meta: { kind: 'upstream', type: t, syn: syn.get(t), n: ofT(t).length }, drives: [{ cells: ofT(t), rate: 100 }] })),
    { id: 'up_all20', meta: { kind: 'upstream_all' }, drives: [{ cells: ofT(...top), rate: 100 }] }];
  const DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: [...DAN_T, ...top, 'MN9'], pools: { PAM_all: ofRe(/^PAM\d/), PPL1_all: ofRe(/^PPL1/), KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/) } };
  const groups = [{ id: 'intact', meta: { model: 'intact' }, conditions: conds }, { id: 'candA', meta: { model: 'A', ...CANDS.A }, edge_gain: candGains(CANDS.A), model: { kcThreshold: CANDS.A.kc }, conditions: conds }];
  const sha = write('mc_P.json', { name: 'MCP', graph: 'native', seeds: [1241, 1242, 1243, 1244, 1245], background: 'none', readout, groups, upstream: top.map((t) => [t, syn.get(t), ofT(t).length]), dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'P', items: conds.length * 2, upstream: top, sha }));
}

// ---------------------------------------------------------------- P2: does restoring PAM's weak inputs let reward cues recruit PAM? minSyn 6 keeps 33% of PAM
// input synapses (PPL1 71%, MBON 89%). syn_floor 3 keeps edges with 3-5 synapses onto the listed targets at their own conductance (fb_screen).
// Groups: candidate A; A + PAM floor 3; A + DAN (PAM + PPL1) floor 3; A + PAM inputs x3 (crude gain); intact + DAN floor 3. B = 0 Hz, 10 seeds.
function stageP2() {
  const PAM = ofRe(/^PAM\d/), PPL1 = ofRe(/^PPL1/), PAMm = mask(PAM), eA = candGains(CANDS.A);
  const pamIn = gEdges2((s, t) => PAMm[t]).map((k) => [k, 3]);
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2');
  const cues = [['blank', [], 0], ['sugar100', ofT('LB3b', 'LB3c'), 100], ['bitter100', ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), 100], ['DM1VA2+15', ofT('ORN_DM1', 'ORN_VA2'), 15],
    ['foodlike+15', food, 15], ['CO2+25', ofT('ORN_V'), 25], ['GEOSMIN+25', ofT('ORN_DA2'), 25], ['loom100', [...ofT('LPLC2'), ...ofT('LC4')], 100]];
  const conds = cues.map(([id, cells, rate]) => ({ id, meta: { cue: id }, drives: cells.length ? [{ cells, rate }] : [] }));
  const mA = { kcThreshold: CANDS.A.kc };
  const groups = [{ id: 'candA', meta: { model: 'A', fix: 'none' }, edge_gain: eA, model: mA, conditions: conds },
    { id: 'candA|PAMfloor3', meta: { model: 'A', fix: 'PAM floor 3' }, edge_gain: eA, model: mA, syn_floor: [{ cells: PAM, min: 3 }], conditions: conds },
    { id: 'candA|DANfloor3', meta: { model: 'A', fix: 'PAM+PPL1 floor 3' }, edge_gain: eA, model: mA, syn_floor: [{ cells: [...PAM, ...PPL1], min: 3 }], conditions: conds },
    { id: 'candA|PAMin_x3', meta: { model: 'A', fix: 'PAM inputs x3' }, edge_gain: [...eA, ...pamIn], model: mA, conditions: conds },
    { id: 'intact|DANfloor3', meta: { model: 'intact', fix: 'PAM+PPL1 floor 3' }, syn_floor: [{ cells: [...PAM, ...PPL1], min: 3 }], conditions: conds }];
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: [...DAN_T, ...MBON_T, 'MN9', 'DNp01'], pools: { PAM_all: PAM, PPL1_all: PPL1, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PN_all: PN }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_P2.json', { name: 'MCP2', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1251 + i), background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'P2', groups: groups.length, items: groups.length * conds.length, pam_in_edges: pamIn.length, sha }));
}
function gEdges2(pred) { const e = []; for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && pred(s, ix[k])) e.push(k); return e; }

// ---------------------------------------------------------------- H: hunger state (Phase B, exploratory). The model represents hunger only as octopamine release
// (AKHR OA neurons, OA-VUMa/VPM; static, fb_screen oa_release) lowering target thresholds (<= 2 mV). States: fed (2 Hz, default), AKHR 7 Hz, AKHR 12 Hz
// ("fully starved"), all OA 12 Hz. Models: intact and candidate A. Cues: sugar at 3 doses, bitter, food-like odour, CO2, loom, walking command (DNg100). B = 0 Hz.
function stageH() {
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), SUG = ofT('LB3b', 'LB3c');
  const DNG100 = panel.stimuli.find((x) => x.id === 's1').driven;
  const cues = [['blank', [], 0], ['sugar25', SUG, 25], ['sugar50', SUG, 50], ['sugar100', SUG, 100], ['bitter100', ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), 100],
    ['foodlike+15', food, 15], ['CO2+25', ofT('ORN_V'), 25], ['loom100', [...ofT('LPLC2'), ...ofT('LC4')], 100], ['dng100', DNG100, 100]];
  const conds = cues.map(([id, cells, rate]) => ({ id, meta: { cue: id }, drives: cells.length ? [{ cells, rate }] : [] }));
  const states = [['fed', null], ['akhr7', { akhr_hz: 7 }], ['akhr12', { akhr_hz: 12 }], ['allOA12', { all_hz: 12 }]];
  const models = [['intact', [], undefined], ['candA', candGains(CANDS.A), { kcThreshold: CANDS.A.kc }]];
  const groups = [];
  for (const [mid, eg, mo] of models) for (const [sid, oa] of states) groups.push({ id: `${mid}|${sid}`, meta: { model: mid, state: sid, oa }, edge_gain: eg, model: mo, ...(oa ? { oa_release: oa } : {}), conditions: conds });
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: ['MN9', 'DNp01', ...DAN_T, ...MBON_T], pools: { PAM_all: ofRe(/^PAM\d/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), KC_all: ofRe(/^KC/), PN_all: PN,
    OA_all: ofRe(/^OA-/), leg: panel.pools.leg, IPC: ofRe(/^IPC/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_H.json', { name: 'MCH', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1261 + i), background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'H', groups: groups.length, items: groups.length * conds.length, sha, ipc: ofRe(/^IPC/).length, oa: ofRe(/^OA-/).length }));
}

// ---------------------------------------------------------------- O: odour identity decoding from PN vs KC population responses (exploratory).
// 12 random 4-glomerulus odours (mulberry32 seed 3301, distinct sets) at +15 Hz per ORN + blank; 20 noise seeds (independent trials, 1301-1320);
// models intact, A, B, C, M. Per-cell drive-window counts for all ALPNs and KCs (sparse) feed a leave-one-seed-out classifier in the stats.
function stageO() {
  const ornTypes = [...new Set(ORN.map((i) => T[i]))].filter((t) => /^ORN_/.test(t)).sort();
  let a = 3301 >>> 0; const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const seen = new Set(), odours = [];
  while (odours.length < 12) { const p = [...ornTypes]; for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
    const ts = p.slice(0, 4).sort(), key = ts.join(','); if (!seen.has(key)) { seen.add(key); odours.push(ts); } }
  const conds = [{ id: 'blank', meta: { odour: -1, types: [] }, drives: [] }, ...odours.map((ts, k) => ({ id: `od${k}`, meta: { odour: k, types: ts }, drives: [{ cells: ofT(...ts), rate: 15 }] }))];
  const groups = [{ id: 'intact', meta: { model: 'intact' }, conditions: conds },
    ...['A', 'B', 'C', 'M'].map((c) => ({ id: `cand${c}`, meta: { model: c, ...CANDS[c] }, edge_gain: candGains(CANDS[c]), model: { kcThreshold: CANDS[c].kc }, conditions: conds }))];
  const readout = { pools: { PN_all: PN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/) }, sparse_cells: { PN, KC: ofRe(/^KC/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_O.json', { name: 'MCO', graph: 'native', seeds: Array.from({ length: 20 }, (_, i) => 1301 + i), background: 'none', readout, groups, odours });
  console.log(JSON.stringify({ stage: 'O', groups: groups.length, items: groups.length * conds.length, sha }));
}

// ---------------------------------------------------------------- V2 (after the Codex audit conn-codex-explore5h): intensity-matched appetitive vs aversive odours
// (each cue at +10 and +25 Hz), anatomically selected lateral-horn cut (ALPN -> types /^LH/) vs its complement (ALPN -> other non-KC, non-AL targets),
// and model M (gE only) next to intact and A to separate the AL change from gO/KC changes. B = 0 Hz, 10 seeds.
function stageV2() {
  const KCm = mask(ofRe(/^KC/)), isLHt = (t) => /^LH/.test(T[t]);
  const CUT = { none: [], cut_PN_LH: gEdges2((s, t) => isPN[s] && isLHt(t)).map((e) => [e, 0]),
    cut_PN_nonLH: gEdges2((s, t) => isPN[s] && !KCm[t] && !isAL[t] && !isLHt(t)).map((e) => [e, 0]) };
  const ORNC = { DM1: ofT('ORN_DM1'), VA2: ofT('ORN_VA2'), DM1VA2: ofT('ORN_DM1', 'ORN_VA2'), food: ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'),
    CO2: ofT('ORN_V'), GEOSMIN: ofT('ORN_DA2') };
  const val = { DM1: 'app', VA2: 'app', DM1VA2: 'app', food: 'app', CO2: 'av', GEOSMIN: 'av' };
  const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }];
  for (const [cue, cells] of Object.entries(ORNC)) for (const r of [10, 25]) conds.push({ id: `${cue}+${r}`, meta: { kind: 'odour', cue, rate: r, valence: val[cue] }, drives: [{ cells, rate: r }] });
  conds.push({ id: 'sugar100', meta: { kind: 'taste', valence: 'app' }, drives: [{ cells: ofT('LB3b', 'LB3c'), rate: 100 }] },
    { id: 'bitter100', meta: { kind: 'taste', valence: 'av' }, drives: [{ cells: ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), rate: 100 }] },
    { id: 'loom100', meta: { kind: 'visual', valence: 'av' }, drives: [{ cells: [...ofT('LPLC2'), ...ofT('LC4')], rate: 100 }] });
  const models = [['intact', [], undefined], ['candM', candGains(CANDS.M), { kcThreshold: CANDS.M.kc }], ['candA', candGains(CANDS.A), { kcThreshold: CANDS.A.kc }]];
  const groups = [];
  for (const [mid, eg, mo] of models) for (const [c, e] of Object.entries(CUT)) groups.push({ id: `${mid}|${c}`, meta: { model: mid, cut: c, n_cut: e.length }, edge_gain: [...eg, ...e], model: mo, conditions: conds });
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: [...DAN_T, ...MBON_T, 'MN9', 'DNp01'], pools: { PAM_all: ofRe(/^PAM\d/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), KC_all: ofRe(/^KC/), PN_all: PN, LH_all: ofRe(/^LH/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_V2.json', { name: 'MCV2', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1331 + i), background: 'none', readout, groups, mbon_types: MBON_T, dan_types: DAN_T,
    cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'V2', groups: groups.length, items: groups.length * conds.length, conds: conds.length, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), sha }));
}
// ---------------------------------------------------------------- L2: causal test of the GF backup routes. Cut DNp70 -> GF, PVLP122 -> GF, PVLP151 -> GF (alone, with L3, all three
// with L3; and with L2 for the LC4 stimulus) under intact and M at ORN 6 Hz (X1 protocol). If M's larger resilience runs through these routes, cutting
// them should bring M's L3 loss toward intact's. Seeds 1101-1110.
function stageL2() {
  const LPLC2 = mask(ofT('LPLC2')), LC4 = mask(ofT('LC4')), GF = mask(ofT('DNp01')), loom = (s) => LPLC2[s] || LC4[s];
  const cut = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const B = { DNp70: cut((s, t) => T[s] === 'DNp70' && GF[t]), PVLP122: cut((s, t) => T[s] === 'PVLP122' && GF[t]), PVLP151: cut((s, t) => T[s] === 'PVLP151' && GF[t]) };
  const L3 = cut((s, t) => loom(s) && GF[t]), L2 = cut((s, t) => LC4[s] && GF[t]), allB = [...B.DNp70, ...B.PVLP122, ...B.PVLP151];
  const LES = { L0: [], L3, L2, bDNp70: B.DNp70, bPVLP122: B.PVLP122, bPVLP151: B.PVLP151, bAll: allB, L3_bDNp70: [...L3, ...B.DNp70], L3_bPVLP122: [...L3, ...B.PVLP122],
    L3_bPVLP151: [...L3, ...B.PVLP151], L3_bAll: [...L3, ...allB], L2_bAll: [...L2, ...allB] };
  const conds = [['blank', []], ['loom_lc4', ofT('LC4')], ['loom_both', [...ofT('LPLC2'), ...ofT('LC4')]]].map(([id, c]) => ({ id, meta: { stim: id }, drives: c.length ? [{ cells: c, rate: 100 }] : [] }));
  const models = [['intact', [], undefined], ['candM', candGains(CANDS.M), { kcThreshold: CANDS.M.kc }]];
  const groups = [];
  for (const [mid, eg, mo] of models) for (const [L, e] of Object.entries(LES)) groups.push({ id: `${mid}|bg6|${L}`, meta: { model: mid, lesion: L, n_cut: e.length, background_hz: 6 }, edge_gain: [...eg, ...e], model: mo,
    background_drives: [{ cells: ORN, rate: 6 }], conditions: conds });
  const readout = { types: ['DNp01', 'DNp70', 'PVLP122', 'PVLP151', 'DNp02', 'DNp04', 'DNp11'], pools: { PN_all: PN }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_L2.json', { name: 'MCL2', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1101 + i), background: 'none', readout, groups,
    lesions: Object.fromEntries(Object.entries(LES).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'L2', groups: groups.length, items: groups.length * conds.length, lesions: Object.fromEntries(Object.entries(LES).map(([k, v]) => [k, v.length])), sha }));
}

// ---------------------------------------------------------------- U: is the ignited AL what keeps sugar from driving MDN (backward walking)? Leg sugar GRNs
// (LgLG3, LgLG4, LgAG2, as calib_eval ALL_SUGAR) at 150 Hz and labellar sugar at 100 Hz; intact and M; ORN 0 and 6 Hz. 10 seeds.
function stageU() {
  const LEG = ofT('LgLG3', 'LgLG4', 'LgAG2'), LAB = ofT('LB3b', 'LB3c'), MDN = ofT('MDN');
  const conds = [{ id: 'blank', meta: {}, drives: [] }, { id: 'legsugar150', meta: {}, drives: [{ cells: LEG, rate: 150 }] }, { id: 'labsugar100', meta: {}, drives: [{ cells: LAB, rate: 100 }] }];
  const groups = [];
  for (const [mid, eg, mo] of [['intact', [], undefined], ['candM', candGains(CANDS.M), { kcThreshold: CANDS.M.kc }]]) for (const bg of [0, 6])
    groups.push({ id: `${mid}|bg${bg}`, meta: { model: mid, background_hz: bg }, edge_gain: eg, model: mo, background_drives: bg ? [{ cells: ORN, rate: bg }] : [], conditions: conds });
  const readout = { types: ['MDN', 'MN9', 'DNg100', 'DNp09', 'DNa02'], pools: { PN_all: PN, LN_all: LN, leg_T1: panel.pools.leg_T1, leg_T3: panel.pools.leg_T3, PPL1_all: ofRe(/^PPL1/) }, bins_ms: [0, 100, 500, 1000],
    input_targets: { MDN }, global_exclude: [...ORN, ...LEG, ...LAB] };
  const sha = write('mc_U.json', { name: 'MCU', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1341 + i), background: 'none', readout, groups, n_leg: LEG.length, n_mdn: MDN.length });
  console.log(JSON.stringify({ stage: 'U', groups: groups.length, items: groups.length * 3, n_leg: LEG.length, n_mdn: MDN.length, sha }));
}

// ---------------------------------------------------------------- R1/R2: refit models (manifest/refit_cfgs.json, from scripts/lesion/calib_search_gain.mjs) vs intact.
// --models refitM_mu,refitC_mu,...  R1 = stability (5 s windows, 10 seeds); R2 = response battery (1 s, 10 seeds). Edge gains = the candidate the refit used.
function stageR(which) {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/refit_cfgs.json`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const gainsOf = (n) => { const m = n.match(/^refit(?:v2_)?(N\w*?)(?:_r\d+)?_(mu|best)$/); if (m) return candGainsN(CANDS_N[m[1]]); const c = n.match(/^refit(?:v2_)?([A-Z])/); return c && CANDS[c[1]] ? candGains(CANDS[c[1]]) : []; };
  const models = [['intact', [], undefined], ...A.models.split(',').map((n) => { const c = cfgs[n];
    return [n, gainsOf(n), Object.fromEntries(KEYS.map((k) => [k, c[k]]))]; })];
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), DM1 = ofT('ORN_DM1');
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const groups = [];
  if (which === 'R1') {
    for (const [mid, eg, mo] of models) {
      groups.push({ id: `${mid}|bg0`, meta: { model: mid, background_hz: 0 }, edge_gain: eg, model: mo, conditions: [
        { id: 'blank', meta: { challenge: 'B0_blank' }, drives: [] }, { id: 'dm1_pulse', meta: { challenge: 'B0_DM1_pulse' }, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] },
        { id: 'food_pulse', meta: { challenge: 'B0_food_pulse' }, drives: [{ cells: food, rate: 25, off_ms: 100 }] }, { id: 'food_on', meta: { challenge: 'B0_food_sustained' }, drives: [{ cells: food, rate: 15 }] }] });
      for (const bg of [1, 6]) groups.push({ id: `${mid}|bg${bg}`, meta: { model: mid, background_hz: bg }, edge_gain: eg, model: mo, background_drives: [{ cells: ORN, rate: bg }], conditions: [
        { id: 'blank', meta: { challenge: `B${bg}_blank` }, drives: [] }, { id: 'bg_off', meta: { challenge: `B${bg}_off` }, drives: [{ cells: ORN, rate: 0 }] },
        { id: 'food_on', meta: { challenge: `B${bg}_food_sustained` }, drives: [{ cells: food, rate: bg + 15 }] }] });
    }
    const readout = { types: ['DM1_lPN', 'FR1', 'SLP314', 'AN09A005'], pools: { PN_all: PN, LN_all: LN, LN_exc: LN.filter(exc), KC_all: ofRe(/^KC/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/),
      CX: ofClass('CX'), DLMn: ofRe(/^DLMn/), DVMn: ofRe(/^DVMn/) }, bins_ms: [0, 100, 1000, 4000, 5000], global_exclude: ORN };
    const sha = write(`mc_${A.tag || 'R1'}.json`, { name: 'MCR1', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1351 + i), background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 5700] }, readout, groups, models: models.map((m) => m[0]) });
    console.log(JSON.stringify({ stage: 'R1', groups: groups.length, conds_per_group: groups.map((g) => g.conditions.length), sha })); return;
  }
  const LEG = ofT('LgLG3', 'LgLG4', 'LgAG2'), DNG100 = panel.stimuli.find((x) => x.id === 's1').driven, MDNd = panel.stimuli.find((x) => x.id === 's4').driven;
  const k2 = JSON.parse(fs.readFileSync(`${outdir}/mc_K2.json`)).groups[0].conditions.filter((c) => c.meta.kind === 'random' && (c.meta.k === 4 || c.meta.k === 16));
  const cues = [['blank', []], ['foodlike+15', food, 15], ['DM1VA2+15', ofT('ORN_DM1', 'ORN_VA2'), 15], ['CO2+25', ofT('ORN_V'), 25], ['GEOSMIN+25', ofT('ORN_DA2'), 25],
    ['labsugar100', ofT('LB3b', 'LB3c'), 100], ['legsugar150', LEG, 150], ['bitter100', ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), 100], ['loom100', [...ofT('LPLC2'), ...ofT('LC4')], 100],
    ['dng100', DNG100, 100], ['mdn100', MDNd, 100]];
  const conds = cues.map(([id, cells, rate]) => ({ id, meta: { cue: id }, drives: cells.length ? [{ cells, rate }] : [] }));
  for (const c of k2) conds.push({ id: c.id, meta: { cue: c.id, k: c.meta.k, types: c.meta.types }, drives: c.drives });
  for (const [mid, eg, mo] of models) groups.push({ id: mid, meta: { model: mid, background_hz: 0 }, edge_gain: eg, model: mo, conditions: conds });
  const readout = { types: ['MN9', 'MDN', 'DNp01', 'DNp02', 'DNp04', 'DNp11', 'DNg100', 'DM1_lPN', 'VA2_adPN', ...DAN_T, ...MBON_T],
    pools: { PN_all: PN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/), PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/), leg: panel.pools.leg, leg_T1: panel.pools.leg_T1, leg_T3: panel.pools.leg_T3 },
    sparse_cells: { KC: ofRe(/^KC/) }, bins_ms: [0, 100, 500, 1000], global_exclude: [...ORN, ...LEG] };
  const sha = write(`mc_${A.tag2 || 'R2'}.json`, { name: 'MCR2', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1361 + i), background: 'none', readout, groups, models: models.map((m) => m[0]), mbon_types: MBON_T, dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'R2', groups: groups.length, conds: conds.length, sha }));
}

// ---------------------------------------------------------------- D2: where does the persistent PPL1 activity of the refit models come from? Protocols: ORN 1 Hz blank,
// ORN 0 Hz DM1 +25 Hz for 100 ms then off; 3 s windows (persistence = last second). Cuts (edges at minSyn 6): inputs to PPL1 from MBON / DAN (incl. PPL1) / KC /
// all other cells; PPL1 outputs to MBON; all PPL1 outputs. Models refitC_mu and refitM_mu (manifest/refit_cfgs.json). 5 seeds.
function stageD2() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/refit_cfgs.json`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const P1 = mask(ofRe(/^PPL1/)), MB = mask(ofRe(/^MBON/)), DAN = mask(ofRe(/^(PAM\d|PPL1|PPL2|PAL)/)), KCm = mask(ofRe(/^KC/));
  const cut = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const CUT = { none: [], in_from_MBON: cut((s, t) => P1[t] && MB[s]), in_from_DAN: cut((s, t) => P1[t] && DAN[s]), in_from_KC: cut((s, t) => P1[t] && KCm[s]),
    in_from_other: cut((s, t) => P1[t] && !MB[s] && !DAN[s] && !KCm[s]), out_to_MBON: cut((s, t) => P1[s] && MB[t]), out_all: cut((s) => P1[s]) };
  const DM1 = ofT('ORN_DM1'), groups = [];
  for (const n of ['refitC_mu', 'refitM_mu']) { const c = cfgs[n], eg = candGains(CANDS[n.match(/^refit([A-Z])/)[1]]), mo = Object.fromEntries(KEYS.map((k) => [k, c[k]]));
    for (const [cid, e] of Object.entries(CUT)) {
      groups.push({ id: `${n}|${cid}|bg1`, meta: { model: n, cut: cid, n_cut: e.length, protocol: 'bg1_blank' }, edge_gain: [...eg, ...e], model: mo, background_drives: [{ cells: ORN, rate: 1 }], conditions: [{ id: 'blank', meta: {}, drives: [] }] });
      groups.push({ id: `${n}|${cid}|bg0`, meta: { model: n, cut: cid, n_cut: e.length, protocol: 'bg0_DM1_pulse' }, edge_gain: [...eg, ...e], model: mo, conditions: [{ id: 'dm1_pulse', meta: {}, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] }] }); } }
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), P1_T = [...new Set(ofRe(/^PPL1/).map((i) => T[i]))].sort();
  const readout = { types: [...P1_T, ...MBON_T, 'DPM', 'APL'], pools: { PN_all: PN, KC_all: ofRe(/^KC/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), PAM_all: ofRe(/^PAM\d/) }, bins_ms: [0, 100, 1000, 2000, 3000] };
  const sha = write('mc_D2.json', { name: 'MCD2', graph: 'native', seeds: [1371, 1372, 1373, 1374, 1375], background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 3700] }, readout, groups,
    cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), mbon_types: MBON_T, ppl1_types: P1_T });
  console.log(JSON.stringify({ stage: 'D2', groups: groups.length, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), sha }));
}

// ---------------------------------------------------------------- MD: which MDN inputs carry the leg-sugar -> MDN (backward walking) response? Reads every presynaptic type of MDN
// (minSyn 6) under leg sugar 150 Hz vs blank, intact (0 Hz, not ignited) and refitC_mu. 5 seeds.
function stageMD() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/refit_cfgs.json`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const MDNm = mask(ofT('MDN')), pre = new Map();
  for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && MDNm[ix[k]]) pre.set(T[s], (pre.get(T[s]) || 0) + W[k] * Math.sign(sign[s]));
  const types = [...pre.keys()];
  const LEG = ofT('LgLG3', 'LgLG4', 'LgAG2'), c = cfgs.refitC_mu;
  const conds = [{ id: 'blank', meta: {}, drives: [] }, { id: 'legsugar150', meta: {}, drives: [{ cells: LEG, rate: 150 }] }];
  const groups = [{ id: 'intact', meta: { model: 'intact' }, conditions: conds },
    { id: 'refitC_mu', meta: { model: 'refitC_mu' }, edge_gain: candGains(CANDS.C), model: Object.fromEntries(KEYS.map((k) => [k, c[k]])), conditions: conds }];
  const sha = write('mc_MD.json', { name: 'MCMD', graph: 'native', seeds: [1381, 1382, 1383, 1384, 1385], background: 'none', readout: { types: ['MDN', ...types] }, groups,
    mdn_pre: Object.fromEntries(pre) });
  console.log(JSON.stringify({ stage: 'MD', pre_types: types.length, sha }));
}

// ---------------------------------------------------------------- D3: (a) which cells form the persistent assembly in refitC_mu after a DM1 pulse (whole-brain sparse counts, 3 s,
// bins 0-1 / 1-2 / 2-3 s per pool not needed: per-cell counts over the window compared with blank); (b) leg sugar -> MDN with the main carriers cut
// (DNpe023 -> MDN; + GNG316, PVLP141, LAL144, CL319 -> MDN). 3 seeds for (a), 5 for (b) via separate groups.
function stageD3() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/refit_cfgs.json`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const c = cfgs.refitC_mu, eg = candGains(CANDS.C), mo = Object.fromEntries(KEYS.map((k) => [k, c[k]])), MDNm = mask(ofT('MDN'));
  const cutTo = (...ts) => { const S = new Set(ts); return gEdges2((s, t) => MDNm[t] && S.has(T[s])).map((e) => [e, 0]); };
  const DM1 = ofT('ORN_DM1'), LEG = ofT('LgLG3', 'LgLG4', 'LgAG2'), ALL = Array.from({ length: N }, (_, i) => i);
  const groups = [{ id: 'refitC_mu|assembly', meta: { part: 'a' }, edge_gain: eg, model: mo, conditions: [{ id: 'blank', meta: {}, drives: [] }, { id: 'dm1_pulse', meta: {}, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] }] }];
  for (const [id, e] of [['none', []], ['cut_DNpe023', cutTo('DNpe023')], ['cut_top5', cutTo('DNpe023', 'GNG316', 'PVLP141', 'LAL144', 'CL319')]])
    groups.push({ id: `refitC_mu|mdn|${id}`, meta: { part: 'b', cut: id, n_cut: e.length }, edge_gain: [...eg, ...e], model: mo, conditions: [{ id: 'blank', meta: {}, drives: [] }, { id: 'legsugar150', meta: {}, drives: [{ cells: LEG, rate: 150 }] }] });
  const readout = { types: ['MDN', 'MN9', 'DNpe023'], pools: { PPL1_all: ofRe(/^PPL1/), leg_T1: panel.pools.leg_T1, leg_T3: panel.pools.leg_T3 }, sparse_cells: { ALL }, bins_ms: [0, 1000, 2000, 3000] };
  const sha = write('mc_D3.json', { name: 'MCD3', graph: 'native', seeds: [1391, 1392, 1393], background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 3700] }, readout, groups });
  console.log(JSON.stringify({ stage: 'D3', groups: groups.length, sha }));
}

// ---------------------------------------------------------------- S1L: the excitatory-LN assembly stays persistent (~115 Hz) at gE <= 0.1 after any pulse or at ORN >= 1 Hz.
// Does scaling excitatory LN -> LN (gEL; positive-sign presynaptic LN onto LN) remove it? gE 0.1 x gO {1, 2} x gEL {1, 0.5, 0.25, 0.1, 0}; 2 s windows,
// late = last second; LN persistence = late excitatory-LN mean > 20 Hz. Challenges as S1 plus a food-like pulse. 10 seeds.
function stageS1L() {
  const E = { excLN_PN: gEdges2((s, t) => isLN[s] && exc(s) && isPN[t]), ORN_PN: gEdges2((s, t) => isORN[s] && isPN[t]), excLN_LN: gEdges2((s, t) => isLN[s] && exc(s) && isLN[t]) };
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), DM1 = ofT('ORN_DM1'), groups = [];
  for (const gO of [1, 2]) for (const gEL of [1, 0.5, 0.25, 0.1, 0]) {
    const id = `gE0.1_gO${gO}_gEL${gEL}`, eg = [...E.excLN_PN.map((k) => [k, 0.1]), ...(gO !== 1 ? E.ORN_PN.map((k) => [k, gO]) : []), ...(gEL !== 1 ? E.excLN_LN.map((k) => [k, gEL]) : [])];
    const base = { setting: id, gE: 0.1, gO, gEL };
    groups.push({ id: `${id}|bg0`, meta: { ...base, background_hz: 0 }, edge_gain: eg, conditions: [
      { id: 'blank', meta: { challenge: 'B0_blank' }, drives: [] }, { id: 'dm1_pulse', meta: { challenge: 'B0_DM1_pulse' }, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] },
      { id: 'food_pulse', meta: { challenge: 'B0_food_pulse' }, drives: [{ cells: food, rate: 25, off_ms: 100 }] }] });
    for (const bg of [1, 6]) groups.push({ id: `${id}|bg${bg}`, meta: { ...base, background_hz: bg }, edge_gain: eg, background_drives: [{ cells: ORN, rate: bg }], conditions: [
      { id: 'blank', meta: { challenge: `B${bg}_blank` }, drives: [] }, { id: 'bg_off', meta: { challenge: `B${bg}_off` }, drives: [{ cells: ORN, rate: 0 }] }] });
  }
  const readout = { types: ['DM1_lPN', 'lLN1_bc'], pools: { PN_all: PN, LN_exc: LN.filter(exc), LN_inh: LN.filter(inh), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), KC_all: ofRe(/^KC/) },
    bins_ms: [0, 100, 1000, 2000], global_exclude: ORN };
  const sha = write('mc_S1L.json', { name: 'MCS1L', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1401 + i), background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 2700] }, readout, groups,
    edges: Object.fromEntries(Object.entries(E).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'S1L', groups: groups.length, edges: Object.fromEntries(Object.entries(E).map(([k, v]) => [k, v.length])), sha }));
}

// N candidates: excitatory (positive graded sign) LN chemical outputs x0.1 onto the AL (PN + LN; N1) or onto everything (N2), optional gO.
function candGainsN(c) {
  const eg = [];
  for (let s = 0; s < N; s++) for (let k = ip[s]; k < ip[s + 1]; k++) { if (W[k] < minSyn) continue; const t = ix[k];
    if (isLN[s] && exc(s) && (c.gEall != null || isPN[t] || isLN[t])) eg.push([k, c.gEall ?? c.gEA]); else if (isORN[s] && isPN[t] && c.gO !== 1) eg.push([k, c.gO]); }
  return eg;
}
// ---------------------------------------------------------------- N0: N candidates, 2 s windows, whole-brain sparse counts (persistent assemblies), 5 seeds.
function stageN0() {
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), DM1 = ofT('ORN_DM1'), ALL = Array.from({ length: N }, (_, i) => i), groups = [];
  for (const [name, c] of Object.entries(CANDS_N)) { const eg = candGainsN(c);
    groups.push({ id: `${name}|bg0`, meta: { cand: name, ...c, background_hz: 0, n_gain: eg.length }, edge_gain: eg, conditions: [{ id: 'blank', meta: {}, drives: [] },
      { id: 'dm1_pulse', meta: {}, drives: [{ cells: DM1, rate: 25, off_ms: 100 }] }, { id: 'food_pulse', meta: {}, drives: [{ cells: food, rate: 25, off_ms: 100 }] }] });
    groups.push({ id: `${name}|bg6`, meta: { cand: name, ...c, background_hz: 6 }, edge_gain: eg, background_drives: [{ cells: ORN, rate: 6 }], conditions: [{ id: 'blank', meta: {}, drives: [] }, { id: 'bg_off', meta: {}, drives: [{ cells: ORN, rate: 0 }] }] }); }
  const readout = { pools: { PN_all: PN, LN_exc: LN.filter(exc), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), KC_all: ofRe(/^KC/) }, sparse_cells: { ALL }, bins_ms: [0, 100, 1000, 2000], global_exclude: ORN };
  const sha = write('mc_N0.json', { name: 'MCN0', graph: 'native', seeds: [1411, 1412, 1413, 1414, 1415], background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 2700] }, readout, groups, cands: CANDS_N });
  console.log(JSON.stringify({ stage: 'N0', groups: groups.length, sha }));
}

// ---------------------------------------------------------------- D4: what sustains the second (brain-VNC) persistent assembly on N1? Cuts: all outputs of ascending neurons
// (superclass ascending_neuron + efferent_ascending + sensory_ascending); all outputs of descending neurons; CX-class outputs to non-CX; CX->CX; outputs of
// /^LH|^SLP/ types; VNC-intrinsic -> VNC-intrinsic. Protocols: food-like pulse at 0 Hz; ORN 6 Hz switched off. 2 s windows, 5 seeds.
function stageD4() {
  const SC = D.meta.superclasses, sc = D.sc, sup = (i) => SC[sc[i]];
  const AN = (i) => /ascending/.test(sup(i)), DN = (i) => /descending/.test(sup(i)), CXc = (i) => C[D.cls[i]] === 'CX', LHs = (i) => /^(LH|SLP)/.test(T[i]), VI = (i) => sup(i) === 'vnc_intrinsic';
  const cut = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const CUT = { none: [], AN_out: cut((s) => AN(s)), DN_out: cut((s) => DN(s)), CX_to_nonCX: cut((s, t) => CXc(s) && !CXc(t)), CX_to_CX: cut((s, t) => CXc(s) && CXc(t)),
    LH_SLP_out: cut((s) => LHs(s)), VNCint_rec: cut((s, t) => VI(s) && VI(t)) };
  const eg = candGainsN(CANDS_N.N1), food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), groups = [];
  for (const [cid, e] of Object.entries(CUT)) {
    groups.push({ id: `N1|${cid}|bg0`, meta: { cut: cid, n_cut: e.length, protocol: 'food_pulse' }, edge_gain: [...eg, ...e], conditions: [{ id: 'blank', meta: {}, drives: [] }, { id: 'food_pulse', meta: {}, drives: [{ cells: food, rate: 25, off_ms: 100 }] }] });
    groups.push({ id: `N1|${cid}|bg6`, meta: { cut: cid, n_cut: e.length, protocol: 'bg6_off' }, edge_gain: [...eg, ...e], background_drives: [{ cells: ORN, rate: 6 }], conditions: [{ id: 'bg_off', meta: {}, drives: [{ cells: ORN, rate: 0 }] }] }); }
  const readout = { types: ['FR1', 'AN09A005', 'IN09A005', 'SLP314', 'PFNv', 'dMS2'], pools: { PN_all: PN, PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), DLMn: ofRe(/^DLMn/), DVMn: ofRe(/^DVMn/), CX: ofClass('CX') },
    bins_ms: [0, 100, 1000, 2000], global_exclude: ORN };
  const sha = write('mc_D4.json', { name: 'MCD4', graph: 'native', seeds: [1421, 1422, 1423, 1424, 1425], background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 2700] }, readout, groups,
    cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'D4', groups: groups.length, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), sha }));
}

// ---------------------------------------------------------------- F: headline experiments under a final candidate (--models NAME from --cfgfile) vs intact.
// One manifest, three blocks: X1 lesions L0-L5 at ORN 6 Hz (loom stimuli), reward/threat recruitment at matched intensity (+15 Hz odours; sugar, bitter,
// loom), hunger (fed vs AKHR 12 Hz) with sugar doses. 10 seeds.
function stageF() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/${A.cfgfile}`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const gainsOf = (n) => { const m = n.match(/^refit(?:v2_)?(N\w*?)(?:_r\d+)?_(mu|best)$/); if (m) return candGainsN(CANDS_N[m[1]]); const c = n.match(/^refit(?:v2_)?([A-Z])/); return c && CANDS[c[1]] ? candGains(CANDS[c[1]]) : []; };
  const models = [['intact', [], undefined], ...A.models.split(',').map((n) => [n, gainsOf(n), Object.fromEntries(KEYS.map((k) => [k, cfgs[n][k]]))])];
  const LPLC2 = mask(ofT('LPLC2')), LC4 = mask(ofT('LC4')), GF = mask(ofT('DNp01')), DNX = mask(ofT('DNp02', 'DNp04', 'DNp11')), loom = (s) => LPLC2[s] || LC4[s];
  const cut = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const LES = { L0: [], L1: cut((s, t) => LPLC2[s] && GF[t]), L2: cut((s, t) => LC4[s] && GF[t]), L3: cut((s, t) => loom(s) && GF[t]), L4: cut((s, t) => loom(s) && DNX[t]), L5: cut((s) => GF[s]) };
  const loomC = [['blank', []], ['loom_lplc2', ofT('LPLC2')], ['loom_lc4', ofT('LC4')], ['loom_both', [...ofT('LPLC2'), ...ofT('LC4')]]].map(([id, c]) => ({ id, meta: { block: 'lesion' }, drives: c.length ? [{ cells: c, rate: 100 }] : [] }));
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), SUG = ofT('LB3b', 'LB3c'), LEG = ofT('LgLG3', 'LgLG4', 'LgAG2');
  const valC = [['blank', [], 0], ['DM1+15', ofT('ORN_DM1'), 15], ['VA2+15', ofT('ORN_VA2'), 15], ['food+15', food, 15], ['CO2+15', ofT('ORN_V'), 15], ['GEOSMIN+15', ofT('ORN_DA2'), 15],
    ['sugar25', SUG, 25], ['sugar100', SUG, 100], ['legsugar150', LEG, 150], ['bitter100', ofT('LB1a', 'LB1b', 'LB1c', 'LB1d'), 100], ['loom100', [...ofT('LPLC2'), ...ofT('LC4')], 100]]
    .map(([id, c, r]) => ({ id, meta: { block: 'valence' }, drives: c.length ? [{ cells: c, rate: r }] : [] }));
  const groups = [];
  for (const [mid, eg, mo] of models) {
    for (const [L, e] of Object.entries(LES)) groups.push({ id: `${mid}|lesion|${L}`, meta: { model: mid, block: 'lesion', lesion: L }, edge_gain: [...eg, ...e], model: mo, background_drives: [{ cells: ORN, rate: 6 }], conditions: loomC });
    for (const [st, oa] of [['fed', null], ['akhr12', { akhr_hz: 12 }]]) groups.push({ id: `${mid}|valence|${st}`, meta: { model: mid, block: 'valence', state: st }, edge_gain: eg, model: mo, ...(oa ? { oa_release: oa } : {}), conditions: valC });
  }
  const MBON_T = [...new Set(ofRe(/^MBON/).map((i) => T[i]))].sort(), DAN_T = [...new Set(ofRe(/^(PAM\d|PPL1)/).map((i) => T[i]))].sort();
  const readout = { types: ['DNp01', 'DNp02', 'DNp04', 'DNp11', 'DNp70', 'PVLP122', 'MN9', 'MDN', ...DAN_T, ...MBON_T], pools: { PN_all: PN, LN_exc: LN.filter(exc), KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/),
    PPL1_all: ofRe(/^PPL1/), PAM_all: ofRe(/^PAM\d/), leg: panel.pools.leg, LH_all: ofRe(/^LH/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write(`mc_${A.tag || 'F'}.json`, { name: 'MCF', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1101 + i), background: 'none', readout, groups, models: models.map((m) => m[0]), mbon_types: MBON_T, dan_types: DAN_T });
  console.log(JSON.stringify({ stage: 'F', groups: groups.length, items: groups.reduce((a, g) => a + g.conditions.length, 0), sha }));
}

// ---------------------------------------------------------------- X2F: matched random lesions (R3: non-LPLC2/LC4 inputs to the GF, synapse count matched to L3; drawn as
// fb_lesion randomLesion with base seed 7, family R3, index r) under intact and the final candidate, ORN 6 Hz, loom_both + blank, seed 1101 + (r mod 10).
// 200 random lesions per model + L0 and L3 per seed for reference.
function stageX2F() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/${A.cfgfile}`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const name = A.models, m = name.match(/^refit(?:v2_)?(N\w*?)_(mu|best)$/), eg = candGainsN(CANDS_N[m[1]]), mo = Object.fromEntries(KEYS.map((k) => [k, cfgs[name][k]]));
  const LPLC2 = mask(ofT('LPLC2')), LC4 = mask(ofT('LC4')), GF = mask(ofT('DNp01')), loom = (s) => LPLC2[s] || LC4[s];
  const L3 = gEdges2((s, t) => loom(s) && GF[t]), pool = gEdges2((s, t) => GF[t] && !loom(s)), target = L3.reduce((a, k) => a + W[k], 0);
  const rngFor = (base, fam, r) => { let h = 2166136261 >>> 0; for (const c of `${base}|${fam}|${r}`) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; } let s = h;
    return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  const draw = (r) => { const rand = rngFor(7, 'R3', r), p = pool.slice(); for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
    const e = []; let sy = 0; for (const k of p) { if (sy >= target) break; e.push(k); sy += W[k]; } return e; };
  const conds = [{ id: 'blank', meta: {}, drives: [] }, { id: 'loom_both', meta: {}, drives: [{ cells: [...ofT('LPLC2'), ...ofT('LC4')], rate: 100 }] }];
  const groups = [];
  for (const [mid, g0, m0] of [['intact', [], undefined], [name, eg, mo]]) {
    groups.push({ id: `${mid}|L0`, meta: { model: mid, lesion: 'L0' }, edge_gain: g0, model: m0, background_drives: [{ cells: ORN, rate: 6 }], conditions: conds });
    groups.push({ id: `${mid}|L3`, meta: { model: mid, lesion: 'L3' }, edge_gain: [...g0, ...L3.map((k) => [k, 0])], model: m0, background_drives: [{ cells: ORN, rate: 6 }], conditions: conds });
    for (let r = 0; r < 200; r++) groups.push({ id: `${mid}|R3.${r}`, meta: { model: mid, lesion: 'R3', r, seed: 1101 + (r % 10) }, edge_gain: [...g0, ...draw(r).map((k) => [k, 0])], model: m0,
      background_drives: [{ cells: ORN, rate: 6 }], conditions: conds, seeds: [1101 + (r % 10)] });
  }
  const readout = { types: ['DNp01'], pools: { PN_all: PN } };
  const sha = write('mc_X2F.json', { name: 'MCX2F', graph: 'native', seeds: Array.from({ length: 10 }, (_, i) => 1101 + i), background: 'none', readout, groups, l3_syn: target, pool_edges: pool.length });
  console.log(JSON.stringify({ stage: 'X2F', groups: groups.length, l3_syn: target, pool: pool.length, sha }));
}

// ---------------------------------------------------------------- MT: maintenance tests (after conn-codex-final5h #4). Establish the persistent state first, cut a path at 1000 ms
// (fb_screen late_gain), read 2000-3000 ms. A path that only initiates the state leaves late activity intact; a maintaining path removes it.
// (a) final candidate (--models), food-like pulse: DN out, AN out, DN+AN out, CX->CX, LH/SLP out, VNC-intrinsic recurrence. (b) M (gE 0.1), DM1 pulse:
// exc LN -> LN, all exc-LN outputs, PN -> LN, LN -> LN. (c) intact, DM1 pulse: exc LN -> PN, PN -> LN, exc LN -> LN. 3 s windows, 5 seeds.
function stageMT() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/${A.cfgfile}`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const name = A.models, mm = name.match(/^refit(?:v2_)?(N\w*?)_(mu|best)$/), egF = candGainsN(CANDS_N[mm[1]]), moF = Object.fromEntries(KEYS.map((k) => [k, cfgs[name][k]]));
  const SC = D.meta.superclasses, sc = D.sc, sup = (i) => SC[sc[i]];
  const AN = (i) => /ascending/.test(sup(i)), DN = (i) => /descending/.test(sup(i)), CXc = (i) => C[D.cls[i]] === 'CX', LHs = (i) => /^(LH|SLP)/.test(T[i]), VI = (i) => sup(i) === 'vnc_intrinsic';
  const E0 = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'), DM1 = ofT('ORN_DM1');
  const mk = (stim, cuts) => [{ id: 'blank', meta: { cut: 'blank' }, drives: [] }, ...Object.entries(cuts).map(([id, e]) => ({ id, meta: { cut: id, n_cut: e.length }, drives: [{ cells: stim, rate: 25, off_ms: 100 }], ...(e.length ? { late_gain: { at_ms: 1000, edges: e } } : {}) }))];
  const dnE = E0((s) => DN(s)), anE = E0((s) => AN(s));
  const cutsF = { pulse_nocut: [], DN_out: dnE, AN_out: anE, DN_AN_out: [...dnE, ...anE], CX_to_CX: E0((s, t) => CXc(s) && CXc(t)), LH_SLP_out: E0((s) => LHs(s)), VNCint_rec: E0((s, t) => VI(s) && VI(t)) };
  const cutsAL = { pulse_nocut: [], excLN_to_LN: E0((s, t) => isLN[s] && exc(s) && isLN[t]), excLN_out_all: E0((s) => isLN[s] && exc(s)), PN_to_LN: E0((s, t) => isPN[s] && isLN[t]), LN_to_LN: E0((s, t) => isLN[s] && isLN[t]),
    excLN_to_PN: E0((s, t) => isLN[s] && exc(s) && isPN[t]) };
  const groups = [{ id: `${name}|food`, meta: { model: name, part: 'a' }, edge_gain: egF, model: moF, conditions: mk(food, cutsF) },
    { id: 'candM|dm1', meta: { model: 'M', part: 'b' }, edge_gain: candGains(CANDS.M), model: { kcThreshold: CANDS.M.kc }, conditions: mk(DM1, cutsAL) },
    { id: 'intact|dm1', meta: { model: 'intact', part: 'c' }, conditions: mk(DM1, cutsAL) }];
  const readout = { types: ['FR1', 'AN09A005', 'SLP314', 'lLN1_bc'], pools: { PN_all: PN, LN_exc: LN.filter(exc), LN_all: LN, PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/), DLMn: ofRe(/^DLMn/), DVMn: ofRe(/^DVMn/), CX: ofClass('CX'), KC_all: ofRe(/^KC/) },
    bins_ms: [0, 100, 1000, 2000, 3000], global_exclude: ORN };
  const sha = write('mc_MT.json', { name: 'MCMT', graph: 'native', seeds: [1431, 1432, 1433, 1434, 1435], background: 'none', windows_ms: { settle: [0, 200], rest: [200, 700], drive: [700, 3700] }, readout, groups });
  console.log(JSON.stringify({ stage: 'MT', groups: groups.length, conds: groups.map((g) => g.conditions.length), sha }));
}

// ---------------------------------------------------------------- AP: APL feedback inhibition and KC sparseness (paper-based: Lin et al. 2014 Nat Neurosci, APL blockade broadens KC
// odour responses and reduces their decorrelation; Honegger et al. 2011 / Papadopoulou et al. 2011: KC sparseness held across concentration by APL).
// Final candidate (--models) and intact; cuts: none, APL -> KC, KC -> APL. Cues: food-like at 5/10/15/25/40 Hz per ORN; 6 random 4-glomerulus odours (K2/O draws)
// at 15 Hz. B = 0 Hz, 1 s, 5 seeds; sparse KC counts.
function stageAP() {
  const cfgs = JSON.parse(fs.readFileSync(`${outdir}/${A.cfgfile}`)), KEYS = ['wSyn', 'sizeAlpha', 'kcThreshold', 'inhGain', 'eInh', 'adaptInc', 'tRef', 'laminaBias'];
  const name = A.models, mm = name.match(/^refit(?:v2_)?(N\w*?)_(mu|best)$/), egF = candGainsN(CANDS_N[mm[1]]), moF = Object.fromEntries(KEYS.map((k) => [k, cfgs[name][k]]));
  const APLm = mask(ofT('APL')), KCm = mask(ofRe(/^KC/)), E0 = (pred) => gEdges2(pred).map((e) => [e, 0]);
  const CUT = { none: [], APL_to_KC: E0((s, t) => APLm[s] && KCm[t]), KC_to_APL: E0((s, t) => KCm[s] && APLm[t]) };
  const food = ofT('ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2');
  const odO = JSON.parse(fs.readFileSync(`${outdir}/mc_O.json`)).odours.slice(0, 6);
  const conds = [{ id: 'blank', meta: { kind: 'blank' }, drives: [] }, ...[5, 10, 15, 25, 40].map((r) => ({ id: `food+${r}`, meta: { kind: 'conc', rate: r }, drives: [{ cells: food, rate: r }] })),
    ...odO.map((ts, k) => ({ id: `od${k}`, meta: { kind: 'odour', types: ts }, drives: [{ cells: ofT(...ts), rate: 15 }] }))];
  const groups = [];
  for (const [mid, eg, mo] of [['intact', [], undefined], [name, egF, moF]]) for (const [c, e] of Object.entries(CUT))
    groups.push({ id: `${mid}|${c}`, meta: { model: mid, cut: c, n_cut: e.length }, edge_gain: [...eg, ...e], model: mo, conditions: conds });
  const readout = { types: ['APL'], pools: { PN_all: PN, KC_all: ofRe(/^KC/), MBON_all: ofRe(/^MBON/) }, sparse_cells: { KC: ofRe(/^KC/) }, bins_ms: [0, 100, 500, 1000] };
  const sha = write('mc_AP.json', { name: 'MCAP', graph: 'native', seeds: [1441, 1442, 1443, 1444, 1445], background: 'none', readout, groups, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])) });
  console.log(JSON.stringify({ stage: 'AP', groups: groups.length, conds: conds.length, cuts: Object.fromEntries(Object.entries(CUT).map(([k, v]) => [k, v.length])), sha }));
}
