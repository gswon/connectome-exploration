// A2b diagnostic manifests (.conn-agents/tasks/phaseA2b-plan.md v2) for fb_screen.mjs. Explicit, frozen selectors.
//   --stage 0a              baseline audit: blank under ORN backgrounds 0, 1, 2, 3, 6 Hz; seeds 1101-1105
//   --stage 0bc --bg R      spread diagnostics (0b) and selectivity map (0c) at the chosen background R Hz; fresh seeds 1121-1125
//   node scripts/lesion/build_a2b.mjs --stage 0a --outdir DIR
import fs from 'node:fs';
import crypto from 'node:crypto';
import { parseArgs, nativeData, argPath, loadPanel } from '../fullbrain/fb_lib.mjs';

const A = parseArgs({ stage: '', bg: '', outdir: '', seed: '31' }, 'see header');
const D = nativeData(), N = D.N, T = D.meta.types, C = D.meta.classes, ip = D.indptr, ix = D.indices, W = D.weights, minSyn = 6;
const { panel } = loadPanel('config/fullbrain_panel.json');
const outdir = argPath(A.outdir); fs.mkdirSync(outdir, { recursive: true });
const ofT = (...t) => { const s = new Set(t), r = []; for (let i = 0; i < N; i++) if (s.has(T[i])) r.push(i); return r; };
const ofRe = (re) => { const r = []; for (let i = 0; i < N; i++) if (re.test(T[i])) r.push(i); return r; };
const ofClass = (...c) => { const s = new Set(c), r = []; for (let i = 0; i < N; i++) if (s.has(C[D.cls[i]])) r.push(i); return r; };
const typesOf = (cells) => [...new Set(cells.map((i) => T[i]))].sort();
function rng(str) { let h = 2166136261 >>> 0; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
  let s = h; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const write = (name, obj) => { const txt = JSON.stringify(obj); fs.writeFileSync(`${outdir}/${name}`, txt); return crypto.createHash('sha256').update(txt).digest('hex').slice(0, 16); };

// ---------------------------------------------------------------- frozen selectors
const PN_TYPES = typesOf(ofRe(/^[A-Z0-9]+_[a-z0-9]*PN$/));                 // uniglomerular-style PN labels (47)
const TARGETS = { DM1: ['DM1_lPN'], VA2: ['VA2_adPN'], DM1VA2: ['DM1_lPN', 'VA2_adPN'], CO2: ['V_ilPN', 'V_l2PN'], GEOSMIN: ['DA2_lPN'] };
const ORN = { DM1: ofT('ORN_DM1'), VA2: ofT('ORN_VA2'), CO2: ofT('ORN_V'), GEOSMIN: ofT('ORN_DA2') };
ORN.DM1VA2 = [...ORN.DM1, ...ORN.VA2];
const ALL_ORN = panel.pools.orn_background, ALLN = ofClass('ALLN'), ALLN_TYPES = typesOf(ALLN);
const LLN = ofT('lLN1_bc'), MBDL = ofT('AL-MBDL1');
const SUGAR = panel.stimuli.find((s) => s.id === 's9').driven, LOOM = [...ofT('LPLC2'), ...ofT('LC4')];
const DAN_TYPES = typesOf([...ofRe(/^PAM\d/), ...ofRe(/^PPL1/)]), MBON_TYPES = typesOf(ofRe(/^MBON/)), KC = ofRe(/^KC/);
const readout = (bins) => ({ types: [...PN_TYPES, ...ALLN_TYPES, ...DAN_TYPES, ...MBON_TYPES, 'MN9', 'DNp01'],
  pools: { ALLN_all: ALLN, KC_all: KC, PAM_all: ofRe(/^PAM\d/), PPL1_all: ofRe(/^PPL1/), MBON_all: ofRe(/^MBON/) },
  bins_ms: bins, global_exclude: [...new Set([...ALL_ORN, ...SUGAR, ...LOOM])] });
const bgDrives = (r) => (r > 0 ? [{ cells: ALL_ORN, rate: r }] : []);
const selectors = { PN_TYPES, TARGETS, ALLN_TYPES, DAN_TYPES, MBON_TYPES, orn_cells: Object.fromEntries(Object.entries(ORN).map(([k, v]) => [k, v.length])) };

if (A.stage === '0a') {
  const groups = [0, 1, 2, 3, 6].map((r) => ({ id: `bg${r}`, meta: { background_hz: r }, background_drives: bgDrives(r), conditions: [{ id: 'blank', meta: { cue: 'blank' }, drives: [] }] }));
  console.log(JSON.stringify({ stage: '0a', pn_types: PN_TYPES.length, alln_types: ALLN_TYPES.length,
    sha: write('a2b_0a.json', { name: 'A2b0a', graph: 'native', seeds: [1101, 1102, 1103, 1104, 1105], background: 'none', readout: readout([0, 100, 1000]), groups, selectors }) }));
} else if (A.stage === '0bc') {
  const R = Number(A.bg); if (!(R >= 0)) throw new Error('--bg R is required');
  // ---- 0b: cut diagnostics
  const out = (cells) => cells.flatMap((s) => { const e = []; for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn) e.push([k, 0]); return e; });
  const isALLN = new Uint8Array(N); for (const i of ALLN) isALLN[i] = 1;
  const inside = new Uint8Array(N); for (const i of [...ALLN, ...ofClass('ALPN'), ...ofClass('olfactory'), ...ALL_ORN]) inside[i] = 1;
  const lnRecurrent = LLN.flatMap((s) => { const e = []; for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && isALLN[ix[k]]) e.push([k, 0]); return e; });
  const extToLN = []; for (let s = 0; s < N; s++) if (!inside[s]) for (let k = ip[s]; k < ip[s + 1]; k++) if (W[k] >= minSyn && isALLN[ix[k]]) extToLN.push([k, 0]);
  const otherLN = ALLN.filter((i) => T[i] !== 'lLN1_bc');
  const randLN = [0, 1].map((j) => { const r = rng(`${A.seed}|randLN|${j}`), p = otherLN.slice(); for (let i = p.length - 1; i > 0; i--) { const q = Math.floor(r() * (i + 1)); [p[i], p[q]] = [p[q], p[i]]; } return p.slice(0, LLN.length); });
  const cuts = { none: [], lLN1_bc_out: out(LLN), lLN1_bc_to_LN: lnRecurrent, ext_to_ALLN: extToLN, ALMBDL1_out: out(MBDL), randLN0_out: out(randLN[0]), randLN1_out: out(randLN[1]) };
  const cues = (r) => [{ id: 'blank', meta: { cue: 'blank' }, drives: [] },
    { id: 'dm1_weak', meta: { cue: 'dm1', inc: 4 }, drives: [{ cells: ORN.DM1, rate: r + 4 }] },
    { id: 'dm1_strong', meta: { cue: 'dm1', inc: 25 }, drives: [{ cells: ORN.DM1, rate: r + 25 }] },
    { id: 'loom25', meta: { cue: 'loom', rate: 25 }, drives: [{ cells: LOOM, rate: 25 }] },
    { id: 'sugar100', meta: { cue: 'sugar', rate: 100 }, drives: [{ cells: SUGAR, rate: 100 }] }];
  const g0b = [];
  for (const r of [...new Set([R, 0, 1, 6])]) for (const [cid, eg] of Object.entries(cuts))   // 1 and 6 Hz added after 0a found ignition at any background (plan deviation, recorded)
    g0b.push({ id: `bg${r}|${cid}`, meta: { background_hz: r, cut: cid, cut_edges: eg.length }, background_drives: bgDrives(r), edge_gain: eg, conditions: cues(r) });
  const bins50 = Array.from({ length: 21 }, (_, i) => i * 50);
  const sha0b = write('a2b_0b.json', { name: 'A2b0b', graph: 'native', seeds: [1121, 1122, 1123, 1124, 1125], background: 'none', readout: readout(bins50), groups: g0b, selectors,
    cut_info: Object.fromEntries(Object.entries(cuts).map(([k, v]) => [k, v.length])), rand_ln_cells: randLN });
  // ---- 0c: selectivity map
  const conds = [{ id: 'blank', meta: { cue: 'blank', inc: 0 }, drives: [] }];
  for (const [cue, cells] of Object.entries(ORN)) for (const inc of [2, 4, 8, 15, 25]) conds.push({ id: `${cue}+${inc}`, meta: { cue, inc, targets: TARGETS[cue] }, drives: [{ cells, rate: R + inc }] });
  const sha0c = write('a2b_0c.json', { name: 'A2b0c', graph: 'native', seeds: [1121, 1122, 1123, 1124, 1125], background: 'none', readout: readout([0, 100, 1000]),
    groups: [{ id: `bg${R}`, meta: { background_hz: R }, background_drives: bgDrives(R), conditions: conds }], selectors });
  console.log(JSON.stringify({ stage: '0bc', bg: R, cut_edges: Object.fromEntries(Object.entries(cuts).map(([k, v]) => [k, v.length])), groups_0b: g0b.length, items_0b: g0b.length * 5, items_0c: conds.length, sha0b, sha0c }));
} else throw new Error('--stage 0a|0bc');
