// Panel builder (plan v2 §3 E1 and §7.1): resolves the hand-written selectors of
// config/fullbrain_panel.json (`spec.pools` and each stimulus's `drive`) into explicit neuron index
// sets, checks the panel's assertions, and with --write regenerates the generated fields in place:
// `pools`, `stimuli[].driven`, `e3.E_excluded`, `areas` and `sha256_inputs`. The runners read only the
// generated index sets (never the selectors), after checking sha256_inputs against the data files.
//
// Assertions (any failure exits 1 and writes nothing):
//   every E1 stimulus: P and Q name pools; both non-empty; P ∩ Q = ∅; its own driven set and its own
//   background set do not touch P ∪ Q (the background clause is an addition to v2, which has no
//   per-row background); every stimulus drives a non-empty set; e3.U is non-empty and disjoint from
//   E_excluded; every spec.expect_sizes entry holds.
// Usage: node scripts/fullbrain/fb_panel_build.mjs [--panel F] [--write] [--check]
//   --check  verify that the stored generated fields equal a fresh resolution (no write)
import fs from 'node:fs';
import { parseArgs, nativeData, makeSelectors, resolvePanelPath, sha256, panelPoolsSha, dataShas, formatPanel, AREAS } from './fb_lib.mjs';

const USAGE = 'node scripts/fullbrain/fb_panel_build.mjs [--panel config/fullbrain_panel.json] [--write | --check]';
const A = parseArgs({ panel: 'config/fullbrain_panel.json', write: false, check: false }, USAGE);
const file = resolvePanelPath(A.panel);
const panel = JSON.parse(fs.readFileSync(file));
const D = nativeData();
const sel = makeSelectors(D, panel);
const errors = [];
const fail = (m) => errors.push(m);

const pools = {};
for (const name of Object.keys(panel.spec?.pools || {})) pools[name] = Array.from(sel.resolve(name));
const stimuli = panel.stimuli.map((s) => ({ ...s, driven: Array.from(sel.stimDrive(s.id)) }));
const bgOf = (s) => (panel.backgrounds?.[s.background || 'none'] || []).flatMap((b) => pools[b.pool] || (fail(`stimulus ${s.id}: background pool ${b.pool} is not in spec.pools`), []));
const inter = (a, b) => { const B = new Set(b); return a.filter((x) => B.has(x)); };

for (const s of stimuli) {
  if (!s.driven.length) fail(`stimulus ${s.id}: empty driven set`);
  if (!(panel.backgrounds || {})[s.background || 'none'] && (s.background || 'none') !== 'none') fail(`stimulus ${s.id}: unknown background ${s.background}`);
  if (s.exp !== 'E1') continue;
  for (const k of ['P', 'Q']) if (!pools[s[k]]) fail(`stimulus ${s.id}: ${k} pool '${s[k]}' is not in spec.pools`);
  const P = pools[s.P] || [], Q = pools[s.Q] || [];
  if (!P.length) fail(`stimulus ${s.id}: P (${s.P}) is empty`);
  if (!Q.length) fail(`stimulus ${s.id}: Q (${s.Q}) is empty`);
  const pq = inter(P, Q); if (pq.length) fail(`stimulus ${s.id}: P ∩ Q has ${pq.length} neurons`);
  const dr = inter(s.driven, [...P, ...Q]); if (dr.length) fail(`stimulus ${s.id}: its driven set touches P ∪ Q (${dr.length} neurons)`);
  const bg = inter(bgOf(s), [...P, ...Q]); if (bg.length) fail(`stimulus ${s.id}: its background touches P ∪ Q (${bg.length} neurons)`);
}
const e3 = { ...panel.e3 };
const shareStims = e3.excluded_from || [];
e3.E_excluded = [...new Set(shareStims.flatMap((id) => stimuli.find((s) => s.id === id)?.driven || (fail(`e3.excluded_from: unknown stimulus ${id}`), [])))].sort((a, b) => a - b);
if (!pools[e3.U]?.length) fail(`e3.U pool '${e3.U}' missing or empty`);
else if (inter(pools[e3.U], e3.E_excluded).length) fail('e3.U touches E_excluded');
for (const [k, n] of Object.entries(panel.spec?.expect_sizes || {})) if ((pools[k] || []).length !== n) fail(`expect_sizes: ${k} has ${(pools[k] || []).length}, expected ${n}`);

const sizes = Object.fromEntries(Object.entries(pools).map(([k, v]) => [k, v.length]));
console.log(JSON.stringify({ pools: sizes, driven: Object.fromEntries(stimuli.map((s) => [s.id, s.driven.length])), E_excluded: e3.E_excluded.length }));
if (errors.length) { console.error(`FAIL\n  ${errors.join('\n  ')}`); process.exit(1); }
console.log('assertions: all passed');

const gen = { pools, driven: Object.fromEntries(stimuli.map((s) => [s.id, s.driven])), E_excluded: e3.E_excluded };
const shas = { ...dataShas(), pools: panelPoolsSha(gen) };
if (A.check) {
  const stored = panel.sha256_inputs || {};
  const bad = Object.keys(shas).filter((k) => stored[k] !== shas[k]);
  if (bad.length) { console.error(`CHECK FAIL: ${bad.join(', ')} differ from the stored panel`); process.exit(1); }
  console.log('check: stored index sets equal a fresh resolution');
}
if (A.write) {
  const { pools: _p, sha256_inputs: _s, areas: _a, ...rest } = panel;
  const outObj = {};
  for (const [k, v] of Object.entries(rest)) {
    outObj[k] = k === 'stimuli' ? stimuli : k === 'e3' ? e3 : v;
    if (k === 'frozen') outObj.sha256_inputs = shas;
  }
  outObj.sha256_inputs ||= shas;
  outObj.areas = AREAS.map(([k]) => k);
  outObj.pools = pools;
  const text = formatPanel(outObj);
  JSON.parse(text);
  fs.writeFileSync(file, text);
  console.log(`wrote ${file} (sha256 ${sha256(Buffer.from(text)).slice(0, 16)})`);
}
