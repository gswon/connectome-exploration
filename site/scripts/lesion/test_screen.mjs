// Contract tests for fb_screen.mjs (.conn-agents/tasks/phaseA-plan.md v2, "Runner contract"). Runs the runner as a
// child process on tiny manifests and compares records. Usage: node scripts/lesion/test_screen.mjs TMPDIR L3_GF_SPIKES_SEED1101
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { nativeData } from '../fullbrain/fb_lib.mjs';

const [tmp, l3Expected] = [process.argv[2], Number(process.argv[3])];
fs.mkdirSync(tmp, { recursive: true });
const D = nativeData(), N = D.N, T = D.meta.types, ip = D.indptr, ix = D.indices, W = D.weights;
const of = (t) => { const r = []; for (let i = 0; i < N; i++) if (T[i] === t) r.push(i); return r; };
const GF = of('DNp01'), LPLC2 = of('LPLC2'), LC4 = of('LC4'), loom = new Set([...LPLC2, ...LC4]), isGF = new Set(GF);
const L3 = []; for (const s of loom) for (let k = ip[s]; k < ip[s + 1]; k++) if (isGF.has(ix[k]) && W[k] >= 6) L3.push([k, 0]);
const readout = { types: ['DNp01', 'DNp04'], cells: { gf: GF }, bins_ms: [0, 100, 1000], input_targets: { gf: GF } };
const C = { lplc2: { id: 'lplc2', drives: [{ cells: LPLC2, rate: 100 }] }, both: { id: 'both', drives: [{ cells: [...LPLC2, ...LC4], rate: 100 }] },
  split: { id: 'both', drives: [{ cells: LPLC2, rate: 100 }, { cells: LC4, rate: 100 }] } };
const man = (name, groups) => { const p = path.join(tmp, `${name}.json`); fs.writeFileSync(p, JSON.stringify({ name, graph: 'native', seeds: [1101], background: 'orn6', readout, groups })); return p; };
const runM = (name, groups, range = '') => { const m = man(name, groups), o = path.join(tmp, `${name}.ndjson`); fs.rmSync(o, { force: true });
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', m, '--out', o, '--quiet', ...(range ? ['--range', range] : [])], { stdio: ['ignore', 'ignore', 'inherit'] });
  return fs.readFileSync(o, 'utf8').trim().split('\n').map((l) => JSON.parse(l)); };
const key = (r) => JSON.stringify([r.pools, r.cells, r.input, r.sources, r.global_nondriven_drive_spikes]);
const results = [];
const check = (name, ok, detail = '') => { results.push([name, ok]); console.log(`${ok ? 'PASS' : 'FAIL'} ${name} ${detail}`); };

const branched = runM('t_branch', [{ id: 'g', conditions: [C.lplc2, C.both] }]);
const alone = runM('t_alone', [{ id: 'g', conditions: [C.lplc2, C.both] }], '1:2');
check('1 branch == independent run', key(branched[1]) === key(alone[0]));
const reversed = runM('t_rev', [{ id: 'g', conditions: [C.both, C.lplc2] }]);
check('2 reversed order', key(reversed[0]) === key(branched[1]) && key(reversed[1]) === key(branched[0]));
const par = runM('t_par', [{ id: 'L0', conditions: [C.both] }, { id: 'L3', edge_gain: L3, conditions: [C.both] }]);
check('3 L0 parity with fb_lesion (GF 419 spikes)', par[0].pools.DNp01.drive_spikes === 419, `got ${par[0].pools.DNp01.drive_spikes}`);
check('3 L3 parity with fb_lesion', par[1].pools.DNp01.drive_spikes === l3Expected, `got ${par[1].pools.DNp01.drive_spikes}, expected ${l3Expected}`);
const split = runM('t_split', [{ id: 'g', conditions: [C.split] }]);
check('4 two drives == one union drive', key(split[0]) === key(branched[1]));
const r = branched[1];
check('5 pool bins sum to drive spikes', r.pools.DNp01.bins.reduce((a, b) => a + b, 0) === r.pools.DNp01.drive_spikes);
check('6 per-cell counts sum to pool', r.cells.gf.reduce((a, c) => a + c.drive, 0) === r.pools.DNp01.drive_spikes && r.cells.gf.every((c) => c.bins.reduce((a, b) => a + b, 0) === c.drive));
check('7 driven sources counted, not hidden', r.sources.n === LPLC2.length + LC4.length && r.input.gf.exc.every((v) => v > 0));
// model overrides: A -> B -> A gives back A exactly, and B really changes the dynamics
const aba = runM('t_aba', [{ id: 'a1', conditions: [C.both] }, { id: 'b', model: { inhGain: 1.0 }, conditions: [C.both] }, { id: 'a2', conditions: [C.both] },
  { id: 'p', model: { preInh: 0.5 }, conditions: [C.both] }]);
check('8 A->B->A reproducible (override does not leak)', key(aba[0]) === key(aba[2]) && key(aba[0]) === key(branched[1]));
check('9 overrides reach the model (inhGain, preInh change the result)', key(aba[1]) !== key(aba[0]) && key(aba[3]) !== key(aba[0]),
  `GF ${aba[0].pools.DNp01.drive_spikes} / inhGain1 ${aba[1].pools.DNp01.drive_spikes} / preInh ${aba[3].pools.DNp01.drive_spikes}`);
// drive switch-off: DM1 ORNs at 100 Hz with off_ms 100 fire only in the first bin
const DM1 = of('ORN_DM1');
const pOff = path.join(tmp, 't_off.json'), oOff = path.join(tmp, 't_off.ndjson'); fs.rmSync(oOff, { force: true });
fs.writeFileSync(pOff, JSON.stringify({ name: 't_off', graph: 'native', seeds: [1101], background: 'none', readout: { types: ['ORN_DM1'], bins_ms: [0, 100, 1000] },
  groups: [{ id: 'g', conditions: [{ id: 'pulse', drives: [{ cells: DM1, rate: 100, off_ms: 100 }] }] }] }));
execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pOff, '--out', oOff, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
const off = JSON.parse(fs.readFileSync(oOff, 'utf8').trim());
check('10 drive off_ms stops the source', off.pools.ORN_DM1.bins[0] > 0 && off.pools.ORN_DM1.bins[1] === 0, `bins ${off.pools.ORN_DM1.bins}`);
// kcThreshold override: A -> B -> A, B changes Kenyon-cell output, sparse per-cell counts sum to the pool
{ const KC = []; for (let i = 0; i < N; i++) if (/^KC/.test(T[i])) KC.push(i);
  const pk = path.join(tmp, 't_kc.json'), ok_ = path.join(tmp, 't_kc.ndjson'); fs.rmSync(ok_, { force: true });
  const cond = { id: 'dm1', drives: [{ cells: DM1, rate: 100 }] };
  fs.writeFileSync(pk, JSON.stringify({ name: 't_kc', graph: 'native', seeds: [1101], background: 'none', readout: { pools: { KC: KC }, sparse_cells: { KC: KC } },
    groups: [{ id: 'a1', conditions: [cond] }, { id: 'k0', model: { kcThreshold: 0 }, conditions: [cond] }, { id: 'a2', conditions: [cond] }] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pk, '--out', ok_, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(ok_, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), kk = (r) => JSON.stringify([r.pools, r.sparse]);
  const sum = (r) => r.sparse.KC.c.reduce((a, b) => a + b, 0);
  check('11 kcThreshold override: A->B->A, changes KC, sparse sums', kk(k[0]) === kk(k[2]) && k[1].pools.KC.drive_spikes > k[0].pools.KC.drive_spikes
    && k.every((r) => sum(r) === r.pools.KC.drive_spikes && r.sparse.KC.n === KC.length), `KC spikes ${k[0].pools.KC.drive_spikes} / kc0 ${k[1].pools.KC.drive_spikes} / ${k[2].pools.KC.drive_spikes}`); }
// syn_floor: min = minSyn changes nothing; min 3 onto PAM adds edges and changes PAM drive; A->B->A
{ const PAM = []; for (let i = 0; i < N; i++) if (/^PAM\d/.test(T[i])) PAM.push(i);
  const pf = path.join(tmp, 't_floor.json'), of_ = path.join(tmp, 't_floor.ndjson'); fs.rmSync(of_, { force: true });
  const cond = { id: 'sug', drives: [{ cells: of('LB3b').concat(of('LB3c')), rate: 100 }] };
  fs.writeFileSync(pf, JSON.stringify({ name: 't_floor', graph: 'native', seeds: [1101], background: 'none', readout: { pools: { PAM: PAM, PPL1: PAM.length ? [] : [] } },
    groups: [{ id: 'a1', conditions: [cond] }, { id: 'f6', syn_floor: [{ cells: PAM, min: 6 }], conditions: [cond] }, { id: 'f3', syn_floor: [{ cells: PAM, min: 3 }], conditions: [cond] }, { id: 'a2', conditions: [cond] }] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pf, '--out', of_, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(of_, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), kk = (r) => JSON.stringify(r.pools);
  check('12 syn_floor: min 6 == none, min 3 adds edges and changes PAM, A->B->A', kk(k[0]) === kk(k[1]) && kk(k[0]) === kk(k[3]) && k[2].n_floor_edges > 0 && kk(k[2]) !== kk(k[0]),
    `PAM spikes ${k[0].pools.PAM.drive_spikes} / floor3 ${k[2].pools.PAM.drive_spikes} (${k[2].n_floor_edges} edges)`); }
// oa_release: akhr_hz 2 (= oaFed) reproduces the static fed brain; akhr_hz 12 changes it; A->B->A
{ const po = path.join(tmp, 't_oa.json'), oo = path.join(tmp, 't_oa.ndjson'); fs.rmSync(oo, { force: true });
  const cond = { id: 'sug', drives: [{ cells: of('LB3b').concat(of('LB3c')), rate: 100 }] };
  fs.writeFileSync(po, JSON.stringify({ name: 't_oa', graph: 'native', seeds: [1101], background: 'orn6', readout: { types: ['MN9', 'DNp01'], pools: { all: Array.from({ length: N }, (_, i) => i) } },
    groups: [{ id: 'a1', conditions: [cond] }, { id: 'fed', oa_release: { akhr_hz: 2 }, conditions: [cond] }, { id: 'st', oa_release: { akhr_hz: 12 }, conditions: [cond] }, { id: 'a2', conditions: [cond] }] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', po, '--out', oo, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(oo, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), kk = (r) => JSON.stringify([r.pools, r.global_nondriven_drive_spikes]);
  check('13 oa_release: fed == default, starved differs, A->B->A', kk(k[0]) === kk(k[1]) && kk(k[0]) === kk(k[3]) && kk(k[2]) !== kk(k[0]),
    `all spikes ${k[0].pools.all.drive_spikes} / fed ${k[1].pools.all.drive_spikes} / starved ${k[2].pools.all.drive_spikes}; MN9 ${k[0].pools.MN9.drive_spikes} / ${k[2].pools.MN9.drive_spikes}`); }
// extended overrides: sizeAlpha at its calibrated value == none; wSyn/tRef/adaptInc/laminaBias/sizeAlpha changes reach the model; A->B->A
{ const pp = path.join(tmp, 't_ext.json'), op = path.join(tmp, 't_ext.ndjson'); fs.rmSync(op, { force: true });
  const cal = JSON.parse(fs.readFileSync('public/data/brain_params.json', 'utf8'));
  const g = (id, model) => ({ id, model, conditions: [C.both] });
  fs.writeFileSync(pp, JSON.stringify({ name: 't_ext', graph: 'native', seeds: [1101], background: 'orn6', readout,
    groups: [g('a1'), g('sa_same', { sizeAlpha: cal.sizeAlpha }), g('w', { wSyn: 0.68 }), g('sa', { sizeAlpha: 0.47 }), g('mix', { tRef: 4, adaptInc: 0.15, laminaBias: 3 }), g('a2')] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pp, '--out', op, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(op, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  check('14 extended overrides: sizeAlpha same == none, others change, A->B->A', key(k[0]) === key(k[1]) && key(k[0]) === key(k[5]) && key(k[0]) === key(branched[1]) && [2, 3, 4].every((i) => key(k[i]) !== key(k[0])),
    `GF ${k.map((r) => r.pools.DNp01.drive_spikes).join(' / ')}`); }
// manifest dt: dt 0.5 explicit == default; dt 0.25 runs and changes the result; bins still sum
{ const pd = path.join(tmp, 't_dt.json'), od = path.join(tmp, 't_dt.ndjson');
  const run1 = (dt) => { fs.rmSync(od, { force: true }); fs.writeFileSync(pd, JSON.stringify({ name: 't_dt', graph: 'native', seeds: [1101], background: 'orn6', readout, ...(dt ? { dt } : {}), groups: [{ id: 'g', conditions: [C.both] }] }));
    execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pd, '--out', od, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] }); return JSON.parse(fs.readFileSync(od, 'utf8').trim()); };
  const d0 = run1(null), d5 = run1(0.5), d25 = run1(0.25);
  check('15 manifest dt: 0.5 == default, 0.25 differs, bins sum', key(d0) === key(d5) && key(d0) === key(branched[1]) && key(d25) !== key(d0) && d25.pools.DNp01.bins.reduce((a, b) => a + b, 0) === d25.pools.DNp01.drive_spikes,
    `GF ${d0.pools.DNp01.drive_spikes} / dt0.25 ${d25.pools.DNp01.drive_spikes}`); }
// syn_floor overlap: two entries naming the same targets == one entry (each edge promoted once)
{ const PAM = []; for (let i = 0; i < N; i++) if (/^PAM\d/.test(T[i])) PAM.push(i);
  const pf = path.join(tmp, 't_floor2.json'), of2 = path.join(tmp, 't_floor2.ndjson'); fs.rmSync(of2, { force: true });
  const cond = { id: 'sug', drives: [{ cells: of('LB3b').concat(of('LB3c')), rate: 100 }] };
  fs.writeFileSync(pf, JSON.stringify({ name: 't_floor2', graph: 'native', seeds: [1101], background: 'none', readout: { pools: { PAM } },
    groups: [{ id: 'one', syn_floor: [{ cells: PAM, min: 3 }], conditions: [cond] }, { id: 'two', syn_floor: [{ cells: PAM, min: 3 }, { cells: PAM.slice(0, 100), min: 3 }], conditions: [cond] }] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pf, '--out', of2, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(of2, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  check('16 syn_floor overlap == single entry', JSON.stringify(k[0].pools) === JSON.stringify(k[1].pools) && k[0].n_floor_edges === k[1].n_floor_edges, `edges ${k[0].n_floor_edges} / ${k[1].n_floor_edges}`); }
// late_gain: cutting LPLC2/LC4 -> GF at 100 ms leaves the first bin identical and lowers the rest; empty late list == none; next condition restored
{ const pl = path.join(tmp, 't_late.json'), ol = path.join(tmp, 't_late.ndjson'); fs.rmSync(ol, { force: true });
  const late = { id: 'late', late_gain: { at_ms: 100, edges: L3 }, drives: C.both.drives }, empty = { id: 'empty', late_gain: { at_ms: 100, edges: [] }, drives: C.both.drives };
  fs.writeFileSync(pl, JSON.stringify({ name: 't_late', graph: 'native', seeds: [1101], background: 'orn6', readout, groups: [{ id: 'g', conditions: [C.both, late, empty, C.both] }] }));
  execFileSync('node', ['scripts/lesion/fb_screen.mjs', '--manifest', pl, '--out', ol, '--quiet'], { stdio: ['ignore', 'ignore', 'inherit'] });
  const k = fs.readFileSync(ol, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), b = (r) => r.pools.DNp01.bins;
  check('17 late_gain: causal (bin 0 equal, later lower), empty == none, graph restored', b(k[1])[0] === b(k[0])[0] && b(k[1])[1] < b(k[0])[1] && key(k[2]) === key(k[0]) && key(k[3]) === key(k[0]),
    `GF bins ${b(k[0])} / late ${b(k[1])} / empty ${b(k[2])} / after ${b(k[3])}`); }
process.exit(results.every(([, ok]) => ok) ? 0 : 1);
