// Exploratory refit (.conn-agents/tasks/explore-5h-record.md): the cross-entropy search of scripts/calib_search.mjs over the global parameters,
// with a fixed edge-gain file (a model-check candidate, e.g. gE 0.1) and minSyn held at 6 (the gain maps are defined on the minSyn-6 edge set).
// Differences from calib_search.mjs: minSyn removed from the search space; start = the calibrated brain_params.json; writes only to OUTDIR
// (never data/calib_best.json); candidate 0 is the incumbent as in the original.
//   NW=16 node scripts/lesion/calib_search_gain.mjs FIXED_JSON GENS POP OUTDIR
import { fork } from 'node:child_process';
import fs from 'node:fs';
const SPACE = { wSyn: [0.2, 1.2, 'log'], sizeAlpha: [0, 1, 'lin'], kcThreshold: [0, 30, 'lin'], inhGain: [0.3, 5, 'log'], eInh: [-85, -55, 'lin'], adaptInc: [0, 3, 'lin'], tRef: [2, 6, 'lin'], laminaBias: [0, 25, 'lin'] };
const fixed = JSON.parse(process.argv[2]); const GENS = +process.argv[3], POP = +process.argv[4], OUT = process.argv[5], NW = +(process.env.NW || 12);
fs.mkdirSync(OUT, { recursive: true });
const keys = Object.keys(SPACE);
const toU = (k, v) => { const [lo, hi, sc] = SPACE[k]; return sc === 'log' ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo); };
const fromU = (k, u) => { const [lo, hi, sc] = SPACE[k]; u = Math.min(1, Math.max(0, u)); const v = sc === 'log' ? lo * Math.pow(hi / lo, u) : lo + u * (hi - lo); return sc === 'int' ? Math.round(v) : +v.toFixed(3); };
const start = JSON.parse(fs.readFileSync('public/data/brain_params.json'));
let mu = keys.map((k) => toU(k, fixed[k] ?? start[k])), sd = keys.map(() => 0.15);
const workers = [...Array(NW)].map(() => fork(process.env.EVAL || 'scripts/calib_eval.mjs'));   // EVAL=scripts/lesion/calib_eval_v2.mjs for objective v2
const log = fs.createWriteStream(`${OUT}/log.jsonl`, { flags: 'a' });
let best = null;
function evalAll(cfgs) { return new Promise((res) => { const out = new Array(cfgs.length); let next = 0, done = 0;
  const give = (w) => { if (next >= cfgs.length) return; const id = next++; w.once('message', (m) => { out[id] = m; done++; log.write(JSON.stringify({ gen: G, ...m }) + '\n'); if (done === cfgs.length) res(out); else give(w); }); w.send({ id, cfg: cfgs[id] }); };
  workers.forEach(give); }); }
const gauss = () => { const u = 1 - Math.random(), v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
let G = 0;
for (let g = 0; g < GENS; g++) { G = g;
  const U = [...Array(POP)].map((_, n) => (n === 0 ? (best ? keys.map((k) => toU(k, best.cfg[k])) : mu.slice()) : mu.map((m, i) => m + sd[i] * gauss())));
  const cfgs = U.map((u) => ({ ...fixed, ...Object.fromEntries(keys.map((k, i) => [k, fromU(k, u[i])])) }));
  const t0 = Date.now(); const res = await evalAll(cfgs);
  const scored = res.map((r, i) => ({ u: U[i].map((x) => Math.min(1, Math.max(0, x))), s: r.error ? -1 : r.out.score, r })).sort((a, b) => b.s - a.s);
  if (!best || scored[0].s > best.s) { best = { s: scored[0].s, cfg: scored[0].r.cfg, out: scored[0].r.out, gen: g }; fs.writeFileSync(`${OUT}/best.json`, JSON.stringify(best, null, 1)); }
  const elite = scored.slice(0, Math.max(4, POP >> 2));
  mu = keys.map((_, i) => elite.reduce((a, e) => a + e.u[i], 0) / elite.length);
  sd = keys.map((_, i) => Math.max(0.04, Math.sqrt(elite.reduce((a, e) => a + (e.u[i] - mu[i]) ** 2, 0) / elite.length)));
  fs.writeFileSync(`${OUT}/mu.json`, JSON.stringify({ gen: g, mu: Object.fromEntries(keys.map((k, i) => [k, fromU(k, mu[i])])) }));
  console.log(`gen ${g} best ${best.s.toFixed(3)} gen-best ${scored[0].s.toFixed(3)} (${((Date.now() - t0) / 1000).toFixed(0)}s) mu ${keys.map((k, i) => k + '=' + fromU(k, mu[i])).join(' ')}`);
}
workers.forEach((w) => w.kill()); console.log('BEST', JSON.stringify(best.cfg), best.s.toFixed(3));
