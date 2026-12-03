// Exploratory objective v2 (.conn-agents/tasks/explore-5h-record.md): the original calib_eval objective plus a persistence term. The original
// objective cannot tell an ignited/persistent brain from a quiet one (intact refit stays ignited at the same score). Two protocols, no ORN
// background otherwise: (a) food-like odour (DM1, VA2, DM4, DM2, DP1m, VM2 ORNs) +25 Hz for 100 ms, then 900 ms off; (b) all odour ORNs at 6 Hz
// for 300 ms, then 700 ms off. Late activity = mean number of active neurons per 100 ms bin over the last 400 ms.
// noPersist = clamp(1 - mean(late_a, late_b) / 2000), weight 2 (the loom weight); score = weighted mean over the original 18.5 weight units + 2.
// calib_eval.mjs is imported, not modified. Worker protocol as calib_eval (process 'message'), and CLI with a JSON config.
import { fileURLToPath } from 'node:url';
import { evaluate, sim, D, ORN_ALL } from '../calib_eval.mjs';
const FOOD = ['ORN_DM1', 'ORN_VA2', 'ORN_DM4', 'ORN_DM2', 'ORN_DP1m', 'ORN_VM2'].flatMap((t) => D.byType(t));
const W_SUM = 18.5;   // sum of calib_eval's W (sugar 2, bitter 1, mix 1, kcSparse 1, kcSpecific .5, pnSpecific .5, dm1PN 1, baseline 1.5, offset 1, legs 1.5, rhythm 1, tarsalPER 1.5, sugarStop 1, noMDN .5, quietMN9 .5, loom 2, noFalseAlarm 1)
const clamp = (x) => Math.max(0, Math.min(1, x)), late = (t) => t.slice(-4).reduce((a, b) => a + b, 0) / 4;
export function evaluate2(cfg) {
  const o = evaluate(cfg);
  o.persistFood = late(sim(cfg, [[FOOD, 25]], 100, 900, 100).trace);
  o.persistBg = late(sim(cfg, [[ORN_ALL, 6]], 300, 700, 100).trace);
  o.terms.noPersist = clamp(1 - (o.persistFood + o.persistBg) / 2 / 2000);
  o.score_v1 = o.score; o.score = (o.score_v1 * W_SUM + 2 * o.terms.noPersist) / (W_SUM + 2);
  return o;
}
if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  process.on('message', (msg) => { try { process.send({ id: msg.id, cfg: msg.cfg, out: evaluate2(msg.cfg) }); } catch (e) { process.send({ id: msg.id, cfg: msg.cfg, error: String(e.stack) }); } });
  if (process.argv[2]) { const t0 = Date.now(); const o = evaluate2(JSON.parse(process.argv[2])); console.log(JSON.stringify(o, (k, v) => (typeof v === 'number' ? +v.toFixed(3) : v)), (Date.now() - t0) / 1000 + 's'); }
}
