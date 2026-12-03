// E2 runner (descriptive): closed-loop loom escape (FlyAgent + MuJoCo + flyvis) on one graph, one
// record per seed. Logic of scripts/nulls_threat_check.mjs (sim-time looms through
// fly.launchThreat()), with the graph from --graph instead of public/data/nulls/, wSyn scaled by a
// plain --gain, and per-step escape detection. Raw quantities only (plan v2 §7.1 loom record).
//
// Per loom: onset (at_ms), whether a jump or flight started within escape_window_ms and its latency,
// the escape-detector peaks of nulls_threat_check.mjs (gf_max = peak GF command, to_max, gf_burst_max,
// to_over_slow_max, gated_ms), behaviour at launch, and per watched cell type its rate (Hz per neuron)
// in the pre_ms before onset and the loom_ms after it. Per run: jump/flight onsets outside every
// escape window (false_alarms) and the time spent per behaviour label (labels_ms).
import { parseArgs, numList, loadPanel, bandSeeds, nativeData, loadGraph, graphInfo, parseGain, ndjsonOut, stringifyRounded, makeFly } from './fb_lib.mjs';

const USAGE = `node scripts/fullbrain/fb_loom.mjs --graph native|PATH --out FILE.ndjson[.gz] [options]
  --panel FILE      built panel (default config/fullbrain_panel.json; section "loom")
  --seeds a,b,c     noise seeds (default: panel.seeds = 1101,1102,1103)
  --band all|N|a,b  native only: descriptive extra seeds from panel.band.seeds, records get band:true
  --gain G          plain number, scales wSyn (default 1)
  --secs S --threats 2000,5000   override panel.loom (smoke tests only)
  --method M --index i --tag T   record labels
  --resume          skip seeds already in --out`;
const A = parseArgs({ graph: 'native', panel: 'config/fullbrain_panel.json', seeds: '', band: '', gain: '1', out: '', secs: '', threats: '', method: '', index: '', tag: '', resume: false, quiet: false }, USAGE);
if (!A.out) throw new Error(`--out is required\n${USAGE}`);
const { panel, sha: panelSha } = loadPanel(A.panel);
const L = { secs: 7, threats_ms: [2000, 5000], escape_window_ms: 1300, pre_ms: 500, loom_ms: 700, watch_types: ['LPLC2', 'LC4', 'DNp01'], ...panel.loom };
if (A.secs !== '') L.secs = Number(A.secs);
if (A.threats !== '') L.threats_ms = numList(A.threats);
const D = nativeData();
const g = loadGraph(A.graph, D, { method: A.method || null, index: A.index === '' ? null : A.index });
const gain = parseGain(A.gain);
const seeds = A.seeds ? numList(A.seeds) : panel.seeds;
const band = bandSeeds(A.band, panel, g, seeds);
const out = ndjsonOut(A.out, { resume: A.resume });
const watch = L.watch_types.map((t) => [t, D.byType(t)]).filter(([t, ix]) => ix.length || console.warn(`watch type ${t} absent`));
const { DEFAULT_ENV } = await import('../../src/sim/world.js');
const baseRec = { exp: 'E2', method: g.method, index: g.index, gain, tag: A.tag || null };
const info = { panel_sha: panelSha, graph: graphInfo(g), protocol_override: A.secs !== '' || A.threats !== '' || undefined };

for (const [seed, isBand] of [...seeds.map((s) => [s, false]), ...band.map((s) => [s, true])]) {
  if (out.has({ ...baseRec, seed })) continue;
  const t0 = Date.now();
  const { fly, brain } = await makeFly(D, g, { seed, gain, env: structuredClone(DEFAULT_ENV), params: panel.model?.params });
  const t1 = Date.now();
  const spikes = (ix) => { let s = 0; for (const i of ix) s += brain.spikeCount[i]; return s; };
  const looms = [], pre = {}, labels = {}, steps = Math.round(L.secs * 1000);
  let cur = null, ev0 = 0, falseAlarms = 0;
  for (let s = 1; s <= steps; s++) {
    for (const th of L.threats_ms) if (s === th - L.pre_ms) pre[th] = watch.map(([, ix]) => spikes(ix));
    if (L.threats_ms.includes(s)) {
      fly.launchThreat();
      cur = { at_ms: s, behavior_at_launch: fly.behavior(fly.state()), escaped: false, latency_ms: null, cause: null, gf_max: 0, to_max: 0, gf_burst_max: 0, to_over_slow_max: 0, gated_ms: 0,
        _n0: watch.map(([, ix]) => spikes(ix)), _pre: pre[s] || null };
      looms.push(cur);
    }
    fly.step();
    const evNow = fly.jumps + fly.flights;
    if (evNow > ev0) {   // a jump or flight started this step
      const r = looms.find((x) => s >= x.at_ms && s < x.at_ms + L.escape_window_ms);
      if (r && !r.escaped) { r.escaped = true; r.latency_ms = s - r.at_ms; r.cause = fly.motor.jumpCause ?? null; }
      else if (!r) falseAlarms += evNow - ev0;
      ev0 = evNow;
    }
    if (cur && s - cur.at_ms < L.escape_window_ms) {   // escape-detector state (src/sim/scaffold/plugins/escapeJump.js), as nulls_threat_check.mjs
      const m = fly.motor, gate = fly.scaffolds.escapeGate;
      cur.gf_max = Math.max(cur.gf_max, m.cmd.escape || 0); cur.to_max = Math.max(cur.to_max, m.cmd.takeoff || 0);
      cur.gf_burst_max = Math.max(cur.gf_burst_max, m.gfTimes?.length || 0);
      cur.to_over_slow_max = Math.max(cur.to_over_slow_max, (m.cmd.takeoff || 0) / Math.max(1e-6, m.toSlow || 1));
      if (gate && (fly.t - gate.lastTouch < gate.params.touchMs || fly.t - gate.lastPivot < gate.params.pivotMs)) cur.gated_ms++;
    }
    if (cur && s === cur.at_ms + L.loom_ms) for (const [k, [t, ix]] of watch.entries()) {
      cur[t.toLowerCase()] = { pre: cur._pre ? (cur._n0[k] - cur._pre[k]) / ix.length / (L.pre_ms / 1000) : null, loom: (spikes(ix) - cur._n0[k]) / ix.length / (L.loom_ms / 1000) };
    }
    if (s % 20 === 0) { const b = fly.behavior(fly.state()); labels[b] = (labels[b] || 0) + 20; }
  }
  out.write({ ...baseRec, seed, band: isBand || undefined, secs: L.secs, escape_window_ms: L.escape_window_ms, n_looms: looms.length, escapes: looms.filter((r) => r.escaped).length,
    looms: looms.map(({ _n0, _pre, ...r }) => ({ ...r, complete: r.at_ms + L.escape_window_ms <= steps })), false_alarms: falseAlarms, jumps: fly.jumps, flights: fly.flights,
    labels_ms: labels, ...info, setup_ms: t1 - t0, loop_ms: Date.now() - t1 });
  out.flush();
  if (!A.quiet) console.error(`${g.method}.${g.index} seed ${seed}: ${((Date.now() - t0) / 1000).toFixed(1)} s wall for ${L.secs} s`);
  fly.dispose?.();
}
console.log(stringifyRounded({ out: out.path, graph: graphInfo(g), gain, seeds, band }));
