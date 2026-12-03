// The page reads the files written by scripts/18_fullbrain_stats.py (build_summary, build_regions,
// write_maps) and converts them here into the shapes the renderers use. All knowledge of the file
// schema lives in this module; a missing field leaves the matching part of the page empty, never broken.
import { AREAS } from '../nulls/areas.js';
import { LEG_ORDER } from '../exp/gait.js';

const fin = (a) => (a || []).filter(Number.isFinite);
const range = (e) => (e ? { median: e.median, lo: e.min ?? e.lo, hi: e.max ?? e.hi, n: e.n } : null);
const E1_DRIVE_MS = 1000, BIN_MS = 50;   // plan v2 §3 drive window; panel protocol bin_ms (used only when the file does not say)

function method(d, B) {
  const gg = d.gain_grid ? Object.entries(d.gain_grid).map(([g, x]) => [g, { native: x.native_T ?? x.native ?? null, draws: fin(x.T ?? x.draws) }])
    .filter(([, x]) => x.native != null && x.draws.length) : [];
  return { B: B ?? d.n, n: d.n, complete: d.complete !== false, n_missing: d.n_missing ?? 0,
    T: fin(d.T), T_rank: fin(d.T_rank), exceed: d.exceed, exceed_rank: d.exceed_rank, p: d.p, p_holm: d.p_holm, rejected: d.rejected,
    edges_changed_frac: range(d.edges_changed_frac), gain_grid: gg.length ? Object.fromEntries(gg) : null };
}
function descriptive(d) {
  const sc = d.score;
  const T = sc ? [sc.T].filter(Number.isFinite) : fin(d.T), T_rank = sc ? [sc.T_rank].filter(Number.isFinite) : fin(d.T_rank);
  const rows = sc?.rows ?? (d.rows ? Object.fromEntries(Object.entries(d.rows).map(([k, v]) => [k, v?.[0]])) : null);
  return { T, T_rank, rows, n: d.n, n_missing: d.n_missing ?? 0, edges_changed_frac: range(d.edges_changed_frac) };
}
/** E2 vectors of one graph list (loom_graph dicts) */
function loom(list) {
  const L = (list || []).filter((x) => x && x.of);
  return { escape_frac: L.map((x) => x.escapes / x.of), gf_peak_hz: L.map((x) => x.gf_max ?? NaN), false_alarms: L.map((x) => x.false_alarms ?? NaN), of: L[0]?.of };
}

/** legacy rewire collision counts (v2 §5, job J1). The stats script writes top-level
 *  legacy_collisions: {edges_w3, source, draws: {rewire: {duplicates_w3, edges_rewired, ...}, rewirerecip: {...}}, added_after_run};
 *  flatter shapes ({rewire: n, ...}, library.legacy_collisions) are read too. */
function legacy(S) {
  const key = Object.keys(S).find((k) => /legacy/i.test(k) && /collision|duplicate/i.test(k));
  const v = key ? S[key] : S.library?.legacy_collisions;
  if (!v || typeof v !== 'object') return null;
  const base = v.draws && typeof v.draws === 'object' ? v.draws : v;
  const num = (x) => (Number.isFinite(x) ? x : x && typeof x === 'object' ? [x.duplicates_w3, x.inert_collisions, x.duplicates, x.duplicate_edges, x.collisions, x.count, x.n].find(Number.isFinite) ?? null : null);
  const ent = Object.entries(base), find = (re, not) => ent.find(([k]) => re.test(k) && !(not && not.test(k)))?.[1];
  const rw = find(/rewire/i, /recip/i), rr = find(/recip/i);
  const out = { rewire: num(rw), rewirerecip: num(rr), rewired: { rewire: rw?.edges_rewired ?? null, rewirerecip: rr?.edges_rewired ?? null },
    seed: rw?.seed ?? rr?.seed ?? null, edges_w3: v.edges_w3 ?? null, effective_edges: v.effective_edges ?? null, source: v.source ?? null, note: v.added_after_run ?? null };
  return out.rewire != null || out.rewirerecip != null ? out : null;
}

/** summary.json -> page model */
export function pageModel(S) {
  const pr = S.protocol || {}, E1 = S.E1 || {}, nat = E1.native || {}, b = nat.band20 || {};
  const methods = Object.fromEntries(Object.entries(E1.methods || {}).map(([m, d]) => [m, method(d, pr.B)]));
  const desc = Object.fromEntries(Object.entries(E1.descriptive || {}).map(([m, d]) => [m, descriptive(d)]));
  const band = b.T_q ? { lo: b.T_q[0], hi: b.T_q[2], how: `5–95% of T_cont over all ${b.n_subsets ?? '–'} sets of three seeds from the ${(b.seeds || []).length} native seeds` }
    : fin(b.T).length ? { lo: Math.min(...fin(b.T)), hi: Math.max(...fin(b.T)), how: `range of T_cont over ${fin(b.T).length} seed sets` } : null;
  const e1 = nat.T == null ? null : {
    statistic: E1.statistic, holm: E1.holm,
    // T_le_half: the plan's prespecified validity rule (T_cont <= 0.5), as exported by the stats script
    native: { T: nat.T, T_le_half: nat.T_le_half ?? (nat.T <= 0.5), T_all: nat.T_all, T_rank: nat.T_rank, T_all_rank: nat.T_all_rank, rows: nat.rows || {}, rows_rank: nat.rows_rank || {},
      contrast: nat.c || {}, pass: nat.pass || {}, rest_rate_hz: nat.rest_rate, band },
    methods, descriptive: desc };
  // E2: native in E2.native, draws per method in E1.methods[m].e2 (first 19 spokes)
  const e2n = S.E2?.native;
  const e2m = Object.fromEntries(Object.entries(E1.methods || {}).map(([m, d]) => [m, loom(d.e2)]).filter(([, x]) => x.escape_frac.length));
  const e2d = Object.fromEntries(Object.entries(E1.descriptive || {}).map(([m, d]) => [m, loom(d.e2)]).filter(([, x]) => x.escape_frac.length));
  // noise band of the escape share, defined like the T_cont band: every set of three native seeds, 5–95%
  const seedsE2 = Object.values(S.E2?.native_band || {}).filter((x) => x.of), bandE2 = [];
  for (let a = 0; a < seedsE2.length; a++) for (let b = a + 1; b < seedsE2.length; b++) for (let c = b + 1; c < seedsE2.length; c++) {
    const t = [seedsE2[a], seedsE2[b], seedsE2[c]];
    bandE2.push(t.reduce((s, x) => s + x.escapes, 0) / t.reduce((s, x) => s + x.of, 0));
  }
  bandE2.sort((x, y) => x - y);
  const qE2 = (q) => bandE2[Math.round(q * (bandE2.length - 1))];
  const e2 = e2n?.of ? { of: e2n.of, native: { escape_frac: e2n.escapes / e2n.of, escapes: e2n.escapes, gf_peak_hz: e2n.gf_max, false_alarms: e2n.false_alarms },
    band: bandE2.length ? { escape_frac: [qE2(0.05), qE2(0.95)], n: bandE2.length, seeds: seedsE2.length } : null, methods: e2m, descriptive: e2d } : null;
  // E3: native in E3.native, draws per method in E1.methods[m].e3_share
  const e3n = S.E3?.native;
  const share = (o) => Object.fromEntries(Object.entries(o || {}).map(([m, d]) => [m, { share: fin(d.e3_share) }]).filter(([, x]) => x.share.length));
  const e3q = e3n?.band20?.share_q ?? e3n?.share_q ?? e3n?.band?.share_q, e3b = fin(Array.isArray(e3n?.band) ? e3n.band : e3n?.band?.share);
  const e3band = e3q ? { lo: e3q[0], hi: e3q[2], how: '5–95% over sets of noise seeds' } : e3b.length ? { lo: Math.min(...e3b), hi: Math.max(...e3b), how: `range over ${e3b.length} noise seeds` } : null;
  const e3 = e3n?.share == null ? null : { native: { share: e3n.share, band: e3band, by_stim: e3n.share_by_stim, zero_denominator: e3n.zero_denominator || [],
    suppression_hz: e3n.suppression_U != null ? { U: e3n.suppression_U, outside: e3n.suppression_outside_U } : null }, methods: share(E1.methods), descriptive: share(E1.descriptive) };
  // maps written by write_maps: "<stim>.<cond>" names, signed log1p scale reaching ±xmax
  const mw = S.maps_written || [];
  const maps = mw.length && pr.maps?.xmax ? { have: new Set(mw), stims: [...new Set(mw.map((x) => x.split('.')[0]))], conds: [...new Set(mw.map((x) => x.split('.').slice(1).join('.')))],
    vmax_hz: pr.maps.xmax, zero: 128, excluded: 0 } : null;
  const panel = Array.isArray(S.panel) ? S.panel : S.panel ? Object.entries(S.panel).map(([id, x]) => ({ id, ...x })) : null;
  return { protocol: { ...pr, n_tests: Object.keys(methods).length }, generated: S.generated || null, panel,
    E1: e1, E2: e2, E3: e3, maps, legacy: legacy(S), coverage: S.descriptive_coverage || null, descriptive_incomplete: !!S.descriptive_incomplete,
    manifest: S.manifest || {}, torn_lines: S.torn_lines || 0 };
}

const vec = (o) => (o ? { mid: o.mean ?? o.q50 ?? o.mid, lo: o.lo ?? o.q05, hi: o.hi ?? o.q95 } : null);

/** regions.json -> { areas, superclasses, legpools, bin_ms, groups: { key: { stim, exp, label, conds, windows_ms } } }.
 *  scNames: superclass names (meta.json) when the file does not carry them. Time courses start at the rest
 *  window; the drive onset is the rest length (regions.json windows_ms, else summary protocol.windows_ms),
 *  else n_bins - drive_ms / bin_ms. */
export function regionModel(R, scNames, seedsN = 3, protocol = {}) {
  const bin = R.bin_ms ?? R.timecourse?.bin_ms ?? BIN_MS, groups = {};
  const w = R.windows_ms ?? protocol.windows_ms, restMs = w?.rest ? w.rest[1] - w.rest[0] : null;
  const add = (key, stim, exp, rate, drive, conds) => {
    const out = {};
    let nb = 0;
    for (const [c, e] of Object.entries(conds || {})) {
      if (!e || !e.area) continue;
      const nested = e.timecourse && (e.timecourse.area || e.timecourse.legpool);    // {area, legpool} or a flat area block
      const tc = vec(nested ? e.timecourse.area : e.timecourse), tl = vec(nested ? e.timecourse.legpool : e.timecourse_legpool ?? e.legpool_timecourse);
      if (tc?.mid?.length) nb = tc.mid[0]?.length || nb;
      out[c] = { kind: c === 'native' ? 'seeds' : 'draws', n: c === 'native' ? seedsN : (e.area.n ?? 1),
        area: vec(e.area), superclass: vec(e.superclass), legpool: vec(e.legpool), tc: tc ? { area: tc, legpool: tl } : null };
    }
    if (!out.native) return;
    const rest = restMs ?? Math.max(0, nb - Math.round(drive / bin)) * bin;
    groups[key] = { stim, exp, rate, drive_ms: drive, conds: out, windows_ms: nb ? { drive: [rest, rest + drive] } : null };
  };
  for (const [stim, conds] of Object.entries(R.E1 || {})) add(stim, stim, 'E1', null, E1_DRIVE_MS, conds);
  for (const [key, conds] of Object.entries(R.E3 || {})) {    // "s1@100Hz/2000ms" or "e3_s1_40@40Hz/2000ms"
    const m = key.match(/^(?:e3_)?(s\d+)(?:_\w+)?@([\d.]+)Hz\/([\d.]+)ms$/);
    if (m) add(key, m[1], 'E3', +m[2], +m[3], conds);
  }
  const nSc = Object.values(groups)[0]?.conds.native.superclass?.mid?.length ?? 0;
  return { areas: R.areas || AREAS, superclasses: R.superclasses || (scNames?.length === nSc ? scNames : Array.from({ length: nSc }, (_, i) => `class ${i + 1}`)),
    legpools: R.legpools || LEG_ORDER, bin_ms: bin, t0_ms: 0, groups };
}
