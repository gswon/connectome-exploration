// fullbrain.html: renders the page files of scripts/18_fullbrain_stats.py (site/public/data/fullbrain/),
// converted by adapt.js. T, p, Holm and every score come from the file; the page only formats them and
// computes display summaries (median, 5–95% of draws, counts), plus one consistency check of the counts.
import { T, fmt, STIM, ROW_LABEL, PRIMARY_ROWS, CONFIRMATORY, DESCRIPTIVE, METHOD_NOTE, condInfo } from './text.js';
import { pageModel } from './adapt.js';
import { stripChart } from './strip.js';
import { h, esc, sortNum, quantile, finite } from './ui.js';
import { mapsSection } from './maps.js';
import { closedLoopSection } from './closedloop.js';

const DIR = `${import.meta.env.BASE_URL}data/fullbrain/`;
const q = (a, p) => quantile(sortNum(a), p);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}
/** known conditions in page order, then any others the data has */
const ordered = (obj, known) => (obj ? known.filter((k) => obj[k]).concat(Object.keys(obj).filter((k) => !known.includes(k))) : []);
const changedText = (e) => (e?.median == null ? '' : `${T.edges(fmt.pc(e.median))}${e.lo != null && e.hi != null && fmt.pc(e.lo) !== fmt.pc(e.hi) ? ` (${fmt.pc(e.lo)}–${fmt.pc(e.hi)})` : ''}`);
const secs = (w) => (w ? +((w[1] - w[0]) / 1000).toPrecision(3) : null);
const section = (id, title, ...kids) => { const s = h('section', { id, 'aria-labelledby': `${id}-h` }); s.append(h('h2', { id: `${id}-h` }, title), ...kids); return s; };
const p = (html, cls) => h('p', cls ? { class: cls } : {}, html);
const key = (items) => h('div', { class: 'skey', 'aria-hidden': 'true' }, items.map(([k, t]) => `<span><i class="${k}"></i>${esc(t)}</span>`).join(''));
const yes = '<span class="yes" aria-label="yes">✓</span>';

// ------------------------------------------------------------------ main result (top of the page)
/** steering gate: how many of s5, s6 pass */
const steerGate = (g) => (g.s5 == null && g.s6 == null ? null : (g.s5 ? 1 : 0) + (g.s6 ? 1 : 0));
const gateText = (k, g) => (k === 'steer' ? (steerGate(g) == null ? '–' : `${steerGate(g)} of 2 sides pass`) : g[k] == null ? '–' : g[k] ? '✓ passes' : '✗ fails');

function headSection(S) {
  const E = S.E1, n = E.native, g = n.pass || {}, d = S.protocol.delta_hz ?? 1;
  const box = h('section', { class: `card headline${n.T_le_half ? ' fail' : ''}`, 'aria-labelledby': 'head-h' });
  box.append(h('h2', { id: 'head-h' }, T.headH), p(n.T_le_half ? T.headFail(fmt.t(n.T)) : T.headOk(fmt.t(n.T)), 'compare-line'));
  const ids = Object.keys(STIM).filter((k) => g[k] != null), lab = (k) => `<b>${k}</b> ${esc(STIM[k].short)}`;
  box.append(h('div', { class: 'gates' }, `<div><span class="gp">✓ ${T.headPass}</span><span>${ids.filter((k) => g[k]).map(lab).join(', ') || '–'}</span></div>`
    + `<div><span class="gf">✗ ${T.headFailRows}</span><span>${ids.filter((k) => !g[k]).map(lab).join(', ') || '–'}</span></div>`));
  box.append(p(T.headGate(d), 'hint'));
  box.append(p(T.headInT(PRIMARY_ROWS.map((k) => `${esc(ROW_LABEL[k])} ${fmt.t(n.rows[k])} (${gateText(k, g).replace(/^[✓✗] /, '')})`).join('; '))));
  const ms = ordered(E.methods, CONFIRMATORY), tested = ms.filter((k) => E.methods[k].p != null);
  if (!tested.length || tested.length < ms.length) box.append(p(T.headNotRun));
  else {
    const rej = tested.filter((k) => E.methods[k].rejected);
    if (rej.length) box.append(p(T.headRej(rej.map((k) => `${esc(condInfo(k).label)} (C = ${E.methods[k].exceed})`).join(', '))));
    else {
      const best = tested.slice().sort((a, b) => E.methods[a].p - E.methods[b].p)[0], dm = E.methods[best];
      box.append(p(T.headNoRej(tested.length, fmt.p(dm.p), esc(condInfo(best).label), dm.exceed, dm.B, fmt.p(dm.p_holm))));
    }
  }
  return box;
}

// ------------------------------------------------------------------ what was tested
function testedSection(S) {
  const sizes = Object.fromEntries((S.panel || []).map((r) => [r.id, r])), pr = S.protocol;
  const sz = (n) => (n != null ? ` <span class="note">(${fmt.n(n)})</span>` : '');
  const head = `<tr>${T.panelCols.map((c) => `<th scope="col" class="l">${c}</th>`).join('')}</tr>`;
  const body = Object.entries(STIM).map(([id, s]) => { const z = sizes[id] || {};
    return `<tr><td class="l"><b>${id}</b> ${esc(s.short)}</td><td class="l">${esc(s.driven)}${sz(z.n_driven)}</td><td class="l">${esc(s.P)}${sz(z.n_P)}</td>
      <td class="l">${esc(s.Q)}${sz(z.n_Q)}</td><td class="l">${esc(s.src)}</td><td class="l">${s.primary ? yes : `<span class="note">${esc(T.notPrimary(s.why))}</span>`}</td></tr>`; }).join('');
  const w = pr.windows_ms;
  return section('tested', T.testedH,
    p(T.testedIntro((pr.seeds || []).length || 3, pr.B ?? 199, T.timing(secs(w?.rest), secs(w?.drive), pr.rate_hz))),
    h('div', { class: 'tablewrap' }, `<table><caption>Rows s5 and s6 are scored together as one turning row.${S.panel ? ' Numbers in brackets: neurons in each set.' : ''}</caption><thead>${head}</thead><tbody>${body}</tbody></table>`),
    p(T.drawsText));
}

// ------------------------------------------------------------------ native validity
function nativeSection(S) {
  const n = S.E1.native, b = n.band, s = section('native', T.nativeH);
  s.append(p(T.nativeLine(fmt.t(n.T), fmt.t(n.T_all), fmt.t(n.T_rank)), 'compare-line'));
  if (b) s.append(p(esc(T.bandLine(b.how, fmt.t(b.lo), fmt.t(b.hi))), 'hint'));
  if (n.T_le_half) s.append(p(T.nativeWeak, 'warn status'));   // the plan's rule, T_cont <= 0.5, from the stats script
  s.append(p(T.halfMeaning, 'hint'));
  const rows = ['s1', 's2', 's3', 's4', 'steer', 's7', 's8', 's9', 's10'].filter((k) => n.rows[k] != null), c = n.contrast;
  const cText = (k) => (k === 'steer' ? [c.s5, c.s6].map((x) => (x == null ? '–' : fmt.hz(x))).join(' / ') : c[k] == null ? '–' : fmt.hz(c[k]));
  s.append(h('div', { class: 'tablewrap' }, `<table><caption>${T.rowsCaption}</caption>
    <thead><tr>${T.rowCols.map((x, i) => `<th scope="col"${i < 2 ? ' class="l"' : ''}>${x}</th>`).join('')}</tr></thead><tbody>${rows.map((k) =>
    `<tr><td class="l">${esc(ROW_LABEL[k] || k)}</td><td class="l">${gateText(k, n.pass)}</td><td>${fmt.t(n.rows[k])}</td><td>${fmt.t(n.rows_rank[k])}</td><td>${cText(k)}</td><td>${PRIMARY_ROWS.includes(k) ? yes : ''}</td></tr>`).join('')}</tbody></table>`));
  return s;
}

// ------------------------------------------------------------------ E1: the test
function e1Section(S) {
  const E = S.E1, pr = S.protocol, nat = E.native.T, band = E.native.band;
  const B = pr.B ?? 199, alpha = pr.alpha ?? 0.05, ms = ordered(E.methods, CONFIRMATORY), m = pr.n_tests || ms.length;
  const s = section('e1', T.e1H);
  s.append(p(T.e1Intro(B, m, alpha)));
  const verdicts = [], warns = [];
  const rows = ms.map((k) => {
    const d = E.methods[k], c = condInfo(k), counted = d.T.filter((v) => v >= nat).length, tested = d.p != null;
    if (tested && d.exceed != null && d.exceed !== counted) warns.push(T.countMismatch(c.label, d.exceed, counted));
    const ex = d.exceed ?? counted, nB = d.B ?? d.T.length;
    verdicts.push(!tested ? T.notTested(nB, d.n_missing, c.label) : d.rejected ? T.rejected(nB, ex, c.label) : T.notRejected(nB, ex, c.label));
    const result = tested
      ? `p = <b>${fmt.p(d.p)}</b> · Holm p = <b>${fmt.p(d.p_holm)}</b><br><span class="${d.rejected ? 'rej' : 'norej'}">${d.rejected ? 'Rejected' : 'Not rejected'}: ${ex} of ${nB} draws at or above</span>`
      : `<span class="norej">${esc(d.n_missing ? T.incomplete(d.n_missing, nB) : T.waiting)}</span>`;
    return { key: k, label: c.label, color: c.color, values: d.T, sub: [changedText(d.edges_changed_frac), METHOD_NOTE[k]].filter(Boolean).join(' · '), result,
      ariaExtra: tested ? `${ex} of ${nB} draws at or above the normal brain. p ${fmt.p(d.p)}, Holm p ${fmt.p(d.p_holm)}, ${T.rowVerdictShort(d.rejected)}.` : 'Not tested yet.' };
  });
  const desc = ordered(E.descriptive, DESCRIPTIVE).filter((k) => E.descriptive[k].T.length).map((k) => {
    const d = E.descriptive[k], c = condInfo(k), single = d.T.length === 1;
    const extra = k === 'ablate_lplc2gf' && d.rows?.s8 != null ? `loom row ${fmt.t(d.rows.s8)} (normal ${fmt.t(E.native.rows.s8)})` : single ? `T_cont = ${fmt.t(d.T[0])}` : `median T_cont ${fmt.t(q(d.T, 0.5))}`;
    return { key: k, label: c.label, color: c.color, values: d.T, single, sub: [changedText(d.edges_changed_frac), METHOD_NOTE[k]].filter(Boolean).join(' · '), result: esc(extra) };
  });
  s.append(key([['k-dot', 'one shuffled draw'], ['k-nat', `normal brain (T_cont = ${fmt.t(nat)})`], ...(band ? [['k-band', 'normal brain, simulation noise']] : []), ['k-ref', `0.5: ${T.half}`]]));
  const box = h('div');
  s.append(box);
  stripChart(box, { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], axisLabel: T.axisT, fmt: fmt.t, valueName: 'T_cont', native: { x: nat, lo: band?.lo, hi: band?.hi }, ref: { x: 0.5 },
    groups: [{ rows }, ...(desc.length ? [{ title: T.descriptiveRows, rows: desc }] : [])] });
  const tested = ms.filter((k) => E.methods[k].p != null);
  if (tested.length) s.append(p(T.holmNote(B, m, alpha), 'hint'));
  if (E.holm && /not run/i.test(E.holm)) s.append(p(esc(`Holm: ${E.holm}.`), 'warn'));
  s.append(h('ul', { class: 'verdicts' }, verdicts.map((v) => `<li>${esc(v)}</li>`).join('')));
  for (const w of warns) s.append(p(esc(w), 'warn'));
  s.append(e1Table(E, ms, nat), gainPanel(S, ms));
  return s;
}

function e1Table(E, ms, nat) {
  const tr = (k, d, test) => {
    const v = d.T, c = condInfo(k), tested = test && d.p != null, ex = d.exceed ?? v.filter((x) => x >= nat).length;
    return `<tr><td class="l"><i class="chip" style="background:${esc(c.color)}"></i>${esc(c.label)}</td><td>${v.length}</td><td>${fmt.t(q(v, 0.5))}</td>
      <td>${v.length > 1 ? `${fmt.t(q(v, 0.05))}–${fmt.t(q(v, 0.95))}` : '–'}</td><td>${tested ? ex : '–'}</td><td>${tested ? fmt.p(d.p) : '–'}</td><td>${tested ? fmt.p(d.p_holm) : '–'}</td>
      <td class="l">${!test ? 'description' : !tested ? 'not tested yet' : d.rejected ? 'rejected' : 'not rejected'}</td><td>${d.T_rank?.length ? fmt.t(q(d.T_rank, 0.5)) : '–'}</td><td>${test && d.exceed_rank != null ? d.exceed_rank : '–'}</td>
      <td>${d.edges_changed_frac?.median != null ? fmt.pc(d.edges_changed_frac.median) : '–'}</td></tr>`;
  };
  const rows = ms.map((k) => tr(k, E.methods[k], true)).join('') + ordered(E.descriptive, DESCRIPTIVE).map((k) => tr(k, E.descriptive[k], false)).join('');
  return h('details', {}, `<summary>${T.tableSummary}</summary><div class="tablewrap"><table><caption>Normal brain: T_cont = ${fmt.t(nat)} (confirmatory), T_rank = ${fmt.t(E.native.T_rank)} (descriptive). C: draws with T_cont ≥ the normal brain’s T_cont (ties included). The T_rank columns are descriptive and decide nothing.</caption>
    <thead><tr>${T.e1Cols.map((x, i) => `<th scope="col"${i === 0 || i === 7 ? ' class="l"' : ''}>${x}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div>`);
}

function gainPanel(S, ms) {
  const E = S.E1, withGrid = ms.filter((k) => E.methods[k].gain_grid);
  const wrap = h('div', { class: 'card' });
  wrap.append(h('h3', {}, `${T.gainH}<span class="tag">description</span>`), p(T.gainIntro, 'hint'));
  if (!withGrid.length) { wrap.append(p('No less-excitable runs in this data file yet.', 'note')); return wrap; }
  const pills = h('div', { class: 'pills small', role: 'group', 'aria-label': 'Shuffle' }), box = h('div');
  wrap.append(pills, box);
  let cur = withGrid[0];
  const render = () => {
    pills.innerHTML = withGrid.map((k) => `<button class="pill" aria-pressed="${k === cur}" data-v="${k}"><i style="background:${esc(condInfo(k).color)}"></i>${esc(condInfo(k).short)}</button>`).join('');
    pills.querySelectorAll('button').forEach((b) => { b.onclick = () => { cur = b.dataset.v; render(); }; });
    const d = E.methods[cur], gg = { 1: { native: E.native.T, draws: d.T.slice(0, 19) }, ...d.gain_grid };
    const rows = Object.keys(gg).map(Number).sort((a, b) => b - a).map((g) => {
      const e = gg[g], v = e.draws;
      return { key: String(g), label: T.gainRow(g), values: v, nativeX: e.native, band: g === 1, sub: `normal brain T_cont ${fmt.t(e.native)}`,
        result: v.length ? `${v.filter((x) => x >= e.native).length} of ${v.length} draws at or above · median ${fmt.t(q(v, 0.5))}` : '' };
    });
    const b = E.native.band;
    stripChart(box, { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], axisLabel: T.axisT, fmt: fmt.t, valueName: 'T_cont', native: { x: E.native.T, lo: b?.lo, hi: b?.hi }, ref: { x: 0.5 }, groups: [{ rows }] });
  };
  render();
  return wrap;
}

// ------------------------------------------------------------------ E2: loom escape (description)
function e2Section(S) {
  const E = S.E2, k = E.of ?? 6, s = section('e2', T.e2H), all = { ...E.methods, ...E.descriptive };
  const pills = h('div', { class: 'pills small', role: 'group', 'aria-label': 'Measure' }), box = h('div'), line = h('p', { class: 'hint' });
  s.append(p(T.e2Intro(k)), key([['k-dot', 'one shuffled draw'], ['k-nat', 'normal brain'], ...(E.band ? [['k-band', 'normal brain, simulation noise (escapes only)']] : [])]), pills, box, line);
  let metric = 'escape_frac';
  const render = () => {
    const metrics = Object.keys(T.e2Metrics).filter((m) => Number.isFinite(E.native[m]));
    pills.innerHTML = metrics.map((m) => `<button class="pill" aria-pressed="${m === metric}" data-v="${m}">${T.e2Metrics[m]}</button>`).join('');
    pills.querySelectorAll('button').forEach((b) => { b.onclick = () => { metric = b.dataset.v; render(); }; });
    const nat = E.native[metric], frac = metric === 'escape_frac', discrete = metric !== 'gf_peak_hz';
    const [blo, bhi] = frac && E.band ? E.band.escape_frac : [NaN, NaN];
    const top = frac ? 1 : Math.max(discrete ? 3 : 1, nat, ...Object.values(all).flatMap((d) => finite(d[metric]))) * (discrete ? 1 : 1.05);
    const f = frac ? (x) => (Number.isFinite(x) ? `${+(x * k).toFixed(1)} of ${k}` : '–') : metric === 'gf_peak_hz' ? fmt.hz : (x) => (Number.isFinite(x) ? String(Math.round(x * 100) / 100) : '–');
    const mk = (keys) => keys.map((key) => {
      const v = finite(all[key][metric]), c = condInfo(key), single = v.length === 1;
      const res = single ? f(v[0]) : frac ? `${v.filter((x) => x >= nat).length} of ${v.length} escaped at least as often` : metric === 'false_alarms'
        ? `${v.filter((x) => x > 0).length} of ${v.length} with any` : `median ${f(q(v, 0.5))}`;
      return { key, label: c.label, color: c.color, values: v, single, result: esc(res) };
    }).filter((r) => r.values.length);
    stripChart(box, { domain: [0, top], ticks: frac && k <= 12 ? Array.from({ length: k + 1 }, (_, i) => i / k) : undefined, axisLabel: T.e2Axis[metric](k), fmt: f, tickFmt: frac ? (t) => String(Math.round(t * k)) : undefined,
      mode: discrete ? 'stack' : 'jitter', native: { x: nat, lo: blo, hi: bhi },
      groups: [{ rows: mk(ordered(E.methods, CONFIRMATORY)) }, { title: 'Other brains', rows: mk(ordered(E.descriptive, DESCRIPTIVE)) }].filter((g) => g.rows.length) });
    line.textContent = frac ? `The normal brain escaped ${E.native.escapes} of ${k} looms on seeds 1101–1103${E.band ? `; simulation noise (5–95% over all ${fmt.n(E.band.n)} sets of three of its ${E.band.seeds} seeds): ${f(blo)} to ${f(bhi)}` : ''}.` : `Normal brain: ${f(nat)}.`;
  };
  render();
  return s;
}

// ------------------------------------------------------------------ E3: what walking recruits (description)
function e3Section(S) {
  const E = S.E3, n = E.native, s = section('e3', T.e3H);
  s.append(p(T.e3Intro), key([['k-dot', 'one shuffled draw'], ['k-nat', `normal brain (${fmt.pc(n.share)})`], ...(n.band ? [['k-band', 'normal brain, simulation noise']] : [])]));
  const mk = (obj, keys) => keys.map((k) => {
    const v = obj[k].share, c = condInfo(k), single = v.length === 1;
    return { key: k, label: c.label, color: c.color, values: v, single, result: single ? fmt.pc(v[0]) : `median ${fmt.pc(q(v, 0.5))} · 5–95% ${fmt.pc(q(v, 0.05))}–${fmt.pc(q(v, 0.95))}` };
  });
  const box = h('div');
  s.append(box);
  stripChart(box, { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], axisLabel: T.e3Axis, fmt: (x) => fmt.pc(x, 1), tickFmt: (t) => fmt.pc(t), native: { x: n.share, lo: n.band?.lo, hi: n.band?.hi },
    groups: [{ rows: mk(E.methods, ordered(E.methods, CONFIRMATORY)) }, { title: 'Other brains', rows: mk(E.descriptive, ordered(E.descriptive, DESCRIPTIVE)) }].filter((g) => g.rows.length) });
  if (n.band) s.append(p(esc(T.e3Band(n.band.how, fmt.pc(n.band.lo, 1), fmt.pc(n.band.hi, 1))), 'hint'));
  if (n.by_stim) s.append(p(`Normal brain by input: ${Object.entries(n.by_stim).map(([k, v]) => `${esc(STIM[k]?.short || k)} ${fmt.pc(v)}`).join(', ')}.`, 'hint'));
  if (n.zero_denominator?.length) s.append(p(esc(`No increase at all outside the driven neurons for ${n.zero_denominator.join(', ')}; counted as share 0.`), 'note'));
  const sp = n.suppression_hz;
  if (sp && sp.U + sp.outside > 0) s.append(p(T.e3Supp(fmt.pc(sp.U / (sp.U + sp.outside)), fmt.pc(sp.outside / (sp.U + sp.outside))), 'hint'));
  return s;
}

// ------------------------------------------------------------------ provenance
function provSection(S) {
  const pr = S.protocol, mf = S.manifest, g = S.generated || {}, lc = S.legacy, E1 = S.E1 || {};
  const sha = (x) => (x && typeof x === 'object' ? Object.entries(x).map(([f, v]) => `${f} ${String(v).slice(0, 16)}…`).join('; ') : x);
  const cov = S.coverage ? Object.entries(S.coverage).map(([k, v]) => `${k.replace('_', ' ')} ${v.complete_graphs}/${v.expected_graphs} graphs`).join(', ') + (S.descriptive_incomplete ? ' (incomplete)' : '') : null;
  const items = [['Generated by', g.script], ['Created', g.at ?? mf.created], ['Finalized', mf.finalized], ['Statistic', E1.statistic], ['Holm', E1.holm], ['Plan sha256', sha(pr.plan_sha256 ?? mf.plan_sha256)],
    ['Panel sha256', pr.panel_sha256], ['Seeds (score)', (pr.seeds || []).join(', ')],
    ['Seeds (noise band)', pr.band_seeds?.length ? `${pr.band_seeds[0]}–${pr.band_seeds[pr.band_seeds.length - 1]} (${pr.band_seeds.length})` : null], ['Draws per shuffle', pr.B],
    ['Minimum response', pr.delta_hz != null ? `${pr.delta_hz} Hz` : null], ['Map scale', pr.maps?.xmax != null ? `signed log, ±${pr.maps.xmax} Hz` : null],
    ['Git commit', mf.commit ?? mf.git_commit], ['Descriptive runs', cov], ['Unreadable result lines', S.torn_lines || null]].filter(([, v]) => v != null && v !== '');
  const s = section('prov', T.provH);
  s.classList.add('prov');
  s.append(h('dl', {}, items.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')));
  if (lc) {
    const of = (d, n) => (d != null && n ? `${fmt.pc(d / n, 2)} of ${fmt.n(n)} rewired connections` : null);
    s.append(h('h3', {}, T.legacyH), p(T.legacy(fmt.n(lc.rewire), of(lc.rewire, lc.rewired.rewire), fmt.n(lc.rewirerecip), of(lc.rewirerecip, lc.rewired.rewirerecip), lc.seed)));
    const src = T.legacySrc(lc.source, lc.note);
    if (src) s.append(p(esc(src), 'note'));
  }
  return s;
}

// ------------------------------------------------------------------ boot
async function boot() {
  const app = document.getElementById('app');
  let S;
  try { S = pageModel(await getJSON(`${DIR}summary.json`)); } catch (e) {
    app.replaceChildren(h('h1', {}, T.title), p(T.lead, 'lead'), p(esc(T.loadFail('summary.json', e.message)), 'warn'));
    return;
  }
  app.replaceChildren(h('h1', {}, T.title), p(T.lead, 'lead'));
  if (S.generated?.fixture) app.append(p(T.fixture, 'fixture'));
  if (S.E1) app.append(headSection(S));
  app.append(h('section', { class: 'card caveats', 'aria-labelledby': 'cav-h' }, `<h2 id="cav-h" style="margin-top:0">${T.caveatsH}</h2><ul>${T.caveats.concat(S.legacy ? [T.legacyCaveat(fmt.n(S.legacy.rewire), fmt.n(S.legacy.rewirerecip))] : []).map((c) => `<li>${c}</li>`).join('')}</ul>`));
  app.append(testedSection(S));
  if (S.E1) app.append(nativeSection(S), e1Section(S));
  if (S.E2) app.append(e2Section(S));
  if (S.E3) app.append(e3Section(S));
  const maps = section('maps', T.mapsH);
  app.append(maps);
  mapsSection(maps, { DIR, S });
  const cl = section('e4', T.e4H);
  app.append(cl);
  closedLoopSection(cl, DIR);
  app.append(provSection(S));
}
boot();
