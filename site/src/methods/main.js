// methods.html: renders methods.json (scripts/16_export_methods.py) plus the real-brain summaries.
// Computes nothing about a method: it formats, tabulates and replays what the exporter recorded.

import { COND, LABEL_COLORS, num } from '../nulls/charts.js';
import { T } from './text.js';
import { ToyGraph, MARK, SUPER_COLORS, SIGN_EDGE, svgEl } from './graph.js';
import { chainPanel, oneShotPanel, replay } from './player.js';

const DATA = { methods: 'data/methods/methods.json', surrogates: 'data/nulls/surrogates.json', summary: 'data/nulls/summary.json' };
const ORDER = Object.keys(COND).filter((k) => k !== 'native');
const FAMILIES = ['original', 'weights', 'wiring'];
const WIRING = new Set(['rewire', 'rewirerecip']);

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const h = (tag, attrs = {}, html = '') => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  if (html) n.innerHTML = html;
  return n;
};
const pc = (x, d = 1) => (x == null || !Number.isFinite(x) ? '–' : `${(100 * x).toFixed(d)}%`);
const k = (x) => (x == null ? '–' : num(x));
const f1 = (x) => (x == null || !Number.isFinite(x) ? '–' : x.toFixed(1));
const famOf = (m) => m.family ?? (COND[m.id]?.family ?? 'original');

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

/** categorical colours: the site's 12 label colours, then golden-angle hues */
const cat = (i) => (i < LABEL_COLORS.length ? LABEL_COLORS[i] : `hsl(${(i * 137.5) % 360} 70% 62%)`);

// ------------------------------------------------------------------ claim vs measurement (matrix + checklist)
function fmtErr(err) {
  if (!err || err.median == null) return '–';
  const v = err.median;
  if (err.unit === 'fraction') return pc(v, 1);
  const s = Number.isInteger(v) ? String(v) : v.toFixed(Math.abs(v) < 1 ? 2 : 1);
  return err.unit === 'synapses' ? `${s} syn` : s;
}
export function judge(c) {
  if (!c || c.claim === 'na') return { kind: 'na', ok: true, short: '', long: T.claimWord.na };
  const { passed, total } = c;
  const changed = c.changed ?? (total - passed);
  if (c.claim === 'exact') {
    return { kind: 'exact', ok: passed === total, short: `${passed === total ? '✓' : '⚠'} ${passed}/${total}`, long: T.verdict.exact(passed, total) };
  }
  if (c.claim === 'unconstrained' || c.claim === 'destroyed') {
    const demo = c.demonstrated ?? changed > 0;
    if (!demo) return { kind: 'undemo', ok: true, short: `○ ${changed}/${total}`, long: T.verdict.undemonstrated(total) };
    return { kind: 'unc', ok: true, short: `≠ ${changed}/${total}`, long: T.verdict.unconstrained(changed, total) };
  }
  if (c.claim === 'approx') return { kind: 'approx', ok: true, short: `≈ ${fmtErr(c.err)}`, long: T.verdict.approx(fmtErr(c.err), passed, total) };
  return { kind: 'na', ok: true, short: esc(c.claim), long: esc(c.claim) };
}

// ------------------------------------------------------------------ boot
async function boot() {
  const app = document.getElementById('app');
  const [rm, rs, rsum] = await Promise.allSettled([getJSON(DATA.methods), getJSON(DATA.surrogates), getJSON(DATA.summary)]);
  if (rm.status !== 'fulfilled') {
    app.innerHTML = `<h1>${T.title}</h1><p class="lead">${T.lead()}</p><p class="warn">${esc(T.loadFail('data/methods/methods.json', rm.reason?.message || rm.reason))}</p>`;
    return;
  }
  const M = rm.value;
  const real = {
    'surrogates.json': rs.status === 'fulfilled' ? rs.value : null,
    'summary.json': rsum.status === 'fulfilled' ? rsum.value : null,
    errors: { 'surrogates.json': rs.reason?.message, 'summary.json': rsum.reason?.message },
  };
  const methods = ORDER.map((id) => M.methods.find((m) => m.id === id)).filter(Boolean)
    .concat(M.methods.filter((m) => !ORDER.includes(m.id)));
  const nDraws = M.generated?.n_draws ?? methods[0]?.checks?.[0]?.total ?? 200;
  app.replaceChildren();
  app.append(h('h1', {}, T.title), h('p', { class: 'lead' }, T.lead(M.toy?.nodes?.length)));
  if (/fixture/i.test(M.generated?.script || '')) app.append(h('p', { class: 'warn status' }, T.fixtureWarn));
  app.append(toySection(M.toy));
  app.append(movesSection(M, methods));
  app.append(methodsSection(M, methods, real, nDraws));
  app.append(matrixSection(M, methods, nDraws));
  app.append(distSection(M.exhaustive));
  app.append(drawsSection(M.dose));
  app.append(caveatsSection(M.caveats));
  if (M.generated) app.append(h('p', { class: 'hint prov' }, T.provenance(M.generated)));
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

// ------------------------------------------------------------------ 2. toy brain
function legendHTML(toy) {
  const scs = toy.superclasses || ['sensory', 'central', 'motor'];
  return `<div class="legend">${scs.map((s, i) => `<span><i style="background:${SUPER_COLORS[i]};border-radius:50%"></i>${esc(T.legend[s] || s)}</span>`).join('')}
    <span>${T.legend.exc}</span><span>${T.legend.inh}</span>
    <span><svg width="34" height="10" aria-hidden="true"><line x1="1" x2="33" y1="5" y2="5" stroke="${SIGN_EDGE[0]}" stroke-width="2.4" stroke-dasharray="5 4"/></svg> ${T.legend.sub}</span>
    <span>${T.legend.auto}</span></div>`;
}

function toySection(toy) {
  const sec = h('section', { id: 'toy', 'aria-labelledby': 'toy-h' });
  const nEdges = toy.edges.length, nEff = toy.edges.filter((e) => e.effective).length;
  const sides = new Set(toy.nodes.map((n) => n.side));
  const perSide = sides.size === 2 && toy.nodes.length % 2 === 0 ? toy.nodes.length / 2 : null;
  sec.append(h('h2', { id: 'toy-h' }, T.toyH), h('p', {}, T.toyIntro({ nNodes: toy.nodes.length, perSide, nEdges, nEff, nSub: nEdges - nEff,
    types: toy.types || [], superclasses: toy.superclasses || [] })));
  const card = h('div', { class: 'card toycard' });
  const graph = new ToyGraph(toy, { labels: 'all', title: 'The native toy connectome' });
  const pills = h('div', { class: 'pills', role: 'group', 'aria-label': 'Highlight' });
  const desc = h('p', { class: 'hint', 'aria-live': 'polite' });
  const modeLegend = h('div', { class: 'legend modelegend' });
  const strataKey = { super: 'super', type: 'type', motif: 'motif' };
  const groupsTied = (() => {
    const g = new Map();
    toy.edges.forEach((e) => {
      if (!e.effective || e.autapse || e.strata?.super == null || e.strata.super < 0) return;
      const key = `${e.strata.super}:${e.w}`;
      if (!g.has(key)) g.set(key, []);
      g.get(key).push(e.id);
    });
    return [...g.entries()].filter(([, v]) => v.length > 1);
  })();
  const maxFF = Math.max(1, ...toy.edges.map((e) => e.ff || 0));
  const modes = {
    none: () => { graph.setFocus(null); graph.setColor(null); graph.setLabelFn(null); modeLegend.innerHTML = ''; },
    mutual: () => {
      const set = new Set(toy.edges.filter((e) => e.recip).map((e) => e.id));
      graph.setLabelFn(null); graph.setFocus(set); graph.setColor((e) => (set.has(e) ? MARK.hl : null));
      modeLegend.innerHTML = `<span><i style="background:${MARK.hl}"></i>${set.size} edges flagged reciprocal</span>`;
    },
    triangles: () => {
      const set = new Set(toy.edges.filter((e) => e.ff > 0).map((e) => e.id));
      graph.setFocus(set);
      graph.setColor((e) => (set.has(e) ? `hsl(48 95% ${40 + 35 * (toy.edges[e].ff / maxFF)}%)` : null));
      graph.setLabelFn((e) => (toy.edges[e].effective ? String(toy.edges[e].ff ?? 0) : null));
      modeLegend.innerHTML = `<span>label = closures per edge (max ${maxFF})</span>`;
    },
    tied: () => {
      const col = new Map(), set = new Set();
      groupsTied.forEach(([, ids], i) => ids.forEach((e) => { col.set(e, cat(i)); set.add(e); }));
      graph.setLabelFn(null); graph.setFocus(set); graph.setColor((e) => col.get(e) || null);
      modeLegend.innerHTML = groupsTied.map(([key, ids], i) => {
        const [s, w] = key.split(':');
        return `<span><i style="background:${cat(i)}"></i>w = ${w}, ${esc(toy.strata_labels?.super?.[s] ?? s)} (${ids.length})</span>`;
      }).join('');
    },
  };
  for (const key of Object.keys(strataKey)) {
    modes[key] = () => {
      const labels = toy.strata_labels?.[key] || [];
      const used = [...new Set(toy.edges.map((e) => e.strata?.[key]).filter((s) => s != null && s >= 0))].sort((a, b) => a - b);
      graph.setLabelFn(null); graph.setFocus(null);
      graph.setColor((e) => { const s = toy.edges[e].strata?.[key]; return s == null || s < 0 ? '#3a4254' : cat(used.indexOf(s)); });
      modeLegend.innerHTML = used.map((s, i) => `<span><i style="background:${cat(i)}"></i>${esc(labels[s] ?? `stratum ${s}`)}</span>`).join('')
        + `<span><i style="background:#3a4254"></i>${T.legend.frozen}</span>`;
    };
  }
  const btns = Object.keys(T.toyModes).filter((m) => modes[m]).map((m) => {
    const b = h('button', { type: 'button', class: 'pill', 'aria-pressed': String(m === 'none') });
    b.textContent = T.toyModes[m][0];
    b.addEventListener('click', () => {
      btns.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      modes[m]();
      desc.textContent = T.toyModes[m][1];
    });
    pills.append(b);
    return b;
  });
  desc.textContent = T.toyModes.none[1];
  const left = h('div', { class: 'gbox' });
  left.append(graph.svg);
  card.append(pills, left, desc, modeLegend);
  card.insertAdjacentHTML('beforeend', legendHTML(toy));
  card.append(h('p', { class: 'hint' }, T.toyCensus(toy.census, f1)));
  const feats = h('ul', { class: 'feats' }, T.toyFeatures.map((t) => `<li>${t}</li>`).join(''));
  const grid = h('div', { class: 'toygrid' });
  grid.append(card, h('div', {}, '<h3>What each feature is for</h3>'));
  grid.lastChild.append(feats);
  sec.append(grid);
  return sec;
}

// ------------------------------------------------------------------ 3. three kinds of move
function miniGraph(toy, title) {
  const g = new ToyGraph(toy, { labels: 'marked', title });
  g.svg.classList.add('mini');
  return g;
}
function movePanel(step, html, graph) {
  const fig = h('figure', { class: 'movestep' });
  fig.append(graph.svg);
  fig.append(h('figcaption', {}, `<span class="num">${step}</span> ${html}`));
  return fig;
}
function movesSection(M, methods) {
  const toy = M.toy;
  const sec = h('section', { id: 'moves', 'aria-labelledby': 'moves-h' });
  sec.append(h('h2', { id: 'moves-h' }, T.movesH), h('p', {}, T.movesIntro));
  const byId = Object.fromEntries(methods.map((m) => [m.id, m]));
  const nm = (i) => toy.nodes[i].name;

  // (a) one shot: one stratum of a histogram draw
  {
    const card = h('div', { class: 'card move' });
    const C = T.moves.oneshot;
    card.append(h('h3', {}, `${C.title} <span class="tag">${C.tag}</span>`));
    const m = byId.histogram || methods.find((x) => x.kind === 'oneshot');
    const dr = m?.draws?.[0];
    const row = h('div', { class: 'movegrid' });
    if (dr) {
      const key = m.strata && m.strata !== 'none' ? m.strata : 'super';
      const counts = new Map();
      toy.edges.forEach((e, i) => { const s = e.strata?.[key]; if (s != null && s >= 0 && dr.w[i] !== e.w) counts.set(s, (counts.get(s) || 0) + 1); });
      const best = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0];
      const all = toy.edges.filter((e) => e.strata?.[key] === best).map((e) => e.id);
      // show the left-hemisphere part of the stratum (readable at this size); the pool is the whole stratum
      const side = (i) => toy.nodes[i].side;
      const left = all.filter((e) => side(toy.edges[e].src) === 'L' && side(toy.edges[e].dst) === 'L');
      const ids = left.length >= 3 ? left : all;
      const nodes = [...new Set(ids.flatMap((e) => [toy.edges[e].src, toy.edges[e].dst]))];
      const g1 = miniGraph(toy, 'one stratum, native weights'), g2 = miniGraph(toy, 'weights pooled'), g3 = miniGraph(toy, 'weights dealt back');
      for (const g of [g1, g2, g3]) { g.setFocus(new Set(ids)); g.zoomTo(nodes); }
      g1.setMarks(ids.map((e) => [e, { cls: 'hl' }]));
      g2.setMarks(ids.map((e) => [e, { cls: 'hl' }])); g2.setLabelFn((e) => (ids.includes(e) ? '?' : null));
      g3.set(dr.w); g3.setMarks(ids.filter((e) => dr.w[e] !== toy.edges[e].w).map((e) => [e, { cls: 'swap' }]).concat(ids.filter((e) => dr.w[e] === toy.edges[e].w).map((e) => [e, { cls: 'hl' }])));
      const pooled = all.map((e) => toy.edges[e].w).sort((a, b) => b - a);
      row.append(movePanel(1, `${C.steps[0]} <i>${esc(toy.strata_labels?.[key]?.[best] ?? '')}</i>`, g1),
        movePanel(2, `${C.steps[1]} <span class="note">${C.pooled(pooled)}${ids.length < all.length ? ` ${C.partial}` : ''}</span>`, g2),
        movePanel(3, `${C.steps[2]} <span class="note">(${m.id}, seed ${dr.seed})</span>`, g3));
    } else row.append(h('p', { class: 'hint' }, T.moves.missing));
    card.append(row, h('p', { class: 'note' }, C.foot));
    sec.append(card);
  }
  // (b) alternating cycle: first accepted move of a cycle chain (prefer a 4-cycle, strength6 first)
  {
    const card = h('div', { class: 'card move' });
    const C = T.moves.cycle;
    card.append(h('h3', {}, `${C.title} <span class="tag">${C.tag}</span>`));
    const row = h('div', { class: 'movegrid' });
    const cands = ['strength6', 'typepair', 'motif', 'strength'].map((id) => byId[id]).filter((m) => m?.trace);
    let pick = null;
    for (const want4 of [true, false]) {
      for (const m of cands) {
        const i = m.trace.steps.findIndex((s) => s.outcome === 'moved' && s.cycle && (!want4 || s.cycle.length === 4));
        if (i >= 0) { pick = { m, i }; break; }
      }
      if (pick) break;
    }
    if (pick) {
      const { m, i } = pick;
      const st = m.trace.steps[i], states = replay(toy, m.trace);
      const ids = st.cycle.map((c) => c.edge), d = st.cycle[0].delta;
      const nodes = [...new Set(ids.flatMap((e) => [toy.edges[e].src, toy.edges[e].dst]))];
      const g1 = miniGraph(toy, 'alternating cycle'), g2 = miniGraph(toy, 'plus and minus delta'), g3 = miniGraph(toy, 'after the move');
      for (const g of [g1, g2, g3]) { g.set(states[i].w); g.setFocus(new Set(ids)); g.zoomTo(nodes); }
      g1.setMarks(ids.map((e, j) => [e, { cls: 'hl', badge: String(j + 1) }]));
      g2.setMarks(st.cycle.map((c) => [c.edge, { cls: Math.sign(c.delta) === Math.sign(d) ? 'plus' : 'minus', badge: Math.sign(c.delta) === Math.sign(d) ? '+δ' : '−δ' }]));
      g3.set(states[i + 1].w);
      g3.setMarks(st.cycle.map((c) => [c.edge, { cls: c.delta > 0 ? 'plus' : 'minus', badge: c.delta > 0 ? `+${c.delta}` : String(c.delta) }]));
      const walk = ids.map((e, j) => (j % 2 === 0 ? `${nm(toy.edges[e].src)}→${nm(toy.edges[e].dst)}` : `←${nm(toy.edges[e].src)}`)).join(' ');
      row.append(movePanel(1, `${C.steps[0]} <span class="note">${esc(walk)}</span>`, g1),
        movePanel(2, C.steps[1], g2),
        movePanel(3, `${C.steps[2]} <span class="note">${st.range ? C.range(st.range[0], st.range[1], d > 0 ? `+${d}` : d) : ''} (${m.id})</span>`, g3));
    } else row.append(h('p', { class: 'hint' }, T.moves.missing));
    card.append(row, h('p', { class: 'note' }, C.foot));
    sec.append(card);
  }
  // (c) target swap: first accepted swap of rewire (or rewirerecip)
  {
    const card = h('div', { class: 'card move' });
    const C = T.moves.swap;
    card.append(h('h3', {}, `${C.title} <span class="tag">${C.tag}</span>`));
    const row = h('div', { class: 'movegrid' });
    const m = [byId.rewire, byId.rewirerecip].find((x) => x?.trace?.steps?.some((s) => s.outcome === 'swapped'));
    if (m) {
      const i = m.trace.steps.findIndex((s) => s.outcome === 'swapped');
      const st = m.trace.steps[i], states = replay(toy, m.trace);
      const [e1, e2] = st.edges;
      const nodes = [toy.edges[e1].src, toy.edges[e2].src, ...st.old_dst, ...st.new_dst];
      const g1 = miniGraph(toy, 'two equal-weight edges'), g2 = miniGraph(toy, 'proposed new targets'), g3 = miniGraph(toy, 'after the swap');
      for (const g of [g1, g2, g3]) { g.set(states[i].w, states[i].dst); g.setFocus(new Set([e1, e2])); g.zoomTo(nodes); }
      const mk = [[e1, { cls: 'swap', badge: 'a→b' }], [e2, { cls: 'swap', badge: 'c→d' }]];
      g1.setMarks(mk);
      g2.setMarks(mk);
      g2.ghosts([{ from: toy.edges[e1].src, to: st.new_dst[0] }, { from: toy.edges[e2].src, to: st.new_dst[1] }]);
      g3.set(states[i + 1].w, states[i + 1].dst);
      g3.setMarks([[e1, { cls: 'swap', badge: 'a→d' }], [e2, { cls: 'swap', badge: 'c→b' }]]);
      const s1 = `${nm(toy.edges[e1].src)}→${nm(st.old_dst[0])}`, s2 = `${nm(toy.edges[e2].src)}→${nm(st.old_dst[1])}`;
      row.append(movePanel(1, `${C.steps[0]} <span class="note">${esc(s1)} and ${esc(s2)}, weight ${toy.edges[e1].w}</span>`, g1),
        movePanel(2, C.steps[1], g2),
        movePanel(3, `${C.steps[2]} <span class="note">(${m.id})</span>`, g3));
    } else row.append(h('p', { class: 'hint' }, T.moves.missing));
    card.append(row, h('p', { class: 'note' }, C.foot));
    sec.append(card);
  }
  return sec;
}

// ------------------------------------------------------------------ 4. method cards
function nativeOf(inv, toy) {
  const eff = toy.edges.filter((e) => e.effective);
  const c = toy.census || {};
  switch (inv) {
    case 'support_eff': return `${eff.length} edges`;
    case 'multiset_global': return `${eff.length} weights`;
    case 'total_mass': return `${toy.edges.reduce((a, e) => a + e.w, 0)} syn (w≥3)`;
    case 'block_total': case 'multiset_stratum': return `${toy.strata_labels?.super?.length ?? '?'} strata`;
    case 'typepair_total': return `${toy.strata_labels?.type?.length ?? '?'} pairs`;
    case 'motif_class_total': return `${toy.strata_labels?.motif?.length ?? '?'} classes`;
    case 'mutual_dyads': return k(c.mutual_dyads);
    case 'ff_triangles': return k(c.ff_triangles);
    case 'recip_weight_means': return `${f1(c.mean_w_reciprocal)} / ${f1(c.mean_w_nonreciprocal)}`;
    case 'subthreshold_fixed': return `${toy.edges.length - eff.length} edges`;
    case 'frozen_fixed': return `${toy.edges.filter((e) => e.autapse).length} autapse`;
    default: return `${toy.nodes.length} neurons`;
  }
}

function checklist(m, invs, toy, nDraws) {
  const rows = (m.checks || []).filter((c) => c.claim !== 'na').map((c) => {
    const j = judge(c), inv = invs[c.inv] || { label: c.inv };
    const mark = j.ok ? (j.kind === 'undemo' ? '○' : '✓') : '⚠';
    return `<tr class="${j.ok ? '' : 'bad'}"><td><span title="${esc(inv.help || '')}">${esc(inv.label)}</span></td>
      <td>${esc(T.claimWord[c.claim] || c.claim)}</td><td class="nat">${esc(c.native ?? nativeOf(c.inv, toy))}</td>
      <td>${esc(j.long)}${j.ok ? '' : ` · <b>${T.verdict.disagree}</b>`}${c.toy_note ? `<span class="note cn">${esc(c.toy_note)}</span>` : ''}${c.note ? `<span class="note cn">${esc(c.note)}</span>` : ''}</td>
      <td class="mk" aria-label="${j.ok ? 'agrees with claim' : T.verdict.disagree}">${mark}</td></tr>`;
  }).join('');
  return `<h4>${T.card.checklistH(nDraws)}</h4><div class="tablewrap"><table class="chk"><tr><th>property</th><th>claim</th><th class="nat">native</th><th>measured</th><th><span class="vh">agrees</span></th></tr>${rows}</table></div>`;
}

function censusTable(m) {
  const cen = m.census || {};
  const keys = ['mutual_dyads', 'mutual_dyads_distinct', 'ff_triangles', 'ff_triangles_distinct', 'mean_w_reciprocal', 'mean_w_nonreciprocal', 'effective_edges', 'edges_changed_frac'];
  const fmt = (key, v) => (v == null ? '–' : key === 'edges_changed_frac' ? pc(v, 0) : key.startsWith('mean') ? f1(v) : (Number.isInteger(v) ? k(v) : f1(v)));
  const rows = keys.filter((key) => cen[key]).map((key) => {
    const x = cen[key];
    return `<tr><td>${T.census[key]}</td><td>${key === 'edges_changed_frac' ? '–' : fmt(key, x.native)}</td><td>${fmt(key, x.mean)} [${fmt(key, x.min)}–${fmt(key, x.max)}]</td></tr>`;
  }).join('');
  if (!rows) return '';
  const col = m.collisions ? `<p class="note">${esc(T.card.collisions(m.collisions))}</p>` : '';
  const dm = m.demos && Object.keys(m.demos).length
    ? `<p class="note">${T.card.demos}: ${Object.entries(m.demos).map(([a, b]) => `${esc(a.replace(/_/g, ' '))} ${esc(typeof b === 'number' && !Number.isInteger(b) ? b.toFixed(2) : b)}`).join(' · ')}</p>` : '';
  return `<h4>${T.card.censusH}</h4><div class="tablewrap"><table><tr>${T.card.censusCols.map((c) => `<th>${c}</th>`).join('')}</tr>${rows}</table></div><p class="note">${T.card.censusNote}</p>${col}${dm}`;
}

function realPanel(m, real) {
  const R = T.real;
  const file = m.real?.file || (famOf(m) === 'original' ? 'summary.json' : 'surrogates.json');
  const key = m.real?.key || m.id;
  const data = real[file];
  const omit = new Set(Array.isArray(m.real?.omit) ? m.real.omit
    : WIRING.has(m.id) ? ['type_pair_total_max_rel_err', 'motif_class_block_total_max_rel_err'] : []);
  const sm = real['summary.json'], sg = real['surrogates.json'];
  const size = T.card.realSize(k(sm?.neurons), k(sm?.edges), k(sg?.census?.native?.effective_edges));
  const head = `<h4>${T.card.realH}</h4><p class="note">${size} ${T.card.realFile(esc(file), esc(key))}</p>`;
  if (!data) return `${head}<p class="warn">${esc(T.loadFail(file, real.errors[file] || 'missing'))}</p>`;
  const rows = [];
  if (file === 'surrogates.json') {
    const c = data.conditions?.[key];
    if (!c) return `${head}<p class="warn">${esc(T.loadFail(`${file} → ${key}`, 'no such condition'))}</p>`;
    const v = c.invariants || {};
    rows.push([R.effective_edges, `${k(v.effective_edges_native)} → ${k(v.effective_edges_null)}`]);
    rows.push([R.out_strength, `${pc(v.out_strength_rel_err_p50)} · ${pc(v.out_strength_rel_err_p90)}`]);
    rows.push([R.in_strength, `${pc(v.in_strength_rel_err_p50)} · ${pc(v.in_strength_rel_err_p90)}`]);
    rows.push([R.reweighted, `${pc(v.edges_weight_changed_frac)} / ${pc(v.edges_rewired_frac)}`]);
    rows.push([R.superclass_block, pc(v.superclass_block_total_max_rel_err, 2)]);
    if (!omit.has('type_pair_total_max_rel_err')) rows.push([R.type_pair, pc(v.type_pair_total_max_rel_err, 2)]);
    if (!omit.has('motif_class_block_total_max_rel_err')) rows.push([R.motif_class, pc(v.motif_class_block_total_max_rel_err, 2)]);
    const nat = data.census?.native, cn = data.census?.[key];
    if (nat && cn) {
      rows.push([R.mutual_dyads, `${k(nat.mutual_dyads)} → ${k(cn.mutual_dyads)}`]);
      rows.push([R.ff_triangles, `${k(nat.ff_triangles)} → ${k(cn.ff_triangles)}`]);
      rows.push([R.mean_w, `${f1(nat.mean_w_reciprocal)} / ${f1(nat.mean_w_nonreciprocal)} → ${f1(cn.mean_w_reciprocal)} / ${f1(cn.mean_w_nonreciprocal)}`]);
    }
    if (c.sigma != null) rows.push([R.sigma, `${c.sigma.toFixed(3)} (${k(c.homologue_pairs)} left/right type pairs)`]);
    if (c.moves) rows.push([R.moves, Object.entries(c.moves).map(([a, b]) => `${esc(a)} ${k(b)}`).join(', ')]);
  } else {
    const x = data[key];
    if (!x) return `${head}<p class="warn">${esc(T.loadFail(`${file} → ${key}`, 'no such key'))}</p>`;
    const v = x.invariants || {};
    const n0 = (y) => (y == null ? '–' : k(y));
    rows.push([R.min_weight, n0(v.min_weight)]);
    rows.push([R.lower_bound_ok, v.lower_bound_ok == null ? '–' : v.lower_bound_ok ? 'yes' : 'no']);
    rows.push([R.frozen_changed, n0(v.frozen_changed)]);
    rows.push([R.out_sign, n0(v.out_strength_by_sign_max_err)], [R.in_sign, n0(v.in_strength_by_sign_max_err)]);
    rows.push([R.out_stratum, n0(v.out_strength_by_stratum_max_err)], [R.in_stratum, n0(v.in_strength_by_stratum_max_err)]);
    rows.push([R.block_budget, n0(v.block_budget_max_err)]);
    rows.push([R.edges_changed, pc(x.edges_changed_frac)], [R.l1_rel, pc(x.l1_rel)]);
    rows.push([R.log_corr, x.log_weight_corr == null ? '–' : x.log_weight_corr.toFixed(2)]);
  }
  const tbl = `<div class="tablewrap"><table class="real">${rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join('')}</table></div>`;
  const foot = file === 'summary.json' ? `<p class="note">${R.summaryNote}</p>` : (omit.size ? `<p class="note">${T.card.realArtefact}</p>` : '');
  return head + tbl + foot;
}

function methodCard(m, M, real, nDraws, invs) {
  const c = COND[m.id] || { label: m.id, color: '#888' };
  const txt = T.methods[m.id] || {};
  const sec = h('section', { class: 'card mcard', id: `m-${m.id}`, 'aria-labelledby': `h-${m.id}` });
  const code = (m.code || []).map((r) => `<code>${esc(r.file)}:${esc(r.line)}</code>`).join(' · ');
  sec.append(h('header', { class: 'mhead' }, `<h3 id="h-${m.id}" tabindex="-1"><i class="chip" style="background:${c.color}"></i>${esc(c.label)} <code class="mid">${esc(m.id)}</code></h3>
    <span class="tag">${esc(T.families[famOf(m)] || famOf(m))}</span>
    <span class="fn"><code>${esc(m.fn)}</code>${code ? ` · ${code}` : ''}</span>`));
  sec.append(h('p', { class: 'rule' }, esc(txt.rule || COND[m.id]?.help || '')));
  const meta = [T.card.scope[m.scope], m.strata ? T.card.strata[m.strata] : null, m.lower != null && m.kind === 'chain' && !WIRING.has(m.id) ? T.card.lower(m.lower) : null,
    m.params?.sweeps ? `${m.params.sweeps} sweeps per draw` : null].filter(Boolean);
  sec.append(h('p', { class: 'note meta' }, meta.map(esc).join(' · ')));
  const lists = h('div', { class: 'lists' });
  for (const key of ['exact', 'approx', 'unconstrained']) {
    const items = txt[key] || [];
    if (!items.length) continue;
    lists.append(h('div', { class: `lst ${key}` }, `<h4>${T.listH[key]}</h4><ul>${items.map((x) => `<li>${x}</li>`).join('')}</ul>`));
  }
  sec.append(lists);
  const note = typeof txt.note === 'function' ? txt.note(m.params) : txt.note;
  if (note) sec.append(h('p', { class: 'note' }, note));
  const grid = h('div', { class: 'mgrid' });
  const panel = m.trace && m.trace.steps?.length ? chainPanel(m, M.toy, c.color) : oneShotPanel(m, M.toy);
  const side = h('div', { class: 'side' });
  side.innerHTML = checklist(m, invs, M.toy, nDraws) + censusTable(m) + `<div class="realbox">${realPanel(m, real)}</div>`;
  grid.append(panel, side);
  sec.append(grid);
  return sec;
}

function methodsSection(M, methods, real, nDraws) {
  const sec = h('section', { id: 'methods', 'aria-labelledby': 'methods-h' });
  sec.append(h('h2', { id: 'methods-h' }, T.methodsH), h('p', {}, T.methodsIntro));
  const nav = h('nav', { class: 'mindex', 'aria-label': 'Methods on this page' });
  for (const fam of FAMILIES) {
    const ms = methods.filter((m) => famOf(m) === fam);
    if (!ms.length) continue;
    nav.append(h('div', { class: 'grp' }, `<span class="glabel">${esc(T.families[fam].replace(/ \(.*\)$/, ''))}</span>${ms.map((m) =>
      `<a href="#m-${m.id}"><i class="chip" style="background:${COND[m.id]?.color || '#888'}"></i>${esc(COND[m.id]?.short || m.id)}</a>`).join('')}`));
  }
  nav.append(h('div', { class: 'grp' }, '<a href="#matrix">Matrix ↓</a>'));
  sec.append(nav);
  const invs = Object.fromEntries((M.invariants || []).map((x) => [x.id, x]));
  for (const fam of FAMILIES) {
    const ms = methods.filter((m) => famOf(m) === fam);
    if (!ms.length) continue;
    sec.append(h('h3', { class: 'famh' }, esc(T.families[fam])));
    for (const m of ms) sec.append(methodCard(m, M, real, nDraws, invs));
  }
  return sec;
}

// ------------------------------------------------------------------ 5. matrix
function matrixSection(M, methods, nDraws) {
  const sec = h('section', { id: 'matrix', 'aria-labelledby': 'matrix-h' });
  sec.append(h('h2', { id: 'matrix-h' }, T.matrixH), h('p', {}, T.matrixIntro(nDraws)));
  sec.append(h('div', { class: 'legend' }, T.matrixKey(nDraws).map(([a, b]) => `<span><b class="mk">${a}</b> ${b}</span>`).join('')));
  const invs = M.invariants || [];
  const head = `<tr><th scope="col" class="corner">method</th>${invs.map((x) => `<th scope="col" class="vert" title="${esc(x.help || x.label)}"><span>${esc(T.invShort[x.id] || x.label)}</span></th>`).join('')}</tr>`;
  const body = methods.map((m) => {
    const c = COND[m.id] || {};
    const byInv = Object.fromEntries((m.checks || []).map((x) => [x.inv, x]));
    const cells = invs.map((inv) => {
      const ch = byInv[inv.id];
      if (!ch) return '<td class="cell none">–</td>';
      const j = judge(ch);
      const tip = `${inv.label}: claimed ${T.claimWord[ch.claim] || ch.claim}; ${j.long}${j.ok ? '' : ` (${T.verdict.disagree})`}`;
      if (j.kind === 'na') return `<td class="cell na" title="${esc(tip)}"><span class="vh">${T.claimWord.na}</span></td>`;
      return `<td class="cell ${j.kind}${j.ok ? '' : ' bad'}" title="${esc(tip)}">${esc(j.short)}${j.ok ? '' : `<span class="vh"> ${T.verdict.disagree}</span>`}</td>`;
    }).join('');
    return `<tr data-go="m-${m.id}"><th scope="row"><a href="#m-${m.id}"><i class="chip" style="background:${c.color || '#888'}"></i>${esc(c.short || m.id)}</a></th>${cells}</tr>`;
  }).join('');
  const wrap = h('div', { class: 'tbl matrix' }, `<table>${head}${body}</table>`);
  wrap.addEventListener('click', (ev) => {
    if (ev.target.closest('a')) return;
    const tr = ev.target.closest('tr[data-go]');
    if (!tr) return;
    const id = tr.dataset.go;
    history.replaceState(null, '', `#${id}`);
    document.getElementById(id)?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    document.getElementById(`h-${id.slice(2)}`)?.focus({ preventScroll: true });
  });
  sec.append(wrap);
  return sec;
}

// ------------------------------------------------------------------ 6. distributions
function barChart({ counts, expected, uniform, labels, color, title }) {
  const W = 520, H = 250, m = { l: 50, r: 10, t: 14, b: 70 };
  const kk = counts.length;
  const vmax = Math.max(...counts, ...(expected || []), uniform || 0) * 1.12 || 1;
  const bw = (W - m.l - m.r) / kk;
  const Y = (v) => H - m.b - (v / vmax) * (H - m.t - m.b);
  let s = `<svg viewBox="0 0 ${W} ${H}" class="bars" role="img" aria-label="${esc(title)}">`;
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const v = Math.round((vmax / ticks) * i);
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2c3446"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toLocaleString()}</text>`;
  }
  counts.forEach((c, i) => {
    const x = m.l + i * bw;
    if (expected) {
      s += `<rect x="${x + bw * 0.12}" y="${Y(expected[i])}" width="${bw * 0.36}" height="${Y(0) - Y(expected[i])}" fill="none" stroke="#b4bdcf" stroke-width="1.5" stroke-dasharray="3 2"><title>expected ${expected[i].toFixed(1)}</title></rect>`;
      s += `<rect x="${x + bw * 0.52}" y="${Y(c)}" width="${bw * 0.36}" height="${Y(0) - Y(c)}" fill="${color}"><title>${esc(labels[i])}: ${c}</title></rect>`;
    } else {
      s += `<rect x="${x + bw * 0.18}" y="${Y(c)}" width="${bw * 0.64}" height="${Y(0) - Y(c)}" fill="${color}"><title>${esc(labels[i])}: ${c}</title></rect>`;
    }
    const lx = x + bw / 2, ly = H - m.b + 12;
    s += `<text x="${lx}" y="${ly}" text-anchor="end" transform="rotate(-38 ${lx} ${ly})" class="sl">${esc(labels[i])}</text>`;
  });
  if (uniform) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(uniform)}" y2="${Y(uniform)}" stroke="#eef1f7" stroke-width="1.5" stroke-dasharray="6 4"/><text x="${W - m.r}" y="${Y(uniform) - 5}" text-anchor="end">${T.dist.uniform}</text>`;
  s += `<text x="12" y="${(m.t + H - m.b) / 2}" transform="rotate(-90 12 ${(m.t + H - m.b) / 2})" text-anchor="middle">${T.dist.axis}</text></svg>`;
  return s;
}
function distSection(X) {
  const sec = h('section', { id: 'dist', 'aria-labelledby': 'dist-h' });
  sec.append(h('h2', { id: 'dist-h' }, T.distH), h('p', {}, T.distIntro));
  if (!X) { sec.append(h('p', { class: 'hint' }, T.moves.missing)); return sec; }
  sec.append(h('p', {}, `${X.note ? `<b>${esc(X.note)}</b> ` : ''}${T.distTests}`));
  const grid = h('div', { class: 'distgrid' });
  const lab = (st) => (Array.isArray(st) ? st.join('·') : String(st));
  for (const key of ['toy_block', 'table_2x3', 'table_2x3_hyper']) {
    const x = X[key];
    if (!x || !x.counts) continue;
    const hyper = key === 'table_2x3_hyper';
    const total = x.counts.reduce((a, b) => a + b, 0);
    const card = h('figure', { class: 'card distcard' });
    const color = key === 'toy_block' ? COND.typepair.color : COND.strength.color === 'var(--str)' ? '#ffb347' : COND.strength.color;
    card.innerHTML = barChart({ counts: x.counts, expected: hyper ? x.expected : null, uniform: hyper ? null : total / x.counts.length,
      labels: (x.states || x.counts.map((_, i) => i + 1)).map(lab), color, title: key });
    const gate = x.gate === false ? ` <span class="tag">${T.dist.gateNote}</span>` : '';
    const runs = x.runs ? ` <span class="note">(${esc(x.runs)})</span>` : '';
    const test = x.test ? `<br><span class="note">${esc(x.test)}</span>` : '';
    card.append(h('figcaption', {}, `${T.dist[key](x)}${runs}${gate}<br><span class="note">${x.chi2 != null ? T.dist.chi(x.chi2, x.df, x.crit_999) : ''}</span>${test}`));
    grid.append(card);
  }
  sec.append(grid);
  if (X.hexagon) sec.append(h('p', {}, `${T.dist.hexagon(X.hexagon)}${X.hexagon.gate === false ? ` <span class="tag">${T.dist.gateNote}</span>` : ''}${X.hexagon.test ? `<br><span class="note">${esc(X.hexagon.test)}</span>` : ''}`));
  return sec;
}

// ------------------------------------------------------------------ 7. how draws are used
function hubSVG() {
  const W = 560, H = 190, nN = 5;
  const sv = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'hub', role: 'img', 'aria-label': T.hub.aria });
  const node = (x, y, label, fill) => {
    svgEl('circle', { cx: x, cy: y, r: 22, fill, stroke: '#0b0e14', 'stroke-width': 2 }, sv);
    svgEl('text', { x, y: y + 4, 'text-anchor': 'middle', class: 'hl' }, sv).textContent = label;
  };
  const arrow = (x1, y1, x2, y2, label) => {
    const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L;
    const a = { x: x1 + ux * 24, y: y1 + uy * 24 }, b = { x: x2 - ux * 26, y: y2 - uy * 26 };
    svgEl('line', { x1: a.x, y1: a.y, x2: b.x - ux * 6, y2: b.y - uy * 6, stroke: '#b4bdcf', 'stroke-width': 2 }, sv);
    svgEl('path', { d: `M${b.x},${b.y}L${b.x - ux * 9 - uy * 5},${b.y - uy * 9 + ux * 5}L${b.x - ux * 9 + uy * 5},${b.y - uy * 9 - ux * 5}Z`, fill: '#b4bdcf' }, sv);
    if (label) svgEl('text', { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 8, 'text-anchor': 'middle' }, sv).textContent = label;
  };
  node(50, H / 2, T.hub.native, '#eef1f7');
  node(230, H / 2, T.hub.hub, '#ffb347');
  arrow(50, H / 2, 230, H / 2, T.hub.run);
  for (let i = 0; i < nN; i++) {
    const y = 24 + (i * (H - 48)) / (nN - 1);
    const label = i === nN - 1 ? 'null B' : T.hub.draw(i + 1);
    arrow(230, H / 2, 470, y, null);
    svgEl('rect', { x: 470, y: y - 13, width: 74, height: 26, rx: 6, fill: '#1a2030', stroke: '#2c3446' }, sv);
    svgEl('text', { x: 507, y: y + 4, 'text-anchor': 'middle' }, sv).textContent = i === nN - 2 ? '…' : label;
  }
  return sv;
}
function drawsSection(dose) {
  const sec = h('section', { id: 'draws', 'aria-labelledby': 'draws-h' });
  sec.append(h('h2', { id: 'draws-h' }, T.drawsH));
  const card = h('div', { class: 'card' });
  card.append(hubSVG());
  for (const p of T.drawsText) card.append(h('p', {}, p));
  if (dose) card.append(h('p', { class: 'note' }, T.dose(dose)));
  sec.append(card);
  return sec;
}

// ------------------------------------------------------------------ 8. caveats (from the exporter)
/** exporter evidence: scalars inline; flat sub-objects on one line; nested objects and record lists as lists */
const isFlat = (x) => x == null || typeof x !== 'object' || (Array.isArray(x) && x.every((y) => y == null || typeof y !== 'object'));
const evKey = (a) => esc(a.replace(/_/g, ' '));
function evidenceBody(ev, depth = 0) {
  if (ev == null) return '–';
  if (typeof ev !== 'object') return esc(typeof ev === 'number' && !Number.isInteger(ev) ? +ev.toFixed(4) : ev);
  if (Array.isArray(ev)) {
    if (ev.every(isFlat)) return ev.map((x) => (Array.isArray(x) ? `[${x.map(esc).join(', ')}]` : evidenceBody(x, depth + 1))).join(', ');
    return `<ul>${ev.map((x) => `<li>${evidenceBody(x, depth + 1)}</li>`).join('')}</ul>`;
  }
  const entries = Object.entries(ev);
  if (depth > 0 && entries.every(([, b]) => isFlat(b))) return entries.map(([a, b]) => `${evKey(a)}: ${evidenceBody(b, depth + 1)}`).join('; ');
  return `<ul>${entries.map(([a, b]) => `<li>${evKey(a)}: ${evidenceBody(b, depth + 1)}</li>`).join('')}</ul>`;
}
function evidenceHTML(ev) {
  if (ev == null || ev === '') return '';
  if (typeof ev !== 'object') return ` <span class="note">(${esc(ev)})</span>`;
  return `<details class="ev"><summary>${T.evidence}</summary><div class="note">${evidenceBody(ev)}</div></details>`;
}
function caveatsSection(list) {
  const sec = h('section', { id: 'caveats', 'aria-labelledby': 'caveats-h' });
  sec.append(h('h2', { id: 'caveats-h' }, T.caveatsH));
  if (!Array.isArray(list) || !list.length) { sec.append(h('p', { class: 'hint' }, T.caveatsNone)); return sec; }
  sec.append(h('p', {}, T.caveatsIntro));
  sec.append(h('ul', { class: 'caveats' }, list.map((c) => `<li id="cav-${esc(c.id)}">${esc(c.text)}${evidenceHTML(c.evidence)}</li>`).join('')));
  return sec;
}

boot().catch((e) => {
  console.error(e);
  const app = document.getElementById('app');
  if (app) app.insertAdjacentHTML('beforeend', `<p class="warn">Page error: ${esc(e.message)}</p>`);
});
