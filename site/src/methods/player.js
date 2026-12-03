// Graph panels for the method cards: a step player over a recorded trace (chain methods) and a dose slider
// over exported draws (one-shot methods). Both only replay what methods.json recorded.

import { T } from './text.js';
import { ToyGraph, StrengthStrip, numberLine, wait, fmtW, reducedMotion } from './graph.js';

const h = (tag, attrs = {}, html = '') => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  if (html) n.innerHTML = html;
  return n;
};
const button = (label, cls = '') => { const b = h('button', { type: 'button', class: cls }); b.textContent = label; return b; };
const sgn = (d) => (d > 0 ? `+${d}` : `${d}`);
const ACCEPTED = new Set(['moved', 'swapped']);

/** state after each step, replayed from native: states[i] = after i steps */
export function replay(toy, trace) {
  let w = toy.edges.map((e) => e.w), dst = toy.edges.map((e) => e.dst);
  const states = [{ w, dst }];
  for (const s of trace.steps) {
    if (s.outcome === 'moved' && s.cycle) { w = w.slice(); for (const c of s.cycle) w[c.edge] += c.delta; }
    if (s.outcome === 'swapped' && s.edges) { dst = dst.slice(); s.edges.forEach((e, j) => { dst[e] = s.new_dst[j]; }); }
    states.push({ w, dst });
  }
  return states;
}

function changedEdges(m, toy) {
  const set = new Set();
  const flags = m.changed_in_draws ?? m.movable;   // movable: pre-v2 name
  if (Array.isArray(flags)) flags.forEach((f, e) => { if (!f) set.add(e); });
  return set;   // edges that never changed (drawn grey)
}

function strips(graph, m, toy) {
  const st = toy.strength || {};
  const out = [];
  const wrap = h('div', { class: 'strips' });
  const add = (thr, key, title, note) => {
    if (!st[`in_${key}`]) return;
    const s = new StrengthStrip(graph, { thr, title, nativeIn: st[`in_${key}`], nativeOut: st[`out_${key}`] });
    const box = h('div', { class: 'stripbox' });
    box.append(h('div', { class: 'striph' }, `<b>${title}</b> <span class="note">${note}</span>`), s.svg);
    wrap.append(box);
    out.push(s);
  };
  if (m.scope === 'w3') {
    add(3, 'raw', T.ui.strip.raw, T.ui.stripNote.fixed);
    add(toy.min_effective ?? 6, 'eff', T.ui.strip.eff, T.ui.stripNote.drift);
  } else if (m.kind === 'chain') {
    add(toy.min_effective ?? 6, 'eff', T.ui.strip.eff, T.ui.stripNote.fixed);
  }
  return { wrap, list: out };
}

// ------------------------------------------------------------------------------------------ chain player
export function chainPanel(m, toy, color) {
  const graph = new ToyGraph(toy, { labels: 'all', title: `Toy connectome under ${m.id}` });
  graph.setMuted(changedEdges(m, toy));
  const trace = m.trace;
  const steps = trace.steps;
  const n = steps.length;
  const states = replay(toy, trace);
  const S = strips(graph, m, toy);
  const origRender = graph.render.bind(graph);
  graph.render = () => { origRender(); S.list.forEach((s) => s.update()); };
  graph.render();

  const root = h('div', { class: 'panel' });
  const gbox = h('div', { class: 'gbox' });
  gbox.append(graph.svg);
  const ctl = h('div', { class: 'row ctl' });
  const bPlay = button(T.ui.play, 'primary'), bStep = button(T.ui.step), bNext = button(T.ui.next), bReset = button(T.ui.reset);
  ctl.append(bPlay, bStep, bNext, bReset);
  const bar = h('div', { class: 'tracebar', 'aria-hidden': 'true' });
  const cells = steps.map((s, i) => {
    const c = h('span', { class: `tc ${ACCEPTED.has(s.outcome) ? 'acc' : 'rej'}`, title: `${i + 1}: ${s.outcome}` });
    if (ACCEPTED.has(s.outcome)) c.style.background = color;
    c.addEventListener('click', () => jump(i));
    bar.append(c);
    return c;
  });
  const accN = steps.filter((s) => ACCEPTED.has(s.outcome)).length;
  const cap = h('p', { class: 'hint tracecap' }, T.ui.traceLabel(trace.n_proposals ?? n, accN)
    + (m.coverage?.proposals != null && m.coverage?.valid != null ? `<br>${T.ui.coverage(m.coverage)}` : ''));
  const info = h('div', { class: 'stepinfo' });
  const nl = h('div', { class: 'nlbox' });
  const live = h('p', { class: 'live', 'aria-live': 'polite' }, T.ui.atNative);
  info.append(nl, live);

  // draws (full independent runs)
  const draws = m.draws || [];
  const drawRow = h('div', { class: 'row' });
  let di = -1;
  const bDraw = button(T.ui.reshuffleFirst);
  if (draws.length) drawRow.append(bDraw);

  root.append(gbox, ctl, bar, cap, info, S.wrap, drawRow);
  const galleryHook = { onShow: async () => {} };
  const gallery = rejectionGallery(m, toy, graph, { hook: galleryHook, live, nl });
  if (gallery) root.append(gallery);
  root.append(h('p', { class: 'note' }, T.card.graphNote));

  let i = 0, playing = false, busy = false, dirty = false, token = null, current = Promise.resolve();
  const say = (txt) => { live.textContent = txt; };
  const updateBar = () => cells.forEach((c, j) => c.classList.toggle('cur', j === i - 1));
  const setPlayLabel = () => { bPlay.textContent = playing ? T.ui.pause : T.ui.play; bPlay.setAttribute('aria-pressed', String(playing)); };

  function ensureAt(k) {
    if (!dirty) return;
    graph.clearMarks();
    graph.set(states[k].w, states[k].dst);
    dirty = false;
  }
  function doReset() {
    i = 0; dirty = false; nl.innerHTML = '';
    graph.clearMarks(); graph.reset(); updateBar(); say(T.ui.atNative);
  }
  function run(fn) {
    if (busy) return current;
    busy = true; token = { cancelled: false };
    const tk = token;
    current = (async () => { try { await fn(tk); } finally { busy = false; } })();
    return current;
  }
  function stop() { playing = false; setPlayLabel(); if (token) { token.cancelled = true; token.onCancel?.(); } }
  /** finish (fast-forward) whatever is animating, then resolve */
  async function interrupt() { stop(); await current; }

  const name = (e) => graph.name(e);
  async function animateStep(k, tk, fast) {
    const s = steps[k];
    const head = `${T.ui.stepOf(k + 1, n)}: `;
    graph.clearMarks();
    if (trace.kind === 'cycle' && s.outcome === 'moved') {
      await cycleMove(s, states[k].w, states[k + 1].w, head, tk, fast);
    } else if (trace.kind === 'swap' && s.outcome === 'swapped') {
      const [e1, e2] = s.edges;
      const src = (e) => toy.edges[e].src, nm = (i_) => graph.nodeName(i_);
      const before = [name(e1), name(e2)];
      const after = [`${nm(src(e1))}→${nm(s.new_dst[0])}`, `${nm(src(e2))}→${nm(s.new_dst[1])}`];
      say(`${head}${T.outcomes.swapped(`${before[0]} ⇒ ${after[0]}`, `${before[1]} ⇒ ${after[1]}`)} Both keep their weight (${fmtW(graph.w[e1])}${graph.w[e1] !== graph.w[e2] ? ` / ${fmtW(graph.w[e2])}` : ''}).${
        s.collision?.length ? ` ${T.ui.collisionStep(s.collision.join(', '))}` : ''}`);
      graph.setMarks([[e1, { cls: 'swap', badge: '1' }], [e2, { cls: 'swap', badge: '2' }]]);
      nl.innerHTML = '';
      await wait(fast ? 0 : 350, tk); if (tk.cancelled) return;
      graph.ghosts([{ from: src(e1), to: s.new_dst[0] }, { from: src(e2), to: s.new_dst[1] }]);
      await wait(fast ? 0 : 500, tk); if (tk.cancelled) return;
      graph.clearGhosts();
      await graph.tweenTo(states[k + 1].w, states[k + 1].dst, fast ? 300 : 850, tk);
    } else {
      // rejected proposal: nothing changes. Show what the exporter recorded about it, if anything.
      nl.innerHTML = '';
      if (s.cycle) graph.setMarks(s.cycle.map((c, j) => [c.edge, { cls: 'rej', badge: j % 2 ? '−δ' : '+δ' }]));
      if (s.cycle && s.range) nl.innerHTML = numberLine(s.range[0], s.range[1], s.outcome === 'delta_zero' ? 0 : null);
      if (trace.kind === 'swap' && s.edges) {
        const [e1, e2] = s.edges, src = (e) => toy.edges[e].src;
        graph.setMarks([[e1, { cls: 'rej' }], [e2, { cls: 'rej' }]]);
        graph.ghosts([{ from: src(e1), to: graph.dst[e2], cls: 'rej', cross: true }, { from: src(e2), to: graph.dst[e1], cls: 'rej', cross: true }]);
      }
      graph.flash();
      const why = s.reason ? T.reasons[s.reason]?.toLowerCase() : '';
      const msg = trace.kind === 'swap' ? T.outcomes.rejected(why) : (T.outcomes[s.outcome] || (() => s.outcome))(s.k ?? 2);
      say(`${head}${msg}`);
      await wait(fast ? 120 : 500, tk);
    }
  }

  async function cycleMove(s, w0, w1, head, tk, fast) {
    const d = s.delta ?? s.cycle[0].delta, lo = s.range?.[0], hi = s.range?.[1];
    const ch = s.cycle.map((c) => `${name(c.edge)} ${w0[c.edge]}→${w1[c.edge]}`).join(', ');
    say(`${head}${T.outcomes.moved(s.k ?? s.cycle.length / 2, lo ?? '?', hi ?? '?', sgn(d))} ${ch}.`);
    for (const c of s.cycle) {
      const same = Math.sign(c.delta) === Math.sign(d);
      graph.addMark(c.edge, { cls: same ? 'plus' : 'minus', badge: same ? '+δ' : '−δ' });
      await wait(fast ? 0 : 200, tk); if (tk.cancelled) return;
    }
    nl.innerHTML = lo != null ? numberLine(lo, hi, d) : '';
    await wait(fast ? 0 : 450, tk); if (tk.cancelled) return;
    graph.setMarks(s.cycle.map((c) => [c.edge, { cls: c.delta > 0 ? 'plus' : 'minus', badge: sgn(c.delta) }]));
    await graph.tweenTo(w1, null, fast ? 250 : 650, tk);
  }

  async function stepOnce(tk, fast = false) {
    if (i >= n) { say(T.ui.atEnd); return false; }
    ensureAt(i);
    const k = i;
    await animateStep(k, tk, fast);
    if (tk.cancelled) graph.set(states[k + 1].w, states[k + 1].dst);   // fast-forward to the step's end state
    i = k + 1; updateBar();
    return true;
  }
  async function jump(k) {
    await interrupt();
    i = k; dirty = true; ensureAt(k);
    run((tk) => stepOnce(tk));
  }

  bStep.addEventListener('click', async () => { await interrupt(); run((tk) => stepOnce(tk)); });
  bNext.addEventListener('click', async () => {
    await interrupt();
    run(async (tk) => {
      ensureAt(i);
      let skipped = 0;
      while (i < n && !ACCEPTED.has(steps[i].outcome)) { i++; skipped++; }
      if (i >= n) { updateBar(); say(T.ui.atEnd); return; }
      graph.clearMarks();
      graph.set(states[i].w, states[i].dst);
      const p = stepOnce(tk);
      if (skipped) live.textContent = `(${skipped} rejected proposal${skipped === 1 ? '' : 's'} skipped.) ${live.textContent}`;
      await p;
    });
  });
  bReset.addEventListener('click', async () => { await interrupt(); doReset(); });
  bPlay.addEventListener('click', async () => {
    if (playing) { stop(); return; }
    await interrupt();
    if (i >= n) doReset();
    playing = true; setPlayLabel();
    run(async (tk) => {
      while (playing && i < n && !tk.cancelled) {
        const acc = ACCEPTED.has(steps[i].outcome);
        await stepOnce(tk, !acc);
        if (!playing || tk.cancelled) break;
        await wait(acc ? 900 : 120, tk);
      }
      if (i >= n) say(`${live.textContent} ${T.ui.atEnd}`);
      if (token === tk) { playing = false; setPlayLabel(); }
    });
  });
  bDraw.addEventListener('click', async () => {
    await interrupt();
    run(async (tk) => {
      di = (di + 1) % draws.length;
      const dr = draws[di];
      graph.clearMarks(); nl.innerHTML = '';
      const wiring = !!dr.dst;
      const nChanged = graph.native.w.reduce((a, w0, e) => a + ((wiring ? dr.dst[e] !== graph.native.dst[e] : dr.w[e] !== w0) ? 1 : 0), 0);
      let msg = T.ui.drawShown(di, dr.seed, nChanged, graph.E, wiring ? 'point somewhere other than in' : 'differ from');
      if (dr.stats?.collisions) msg += T.ui.collisions(dr.stats.collisions);
      say(msg);
      bDraw.textContent = T.ui.reshuffle((di + 1) % draws.length, draws.length, draws[(di + 1) % draws.length].seed);
      dirty = true;
      await graph.tweenTo(dr.w || graph.native.w, dr.dst || graph.native.dst, 700, tk);
      if (tk.cancelled) graph.set(dr.w || graph.native.w, dr.dst || graph.native.dst);
    });
  });
  galleryHook.onShow = async () => { await interrupt(); dirty = true; nl.innerHTML = ''; };
  // a longer cycle recorded from native by the coverage run (the trace itself may hold only 4-cycles)
  const ex = m.coverage?.example_long;
  if (ex?.cycle) {
    const b = button(T.ui.longCycle(ex.cycle.length));
    drawRow.append(b);
    b.addEventListener('click', async () => {
      await interrupt();
      run(async (tk) => {
        graph.clearMarks();
        graph.reset();
        dirty = true;
        const w1 = graph.native.w.slice();
        for (const c of ex.cycle) w1[c.edge] += c.delta;
        await cycleMove(ex, graph.native.w, w1, T.ui.longCycleHead, tk, false);
        if (tk.cancelled) graph.set(w1);
      });
    });
  }
  return root;
}

// ------------------------------------------------------------------------------------------ rejection gallery
function rejectionGallery(m, toy, graph, { hook, live, nl }) {
  const rej = m.rejections || [];
  if (!rej.length) return null;
  const box = h('div', { class: 'gallery' });
  box.append(h('div', { class: 'striph' }, `<b>${T.ui.rejectedH}</b>`));
  const row = h('div', { class: 'row' });
  for (const r of rej) {
    const b = button(T.reasons[r.reason] || r.reason, 'small');
    if (r.stage) b.append(h('small', {}, ` · ${T.ui.stage[r.stage] || r.stage}`));
    b.addEventListener('click', async () => {
      await hook.onShow();
      graph.clearMarks();
      graph.reset();
      const src = (e) => toy.edges[e].src;
      if (r.cycle || r.edges.length > 2) {
        const cyc = r.cycle || r.edges.map((e, j) => ({ edge: e, sign: j % 2 ? -1 : 1 }));
        graph.setMarks(cyc.map((c) => [c.edge, { cls: 'rej', badge: (c.sign ?? Math.sign(c.delta ?? 1)) > 0 ? '+δ' : '−δ' }]));
        nl.innerHTML = r.range ? numberLine(r.range[0], r.range[1], 0) : '';
      } else {
        const [e1, e2] = r.edges;
        const to = r.new_dst || [graph.dst[e2], graph.dst[e1]];
        graph.setMarks([[e1, { cls: 'rej', badge: '1' }], [e2, { cls: 'rej', badge: '2' }]]);
        graph.ghosts([{ from: src(e1), to: to[0], cls: 'rej', cross: true }, { from: src(e2), to: to[1], cls: 'rej', cross: true }]);
      }
      graph.flash();
      live.textContent = `${T.reasons[r.reason] || r.reason}${r.stage ? ` (${T.ui.stage[r.stage] || r.stage})` : ''}: ${r.text}`;
    });
    row.append(b);
  }
  box.append(row, h('p', { class: 'note' }, T.ui.rejectedNote));
  return box;
}

// ------------------------------------------------------------------------------------------ one-shot panel
export function oneShotPanel(m, toy) {
  const graph = new ToyGraph(toy, { labels: 'all', title: `Toy connectome under ${m.id}` });
  graph.setMuted(changedEdges(m, toy));
  const draws = m.draws || [];
  const S = strips(graph, m, toy);
  const origRender = graph.render.bind(graph);
  graph.render = () => { origRender(); S.list.forEach((s) => s.update()); };

  const root = h('div', { class: 'panel' });
  const gbox = h('div', { class: 'gbox' });
  gbox.append(graph.svg);
  const id = `alpha-${m.id}`;
  const lab = h('label', { for: id, class: 'alpha' });
  const slider = h('input', { type: 'range', id, min: '0', max: '1', step: '0.01', value: '1' });
  const live = h('p', { class: 'live', 'aria-live': 'polite' });
  const row = h('div', { class: 'row' });
  let di = 0, alpha = 1;
  const native = graph.native.w;
  function show() {
    const dr = draws[di];
    if (!dr) return;
    const w = native.map((w0, e) => (1 - alpha) * w0 + alpha * dr.w[e]);
    graph.set(w);
    lab.textContent = T.ui.alpha(alpha);
    const nChanged = native.reduce((a, w0, e) => a + (Math.abs(w[e] - w0) > 1e-9 ? 1 : 0), 0);
    live.textContent = T.ui.oneshotShown(di, dr.seed, alpha, nChanged, graph.E);
  }
  slider.addEventListener('input', () => { alpha = Number(slider.value); show(); });
  if (draws.length > 1) {
    const b = button(T.ui.reshuffle(1 % draws.length, draws.length, draws[1 % draws.length].seed));
    b.addEventListener('click', async () => {
      di = (di + 1) % draws.length;
      b.textContent = T.ui.reshuffle((di + 1) % draws.length, draws.length, draws[(di + 1) % draws.length].seed);
      if (reducedMotion()) { alpha = 1; slider.value = '1'; show(); return; }
      const t0 = performance.now(), ms = 900;
      const tick = (t) => {
        const u = Math.min(1, (t - t0) / ms);
        alpha = u; slider.value = String(u); show();
        if (u < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    row.append(b);
  } else {
    row.append(h('span', { class: 'tag' }, T.ui.deterministic));
  }
  root.append(gbox, lab, slider, live, row, S.wrap, h('p', { class: 'note' }, T.card.graphNote));
  show();
  return root;
}
