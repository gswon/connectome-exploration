// SVG renderer for the toy connectome: nodes, weighted directed edges, highlights, ghost moves and tweening.
// Pure display: weights and targets are whatever the caller sets (from methods.json); no sampler logic here.

const NS = 'http://www.w3.org/2000/svg';
export function svgEl(tag, attrs = {}, parent = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

export const SUPER_COLORS = ['#7dd3fc', '#d8b4fe', '#fde68a'];   // sensory, central, motor (node fill)
export const SIGN_EDGE = ['#8f9bb3', '#5aa9ff'];                // edge colour by source sign: E, I
export const MARK = { plus: '#3ddc97', minus: '#ff6fb5', swap: '#ffb347', rej: '#ff5d5d', hl: '#ffe066', ghost: '#ffb347' };
const MUTED = '#3a4254';
const BG = '#05070c';

export const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
const ease = (u) => (u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2);
/** Run fn(t) for t in (0, 1] over ms; resolves at the end. Reduced motion: one jump. cancel() → stops early. */
export function animate(ms, fn, token = null) {
  if (reducedMotion() || ms <= 0) { fn(1); return Promise.resolve(); }
  return new Promise((resolve) => {
    const t0 = performance.now();
    const tick = (t) => {
      if (token && token.cancelled) { resolve(); return; }
      const u = Math.min(1, (t - t0) / ms);
      fn(ease(u));
      if (u < 1) requestAnimationFrame(tick); else resolve();
    };
    requestAnimationFrame(tick);
  });
}
export const wait = (ms, token = null) => (reducedMotion() ? Promise.resolve()
  : new Promise((r) => { const id = setTimeout(r, ms); if (token) token.onCancel = () => { clearTimeout(id); r(); }; }));

/** compact weight label: integer when (almost) integral, else one decimal */
export const fmtW = (w) => (Math.abs(w - Math.round(w)) < 0.05 ? String(Math.round(w)) : w.toFixed(1));

export const VB = { w: 600, h: 430 };
const R = 17;

export class ToyGraph {
  /**
   * @param toy    methods.json `toy`
   * @param opts   { labels: 'all'|'marked'|'none', title }
   */
  constructor(toy, { labels = 'all', title = 'Toy connectome' } = {}) {
    this.toy = toy;
    this.E = toy.edges.length;
    this.minEff = toy.min_effective ?? 6;
    this.native = { w: toy.edges.map((e) => e.w), dst: toy.edges.map((e) => e.dst) };
    this.w = this.native.w.slice();
    this.dst = this.native.dst.slice();
    this.labels = labels;
    this.marks = new Map();       // edge -> { cls, badge }
    this.focus = null;            // Set of edges to keep bright (others dimmed)
    this.colorFn = null;          // e -> colour | null
    this.muted = null;            // Set of edges drawn grey
    this.labelFn = null;          // e -> label text override
    this.targetPt = new Array(this.E).fill(null);
    const xs = toy.nodes.map((n) => n.x), ys = toy.nodes.map((n) => n.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const px = 30, pt = 52, pb = 26;   // room above for autapse loops
    this.pos = toy.nodes.map((n) => ({
      x: px + ((n.x - x0) / (x1 - x0 || 1)) * (VB.w - 2 * px),
      y: pt + ((n.y - y0) / (y1 - y0 || 1)) * (VB.h - pt - pb),
    }));
    this.svg = svgEl('svg', { viewBox: `0 0 ${VB.w} ${VB.h}`, class: 'toysvg', role: 'img', 'aria-label': title });
    this.gEdges = svgEl('g', {}, this.svg);
    this.gGhost = svgEl('g', { class: 'ghosts' }, this.svg);
    this.gNodes = svgEl('g', {}, this.svg);
    this.gLabels = svgEl('g', { class: 'wlabels' }, this.svg);
    this.gBadges = svgEl('g', { class: 'badges' }, this.svg);
    const nm = (i) => toy.nodes[i].name;
    this.edgeEls = toy.edges.map((e) => {
      const g = svgEl('g', { class: 'edge' }, this.gEdges);
      const ln = svgEl('path', { class: 'ln' }, g);
      const hd = svgEl('path', { class: 'hd' }, g);
      const tt = svgEl('title', {}, g);
      const lab = svgEl('text', { class: 'wl', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, this.gLabels);
      return { g, ln, hd, tt, lab, name: () => `${nm(e.src)}→${nm(this.dst[e.id] ?? e.dst)}` };
    });
    const signs = toy.signs || ['E', 'I'], scs = toy.superclasses || [];
    toy.nodes.forEach((n, i) => {
      const p = this.pos[i];
      const g = svgEl('g', { class: 'node' }, this.gNodes);
      const fill = SUPER_COLORS[n.superclass % SUPER_COLORS.length];
      if (signs[n.sign] === 'I') svgEl('path', { d: `M${p.x},${p.y - R - 3}L${p.x + R + 3},${p.y}L${p.x},${p.y + R + 3}L${p.x - R - 3},${p.y}Z`, fill, stroke: BG, 'stroke-width': 2 }, g);
      else svgEl('circle', { cx: p.x, cy: p.y, r: R, fill, stroke: BG, 'stroke-width': 2 }, g);
      svgEl('text', { x: p.x, y: p.y, 'text-anchor': 'middle', 'dominant-baseline': 'central', class: 'nl' }, g).textContent = n.name;
      svgEl('title', {}, g).textContent = `${n.name}: type ${toy.types?.[n.type] ?? n.type}, ${scs[n.superclass] ?? ''}, ${signs[n.sign] === 'I' ? 'inhibitory' : 'excitatory'}`;
    });
    this.render();
  }

  name(e) { const n = this.toy.nodes; return `${n[this.toy.edges[e].src].name}→${n[this.dst[e]].name}`; }
  nodeName(i) { return this.toy.nodes[i].name; }

  /** geometry of a directed edge from node s to point t (node index tNode for loops) */
  geom(s, t, isLoop, bendScale = 1) {
    const P = this.pos[s];
    if (isLoop) {
      const a0 = (-125 * Math.PI) / 180, a1 = (-55 * Math.PI) / 180;
      const p0 = { x: P.x + R * Math.cos(a0), y: P.y + R * Math.sin(a0) };
      const tip = { x: P.x + (R + 1) * Math.cos(a1), y: P.y + (R + 1) * Math.sin(a1) };
      const c1 = { x: P.x - 26, y: P.y - R - 34 }, c2 = { x: P.x + 26, y: P.y - R - 34 };
      const u = unit(tip.x - c2.x, tip.y - c2.y);
      return { kind: 'C', p0, c1, c2, tip, u, lab: { x: P.x, y: P.y - R - 26 } };
    }
    const dx = t.x - P.x, dy = t.y - P.y, L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L, ny = dx / L;
    const bend = Math.min(34, 0.15 * L) * bendScale;
    const c = { x: (P.x + t.x) / 2 + nx * bend, y: (P.y + t.y) / 2 + ny * bend };
    const u0 = unit(c.x - P.x, c.y - P.y), u = unit(t.x - c.x, t.y - c.y);
    const p0 = { x: P.x + u0.x * R, y: P.y + u0.y * R };
    const tip = { x: t.x - u.x * (R + 2), y: t.y - u.y * (R + 2) };
    // weight label: the curve point nearest the middle that does not sit on a node
    const at = (q) => ({ x: (1 - q) ** 2 * p0.x + 2 * (1 - q) * q * c.x + q * q * tip.x, y: (1 - q) ** 2 * p0.y + 2 * (1 - q) * q * c.y + q * q * tip.y });
    let lab = at(0.5);
    for (const q of [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74]) {
      const pt = at(q);
      if (this.pos.every((np) => Math.hypot(np.x - pt.x, np.y - pt.y) > R + 9)) { lab = pt; break; }
    }
    return { kind: 'Q', p0, c, tip, u, lab, n: { x: nx, y: ny } };
  }

  pathOf(g, width, inhibitory) {
    const head = Math.max(7, 4 + width * 1.1), hw = Math.max(4.5, width * 0.9 + 2);
    const base = { x: g.tip.x - g.u.x * (inhibitory ? 1.5 : head), y: g.tip.y - g.u.y * (inhibitory ? 1.5 : head) };
    const f = (p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
    const line = g.kind === 'C' ? `M${f(g.p0)}C${f(g.c1)} ${f(g.c2)} ${f(base)}` : `M${f(g.p0)}Q${f(g.c)} ${f(base)}`;
    const px = -g.u.y, py = g.u.x;
    let hd;
    if (inhibitory) {   // flat bar: inhibitory synapse
      const a = { x: g.tip.x + px * (hw + 1), y: g.tip.y + py * (hw + 1) }, b = { x: g.tip.x - px * (hw + 1), y: g.tip.y - py * (hw + 1) };
      const a2 = { x: a.x - g.u.x * 3, y: a.y - g.u.y * 3 }, b2 = { x: b.x - g.u.x * 3, y: b.y - g.u.y * 3 };
      hd = `M${f(a)}L${f(b)}L${f(b2)}L${f(a2)}Z`;
    } else {
      const bh = { x: g.tip.x - g.u.x * head, y: g.tip.y - g.u.y * head };
      hd = `M${f(g.tip)}L${f({ x: bh.x + px * hw, y: bh.y + py * hw })}L${f({ x: bh.x - px * hw, y: bh.y - py * hw })}Z`;
    }
    return { line, hd };
  }

  render() {
    const toy = this.toy, signs = toy.signs || ['E', 'I'];
    // edges drawn on the same (src, dst) pair (a rewire collision) are bent apart so both stay visible
    const seen = new Map();
    for (let e = 0; e < this.E; e++) {
      const ed = toy.edges[e], els = this.edgeEls[e];
      const s = ed.src, d = this.dst[e];
      const loop = s === d && !this.targetPt[e];
      const key = `${s}:${d}`, rank = seen.get(key) || 0;
      seen.set(key, rank + 1);
      const t = this.targetPt[e] || this.pos[d];
      const w = this.w[e];
      const width = Math.max(0.7, 0.8 + 0.22 * w);
      const inh = signs[toy.nodes[s].sign] === 'I';
      const g = this.geom(s, t, loop, 1 + rank * 1.6);
      const { line, hd } = this.pathOf(g, width, inh);
      const mk = this.marks.get(e);
      let color = SIGN_EDGE[inh ? 1 : 0];
      if (this.muted && this.muted.has(e)) color = MUTED;
      if (this.colorFn) { const c = this.colorFn(e); if (c) color = c; }
      if (mk) color = MARK[mk.cls] || color;
      els.ln.setAttribute('d', line);
      els.ln.setAttribute('stroke', color);
      els.ln.setAttribute('stroke-width', width.toFixed(2));
      els.ln.setAttribute('stroke-dasharray', w < this.minEff ? '5 4' : '');
      els.hd.setAttribute('d', hd);
      els.hd.setAttribute('fill', color);
      els.g.classList.toggle('dim', !!(this.focus && !this.focus.has(e) && !mk));
      els.g.classList.toggle('marked', !!mk);
      els.tt.textContent = `${this.name(e)}: ${fmtW(w)} synapses${w < this.minEff ? ' (below 6: inert)' : ''}`;
      const show = this.labels === 'all' || (this.labels === 'marked' && mk) || (this.labelFn && this.labelFn(e) != null);
      const txt = this.labelFn ? this.labelFn(e) : fmtW(w);
      els.lab.textContent = show && txt != null ? txt : '';
      els.lab.setAttribute('x', g.lab.x.toFixed(1));
      els.lab.setAttribute('y', g.lab.y.toFixed(1));
      els.lab.classList.toggle('dim', !!(this.focus && !this.focus.has(e) && !mk));
      els.lab.classList.toggle('marked', !!mk);
      els.geo = g;
    }
    this.renderBadges();
  }

  renderBadges() {
    this.gBadges.replaceChildren();
    for (const [e, mk] of this.marks) {
      if (!mk.badge) continue;
      const g = this.edgeEls[e].geo;
      const off = g.n ? { x: g.n.x * 15, y: g.n.y * 15 } : { x: 0, y: -16 };
      const x = g.lab.x + off.x, y = g.lab.y + off.y;
      const gg = svgEl('g', { class: `badge ${mk.cls}` }, this.gBadges);
      const wd = 8 + 7.2 * String(mk.badge).length;
      svgEl('rect', { x: x - wd / 2, y: y - 9, width: wd, height: 18, rx: 9, fill: MARK[mk.cls] || MARK.hl }, gg);
      svgEl('text', { x, y, 'text-anchor': 'middle', 'dominant-baseline': 'central' }, gg).textContent = mk.badge;
    }
  }

  set(w, dst = null) { this.w = w.slice(); if (dst) this.dst = dst.slice(); this.targetPt.fill(null); this.render(); }
  reset() { this.set(this.native.w, this.native.dst); }
  setMarks(entries) { this.marks = new Map(entries); this.render(); }
  addMark(e, mk) { this.marks.set(e, mk); this.render(); }
  clearMarks() { this.marks.clear(); this.clearGhosts(); this.render(); }
  setFocus(set) { this.focus = set; this.render(); }
  setColor(fn) { this.colorFn = fn; this.render(); }
  setMuted(set) { this.muted = set; this.render(); }
  setLabelFn(fn) { this.labelFn = fn; this.render(); }

  /** Tween weights (and targets, for wiring moves) from the current state to (w2, dst2). */
  async tweenTo(w2, dst2 = null, ms = 700, token = null) {
    const w1 = this.w.slice(), d1 = this.dst.slice();
    const moved = dst2 ? [...Array(this.E).keys()].filter((e) => dst2[e] !== d1[e]) : [];
    await animate(ms, (t) => {
      for (let e = 0; e < this.E; e++) this.w[e] = w1[e] + (w2[e] - w1[e]) * t;
      for (const e of moved) {
        const a = this.pos[d1[e]], b = this.pos[dst2[e]];
        // lift the free end off the line between the two targets so the detach/reattach reads as a move
        const lift = Math.sin(Math.PI * t) * 28;
        this.targetPt[e] = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t - lift };
      }
      this.render();
    }, token);
    this.w = w2.slice();
    if (dst2) this.dst = dst2.slice();
    this.targetPt.fill(null);
    this.render();
  }

  /** dashed proposal edges [{from, to, cls, cross}] (node indices) */
  ghosts(list) {
    this.clearGhosts();
    for (const gh of list) {
      const g = this.geom(gh.from, this.pos[gh.to], gh.from === gh.to, 1.25);
      const { line, hd } = this.pathOf(g, 2.2, false);
      const c = MARK[gh.cls || 'ghost'];
      svgEl('path', { d: line, fill: 'none', stroke: c, 'stroke-width': 2.2, 'stroke-dasharray': '3 4', class: 'gh' }, this.gGhost);
      svgEl('path', { d: hd, fill: c, opacity: 0.8 }, this.gGhost);
      if (gh.cross) {
        const x = g.lab.x, y = g.lab.y;
        svgEl('circle', { cx: x, cy: y, r: 10, fill: BG, stroke: MARK.rej, 'stroke-width': 2 }, this.gGhost);
        svgEl('path', { d: `M${x - 5},${y - 5}L${x + 5},${y + 5}M${x + 5},${y - 5}L${x - 5},${y + 5}`, stroke: MARK.rej, 'stroke-width': 2.5, 'stroke-linecap': 'round' }, this.gGhost);
      }
    }
  }
  clearGhosts() { this.gGhost.replaceChildren(); }

  flash() {
    this.svg.classList.remove('flash');
    void this.svg.getBoundingClientRect();
    this.svg.classList.add('flash');
  }

  /** crop the view to the given nodes (primer diagrams) */
  zoomTo(nodeIds, pad = 46) {
    if (!nodeIds.length) return;
    const ps = nodeIds.map((i) => this.pos[i]);
    let x0 = Math.min(...ps.map((p) => p.x)) - pad, x1 = Math.max(...ps.map((p) => p.x)) + pad;
    let y0 = Math.min(...ps.map((p) => p.y)) - pad - 10, y1 = Math.max(...ps.map((p) => p.y)) + pad;
    const minW = VB.w * 0.42;
    if (x1 - x0 < minW) { const c = (x0 + x1) / 2; x0 = c - minW / 2; x1 = c + minW / 2; }
    const ar = 0.72;   // keep a landscape-ish frame
    if ((y1 - y0) < (x1 - x0) * ar) { const c = (y0 + y1) / 2, h = (x1 - x0) * ar; y0 = c - h / 2; y1 = c + h / 2; }
    this.svg.setAttribute('viewBox', `${x0.toFixed(0)} ${y0.toFixed(0)} ${(x1 - x0).toFixed(0)} ${(y1 - y0).toFixed(0)}`);
  }

  /** per-node in/out totals of the displayed state over edges with w >= thr (display only) */
  strengths(thr) {
    const n = this.toy.nodes.length, inn = new Array(n).fill(0), out = new Array(n).fill(0);
    for (let e = 0; e < this.E; e++) {
      const w = this.w[e];
      if (w >= thr - 1e-9) { out[this.toy.edges[e].src] += w; inn[this.dst[e]] += w; }
    }
    return { inn, out };
  }
}

function unit(x, y) { const L = Math.hypot(x, y) || 1; return { x: x / L, y: y / L }; }

/** Strength strip: per neuron, out bar up and in bar down. Shows that totals stay (or drift). */
export class StrengthStrip {
  constructor(graph, { thr, title, nativeIn, nativeOut }) {
    this.g = graph; this.thr = thr;
    this.nIn = nativeIn; this.nOut = nativeOut;
    const n = graph.toy.nodes.length;
    this.W = 600; this.H = 132; this.mid = 66;
    this.max = Math.max(1, ...nativeIn, ...nativeOut) * 1.25;
    this.svg = svgEl('svg', { viewBox: `0 0 ${this.W} ${this.H}`, class: 'strip', role: 'img', 'aria-label': title });
    const cw = this.W / n;
    svgEl('line', { x1: 0, x2: this.W, y1: this.mid, y2: this.mid, stroke: '#2c3446' }, this.svg);
    this.cols = graph.toy.nodes.map((nd, i) => {
      const x = i * cw + cw / 2;
      const out = svgEl('rect', { x: x - cw * 0.3, width: cw * 0.6, class: 'sb out' }, this.svg);
      const inn = svgEl('rect', { x: x - cw * 0.3, width: cw * 0.6, class: 'sb in' }, this.svg);
      const to = svgEl('text', { x, 'text-anchor': 'middle', class: 'sv' }, this.svg);
      const ti = svgEl('text', { x, 'text-anchor': 'middle', class: 'sv' }, this.svg);
      svgEl('text', { x, y: this.mid + 4, 'text-anchor': 'middle', class: 'sn' }, this.svg).textContent = nd.name;
      return { out, inn, to, ti };
    });
    this.update();
  }
  update() {
    const { inn, out } = this.g.strengths(this.thr);
    const sc = (v) => (v / this.max) * (this.mid - 26);
    const changed = [];
    this.cols.forEach((c, i) => {
      const ho = sc(out[i]), hi = sc(inn[i]);
      c.out.setAttribute('y', this.mid - 9 - ho); c.out.setAttribute('height', Math.max(0, ho));
      c.inn.setAttribute('y', this.mid + 9); c.inn.setAttribute('height', Math.max(0, hi));
      const dOut = Math.abs(out[i] - this.nOut[i]) > 1e-6, dIn = Math.abs(inn[i] - this.nIn[i]) > 1e-6;
      c.out.classList.toggle('chg', dOut); c.inn.classList.toggle('chg', dIn);
      c.to.setAttribute('y', this.mid - 13 - ho); c.to.textContent = out[i] ? fmtW(out[i]) : '';
      c.ti.setAttribute('y', this.mid + 21 + hi); c.ti.textContent = inn[i] ? fmtW(inn[i]) : '';
      c.to.classList.toggle('chg', dOut); c.ti.classList.toggle('chg', dIn);
      const nm = this.g.nodeName(i);
      if (dOut) changed.push(`${nm} out ${fmtW(this.nOut[i])}→${fmtW(out[i])}`);
      if (dIn) changed.push(`${nm} in ${fmtW(this.nIn[i])}→${fmtW(inn[i])}`);
    });
    return changed;
  }
}

/** small number line: feasible δ range, current point 0 and the drawn δ */
export function numberLine(lo, hi, d) {
  const W = 300, H = 50, m = 22;
  const span = Math.max(1, hi - lo);
  const X = (v) => m + ((v - lo) / span) * (W - 2 * m);
  let s = `<svg viewBox="0 0 ${W} ${H}" class="nline" role="img" aria-label="feasible delta from ${lo} to ${hi}, drawn ${d}">`;
  s += `<line x1="${X(lo)}" x2="${X(hi)}" y1="22" y2="22" stroke="#b4bdcf" stroke-width="3" stroke-linecap="round"/>`;
  const step = span > 24 ? Math.ceil(span / 12) : 1;
  for (let v = lo; v <= hi; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="17" y2="27" stroke="#b4bdcf"/>`;
  s += `<text x="${X(lo)}" y="44" text-anchor="middle">${lo}</text><text x="${X(hi)}" y="44" text-anchor="middle">${hi > 0 ? '+' : ''}${hi}</text>`;
  if (lo <= 0 && hi >= 0 && lo !== 0 && hi !== 0) s += `<text x="${X(0)}" y="44" text-anchor="middle">0</text>`;
  s += `<circle cx="${X(0)}" cy="22" r="4" fill="#0b0e14" stroke="#eef1f7" stroke-width="2"/>`;
  if (d != null) s += `<circle cx="${X(d)}" cy="22" r="7" fill="${d >= 0 ? MARK.plus : MARK.minus}"/><text x="${X(d)}" y="9" text-anchor="middle" class="nd">δ = ${d > 0 ? '+' : ''}${d}</text>`;
  return `${s}</svg>`;
}
