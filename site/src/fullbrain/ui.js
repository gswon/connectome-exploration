// Small DOM and SVG helpers for fullbrain.html: escaping, one shared tooltip, resize redraws, bar shapes.

export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const $ = (s, root = document) => root.querySelector(s);
export function h(tag, attrs = {}, html = '') {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  if (html) n.innerHTML = html;
  return n;
}
export const finite = (a) => (a || []).filter(Number.isFinite);
export function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i;
  return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}
export const sortNum = (a) => finite(a).slice().sort((x, y) => x - y);
export const median = (a) => quantile(sortNum(a), 0.5);

/** clean axis ticks over [a, b] */
export function niceTicks(a, b, n = 5) {
  if (!(b > a)) return [a];
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(a / step) * step; t <= b + step * 1e-9; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : +t.toPrecision(12));
  return out;
}
export const tickLabel = (t) => (Math.abs(t) >= 1000 ? `${t / 1000}K` : String(+t.toFixed(3)));

// ---------------------------------------------------------------- tooltip (one per page)
let tipEl = null;
/** rows: [[value text, label text, colour or null]]; text only (rendered with textContent) */
export function showTip(rows, x, y) {
  if (!tipEl) { tipEl = h('div', { class: 'fb-tip', role: 'status' }); document.body.append(tipEl); }
  tipEl.replaceChildren(...rows.map(([v, l, c]) => {
    const r = h('div', { class: 'r' });
    if (c) { const k = h('i'); k.style.background = c; r.append(k); }
    const b = h('b'); b.textContent = v; r.append(b);
    if (l) { const s = h('span'); s.textContent = l; r.append(s); }
    return r;
  }));
  tipEl.hidden = false;
  const w = tipEl.offsetWidth, hh = tipEl.offsetHeight;
  const left = Math.min(innerWidth - w - 8, Math.max(8, x + 14)), top = y + hh + 20 > innerHeight ? y - hh - 12 : y + 14;
  tipEl.style.left = `${left}px`; tipEl.style.top = `${top}px`;
}
export const hideTip = () => { if (tipEl) tipEl.hidden = true; };
/** tooltip position for keyboard focus: just below the element */
export const focusPoint = (el) => { const r = el.getBoundingClientRect(); return [r.left + 8, r.bottom - 6]; };

// ---------------------------------------------------------------- redraw on width change
const watchers = new Map();
const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver((es) => {
  for (const e of es) { const w = Math.round(e.contentRect.width), f = watchers.get(e.target); if (f && w !== f.w) { f.w = w; f.draw(w); } }
}) : null;
/** call draw(width) now and whenever el's width changes */
export function onWidth(el, draw) {
  const w = Math.round(el.clientWidth);
  watchers.set(el, { w, draw });
  draw(w);
  ro?.observe(el);
}

// ---------------------------------------------------------------- shapes
/** horizontal bar from x0 (baseline, square) to x1 (data end, 4px round), top y, height hh */
export function barPath(x0, x1, y, hh, r = 4) {
  const w = Math.abs(x1 - x0);
  if (w < 0.5) return `M${x0},${y}h0.5v${hh}h-0.5z`;
  const rr = Math.min(r, w, hh / 2), d = x1 >= x0 ? 1 : -1;
  return `M${x0},${y}H${x1 - d * rr}Q${x1},${y} ${x1},${y + rr}V${y + hh - rr}Q${x1},${y + hh} ${x1 - d * rr},${y + hh}H${x0}Z`;
}

// ---------------------------------------------------------------- diverging colours (RGB triples)
// EVOKED: change in firing (fires more = orange --e #ff9f40, fires less = blue --i #5aa9ff); DIFF: draw
// minus normal (higher = green --gain #3ddc97, lower = purple #c084fc). On the map surface #05070c both
// pairs pass the CVD check (worst ΔE 25.8 and 20.5) and the normal-vision floor (dataviz validate_palette.js).
// MID is the neutral midpoint the scales start from.
export const PAL = { EVOKED: { up: [255, 159, 64], down: [90, 169, 255] }, DIFF: { up: [61, 220, 151], down: [192, 132, 252] }, MID: [42, 49, 66] };
export const mixRGB = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
