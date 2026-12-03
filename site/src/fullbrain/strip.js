// Strip chart: one row per brain on a shared value axis. Dots = draws, white line = normal brain,
// grey band = the normal brain's seed range. Rows are HTML grid rows (label | plot | result) so the
// text stays readable at any width; each plot is an SVG redrawn at its measured pixel width.
import { esc, h, niceTicks, tickLabel, showTip, hideTip, focusPoint, onWidth, sortNum, quantile } from './ui.js';

const DOT = '#8b9bb8', NAT = '#eef1f7', BAND = 'rgba(238,241,247,.11)', GRID = '#2c3446', REF = '#4a5368', SURF = '#131824';
const ROW_H = 44, SINGLE_H = 30, PAD = 6;
const frac = (x) => x - Math.floor(x);

/**
 * el: container. opts:
 *   domain [a, b]; axisLabel; fmt(v) -> text; tickFmt(t) -> axis tick text; valueName ('T');
 *   native { x, lo, hi } (band drawn when lo/hi are numbers); ref { x, label } (optional reference line);
 *   mode 'jitter' (continuous) | 'stack' (discrete values: dots stacked in small grids);
 *   groups [{ title?, rows: [{ key, label, color, sub, values, single, nativeX, band, result, resultClass }] }]
 */
export function stripChart(el, opts) {
  const { groups, domain, axisLabel = '', fmt = (v) => String(v), valueName = '' } = opts;
  const wrap = h('div', { class: 'strip' });
  const rows = [];
  for (const g of groups) {
    if (g.title) wrap.append(h('div', { class: 'sgroup' }, esc(g.title)));
    for (const r of g.rows) {
      const nat = r.nativeX ?? opts.native?.x;
      const s = sortNum(r.values);
      const sum = r.single || s.length === 1 ? `${valueName} = ${fmt(s[0])}`
        : `${s.length} draws, median ${fmt(quantile(s, 0.5))}, 5–95% ${fmt(quantile(s, 0.05))} to ${fmt(quantile(s, 0.95))}`;
      const aria = `${r.label}: ${sum}${nat != null ? `; normal brain ${fmt(nat)}` : ''}. ${r.ariaExtra || ''}`;
      const row = h('div', { class: `srow${r.single ? ' single' : ''}`, tabindex: '0', role: 'group', 'aria-label': aria },
        `<div class="slab">${r.color ? `<i class="chip" style="background:${esc(r.color)}"></i>` : ''}<b>${esc(r.label)}</b>${r.sub ? `<small>${esc(r.sub)}</small>` : ''}</div>`
        + '<svg class="sviz" aria-hidden="true"></svg>'
        + `<div class="sres ${esc(r.resultClass || '')}">${r.result || ''}</div>`);
      wrap.append(row);
      rows.push({ r, row, svg: row.querySelector('svg'), nat, sum });
    }
  }
  const axis = h('div', { class: 'srow saxis', 'aria-hidden': 'true' }, `<div></div><svg class="sviz"></svg><div></div>`);
  wrap.append(axis);
  if (axisLabel) wrap.append(h('div', { class: 'saxlabel' }, esc(axisLabel)));
  el.replaceChildren(wrap);

  const draw = () => {
    const W = axis.querySelector('svg').getBoundingClientRect().width;
    if (!(W > 20)) return;
    const [a, b] = domain, L = 8, R = W - 8;
    const X = (v) => L + (Math.min(b, Math.max(a, v)) - a) / (b - a || 1) * (R - L);
    const ticks = opts.ticks || niceTicks(a, b, W < 360 ? 4 : 5);
    for (const it of rows) drawRow(it, W, X, ticks, opts);
    const ax = axis.querySelector('svg');
    ax.setAttribute('width', W); ax.setAttribute('height', 26);
    ax.innerHTML = `<line x1="${L}" x2="${R}" y1="1" y2="1" stroke="${REF}"/>`
      + ticks.map((t) => `<line x1="${X(t)}" x2="${X(t)}" y1="1" y2="5" stroke="${REF}"/><text x="${X(t)}" y="19" text-anchor="middle" class="tick">${(opts.tickFmt || tickLabel)(t)}</text>`).join('');
  };
  onWidth(wrap, draw);
  return { redraw: draw };
}

function drawRow(it, W, X, ticks, opts) {
  const { r, svg, nat } = it, H = r.single ? SINGLE_H : ROW_H, fmt = opts.fmt || String;
  svg.setAttribute('width', W); svg.setAttribute('height', H);
  let s = ticks.map((t) => `<line x1="${X(t)}" x2="${X(t)}" y1="0" y2="${H}" stroke="${GRID}"/>`).join('');
  const nb = opts.native;
  if (r.band !== false && nb && Number.isFinite(nb.lo) && Number.isFinite(nb.hi)) s += `<rect x="${X(nb.lo)}" y="0" width="${Math.max(1, X(nb.hi) - X(nb.lo))}" height="${H}" fill="${BAND}"/>`;
  if (opts.ref) s += `<line x1="${X(opts.ref.x)}" x2="${X(opts.ref.x)}" y1="0" y2="${H}" stroke="${REF}" stroke-width="1.5"/>`;
  const pts = layout(r, X, H, opts);
  if (r.single || pts.length === 1) {
    for (const p of pts) s += `<circle cx="${p.x}" cy="${p.y}" r="5.5" fill="${esc(r.color || DOT)}" stroke="${SURF}" stroke-width="2"/>`;
  } else {
    const rd = W < 480 ? 2.6 : 3.3;
    s += pts.map((p) => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${rd}" fill="${DOT}" fill-opacity=".75" stroke="${SURF}" stroke-width="1"/>`).join('');
  }
  if (nat != null) s += `<line x1="${X(nat)}" x2="${X(nat)}" y1="0" y2="${H}" stroke="${NAT}" stroke-width="2"/>`;
  svg.innerHTML = s;
  const label = r.label;
  svg.onpointermove = (e) => {
    const bx = svg.getBoundingClientRect(), px = e.clientX - bx.left, py = e.clientY - bx.top;
    let best = null, bd = 144;
    for (const p of pts) { const d = (p.x - px) ** 2 + (p.y - py) ** 2; if (d < bd) { bd = d; best = p; } }
    const rowsOut = [];
    if (nat != null && Math.abs(X(nat) - px) < 6) rowsOut.push([fmt(nat), 'Normal brain', NAT]);
    if (best) rowsOut.push([fmt(best.v), r.single || pts.length === 1 ? label : `${label}, draw ${best.i + 1}`, r.single ? r.color : DOT]);
    if (rowsOut.length) showTip(rowsOut, e.clientX, e.clientY); else hideTip();
  };
  svg.onpointerleave = hideTip;
  it.row.onfocus = () => { const [x, y] = focusPoint(it.row); showTip([[it.sum, label, null]].concat(nat != null ? [[fmt(nat), 'Normal brain', NAT]] : []), x, y); };
  it.row.onblur = hideTip;
}

/** dot positions: deterministic jitter, or small stacked grids for discrete values */
function layout(r, X, H, opts) {
  const vals = r.values.map((v, i) => ({ v, i })).filter((p) => Number.isFinite(p.v));
  if (r.single || vals.length === 1) return vals.map((p) => ({ ...p, x: X(p.v), y: H / 2 }));
  if (opts.mode !== 'stack') return vals.map((p) => ({ ...p, x: X(p.v), y: PAD + (H - 2 * PAD) * frac(0.5 + p.i * 0.6180339887) }));
  const step = 7.5, R = Math.max(1, Math.floor((H - 2 * PAD) / step) + 1), by = new Map();
  for (const p of vals) { if (!by.has(p.v)) by.set(p.v, []); by.get(p.v).push(p); }
  const out = [];
  for (const [v, ps] of by) {
    const cols = Math.ceil(ps.length / R), nr = Math.min(ps.length, R);
    ps.forEach((p, k) => out.push({ ...p, x: X(v) + (Math.floor(k / R) - (cols - 1) / 2) * step, y: H / 2 + ((k % R) - (nr - 1) / 2) * step }));
  }
  return out;
}
