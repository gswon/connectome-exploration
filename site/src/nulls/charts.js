// Shared labels and tiny chart helpers for the Newer-approach pages (no chart library).
export const COND = {
  native: { label: 'Normal brain', short: 'Normal', color: 'var(--nat)', help: 'synapse counts exactly as reconstructed' },
  strength: { label: 'Shuffled brain (gentle)', short: 'Gentle shuffle', color: 'var(--str)', help: 'counts moved between existing connections; every neuron keeps its total input and output' },
  histogram: { label: 'Shuffled brain (harsh)', short: 'Harsh shuffle', color: 'var(--his)', help: 'counts swapped at random within connection groups; neuron totals change' },
  // surrogate family v2 (scripts/09_export_surrogates.py, surrogates.html): all act on the w >= 6 graph the model uses
  global: { family: 'weights', label: 'Fully shuffled weights', short: 'Global shuffle', color: '#f87171', help: 'all counts permuted over all connections (the Shiu et al. 2024 control)' },
  binary: { family: 'weights', label: 'Equal weights', short: 'Equal weights', color: '#94a3b8', help: 'same wiring, every connection gets the average count' },
  strength6: { family: 'weights', label: 'Gentle shuffle, effective graph', short: 'Gentle (w≥6)', color: '#fbbf24', help: 'like the gentle shuffle, but every neuron keeps the totals the model actually uses' },
  motif: { family: 'weights', label: 'Motif-aware shuffle', short: 'Motif-aware', color: '#34d399', help: 'gentle shuffle that also keeps how strongly reciprocal and triangle connections are weighted' },
  typepair: { family: 'weights', label: 'Cell-type-preserving shuffle', short: 'Type-preserving', color: '#60a5fa', help: 'every pair of cell types keeps its total; only the split among individual neurons is shuffled' },
  typemean: { family: 'weights', label: 'Cell-type average brain', short: 'Type average', color: '#a78bfa', help: 'every connection replaced by the average for its pair of cell types' },
  variability: { family: 'weights', label: 'Another plausible fly', short: 'Plausible fly', color: '#2dd4bf', help: 'cell-type connection strengths jittered as much as the left and right brain differ' },
  rewire: { family: 'wiring', label: 'Rewired brain', short: 'Rewired', color: '#fb7185', help: 'partners swapped; every neuron keeps its number of connections and totals; loops and triangles destroyed' },
  rewirerecip: { family: 'wiring', label: 'Rewired, loops kept', short: 'Rewired (loops kept)', color: '#f472b6', help: 'partners swapped, but the number of two-way (reciprocal) connections is kept exactly' },
  // full-brain experiments only (fullbrain.html; plan v2 §5). Family 'fullbrain' keeps them out of condOptions and TOPOLOGY: no other page ships their files.
  rewire2: { family: 'fullbrain', label: 'Rewired brain, collision-free', short: 'Rewired v2', color: '#fda4af', help: 'as the rewired brain, but a partner swap may not land on a pair that already has a weak (3–5 synapse) connection' },
  rewirerecip2: { family: 'fullbrain', label: 'Rewired, loops kept, collision-free', short: 'Rewired v2 (loops kept)', color: '#e879f9', help: 'as rewired with loops kept, but swaps are also checked against every weak (3–5 synapse) connection' },
};
/** <option>s for every shuffle, grouped as in surrogates.html */
export function condOptions(selected, has = () => true) {
  const groups = [['Original (sampled before the w≥6 fix)', undefined], ['Reshuffle the weights', 'weights'], ['Rewire the connections', 'wiring']];
  return groups.map(([g, fam]) => `<optgroup label="${g}">${Object.entries(COND).filter(([k, c]) => k !== 'native' && c.family === fam && has(k))
    .map(([k, c]) => `<option value="${k}"${k === selected ? ' selected' : ''}>${c.label}</option>`).join('')}</optgroup>`).join('').replace(/<optgroup label="[^"]*"><\/optgroup>/g, '');
}
/** conditions whose connection targets change (they ship <name>.dst.u32) */
export const TOPOLOGY = new Set(Object.keys(COND).filter((k) => COND[k].family === 'wiring'));

export const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
export const num = (x) => Number(x).toLocaleString();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/** log-log line chart. series: [{name, color, xs, ys, dash}] */
export function logLines(series, { w = 520, h = 260, xlabel = '', ylabel = '' } = {}) {
  const m = { l: 56, r: 10, t: 10, b: 40 };
  const all = series.flatMap((s) => s.xs.map((x, i) => [x, s.ys[i]]).filter(([x, y]) => x > 0 && y > 0));
  const lx = all.map(([x]) => Math.log10(x)), ly = all.map(([, y]) => Math.log10(y));
  const [x0, x1, y0, y1] = [Math.min(...lx), Math.max(...lx), Math.min(...ly), Math.max(...ly)];
  const X = (x) => m.l + (Math.log10(x) - x0) / (x1 - x0) * (w - m.l - m.r);
  const Y = (y) => h - m.b - (Math.log10(y) - y0) / (y1 - y0) * (h - m.t - m.b);
  const ticks = (a, b) => { const t = []; for (let k = Math.ceil(a); k <= Math.floor(b); k++) t.push(10 ** k); return t; };
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(ylabel)} versus ${esc(xlabel)}" style="font-size:13px">`;
  for (const t of ticks(x0, x1)) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${h - m.b}" stroke="#2c3446"/><text x="${X(t)}" y="${h - m.b + 18}" text-anchor="middle">${t}</text>`;
  for (const t of ticks(y0, y1)) s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="#2c3446"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${t >= 1e3 ? `${t / 1e3}k` : t}</text>`;
  for (const ser of series) {
    const pts = ser.xs.map((x, i) => [x, ser.ys[i]]).filter(([x, y]) => x > 0 && y > 0).map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="${ser.color}" stroke-width="2.2" stroke-dasharray="${ser.dash || ''}"/>`;
  }
  s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle">${esc(xlabel)}</text>`;
  s += `<text x="14" y="${(m.t + h - m.b) / 2}" transform="rotate(-90 14 ${(m.t + h - m.b) / 2})" text-anchor="middle">${esc(ylabel)}</text></svg>`;
  return s;
}

/** linear-scale line chart (unlike logLines, handles negative/zero values -- e.g. return, TD error).
    series: [{name, color, xs, ys, dash, fill}]; optional {band:[{x,lo,hi,color}]} draws a filled range
    (e.g. a gain min-max band) under the lines. One y-axis only: call this once per chart, never twice
    on the same <svg> with a second scale. */
export function linLines(series, { w = 520, h = 220, xlabel = '', ylabel = '', band = null, zeroLine = null } = {}) {
  const m = { l: 56, r: 10, t: 10, b: 36 };
  // NaN/undefined points (e.g. a rolling mean's unfilled leading window) must not poison the scale --
  // Math.min/max propagate a single NaN to the whole result -- so bounds are computed over finite
  // values only; individual series below separately drop their own non-finite points when drawing.
  const finite = (arr) => arr.filter(Number.isFinite);
  const allY = finite(series.flatMap((s) => s.ys).concat(band ? band.flatMap((b) => [b.lo, b.hi]) : []).concat(zeroLine != null ? [zeroLine] : []));
  const allX = finite(series.flatMap((s) => s.xs));
  const [x0, x1] = [Math.min(...allX), Math.max(...allX)];
  const [y0r, y1r] = [Math.min(...allY), Math.max(...allY)];
  const pad = (y1r - y0r) * 0.08 || 1;
  const [y0, y1] = [y0r - pad, y1r + pad];
  const X = (x) => m.l + (x - x0) / (x1 - x0 || 1) * (w - m.l - m.r);
  const Y = (y) => h - m.b - (y - y0) / (y1 - y0 || 1) * (h - m.t - m.b);
  const niceTicks = (a, b, n = 5) => { const step = (b - a) / n; const t = []; for (let i = 0; i <= n; i++) t.push(a + i * step); return t; };
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(ylabel)} versus ${esc(xlabel)}" style="font-size:13px">`;
  for (const t of niceTicks(y0r, y1r)) s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="#2c3446"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${t.toFixed(2)}</text>`;
  if (zeroLine != null) s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(zeroLine)}" y2="${Y(zeroLine)}" stroke="#52514e" stroke-dasharray="4 3"/>`;
  if (band) {
    const top = band.map((b) => `${X(b.x).toFixed(1)},${Y(b.hi).toFixed(1)}`).join(' ');
    const bot = band.slice().reverse().map((b) => `${X(b.x).toFixed(1)},${Y(b.lo).toFixed(1)}`).join(' ');
    s += `<polygon points="${top} ${bot}" fill="${band[0]?.color || 'var(--acc)'}" opacity="0.25"/>`;
  }
  for (const ser of series) {
    const pts = ser.xs.map((x, i) => [x, ser.ys[i]]).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y))
      .map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="${ser.color}" stroke-width="${ser.bold ? 2.2 : 1.2}" stroke-dasharray="${ser.dash || ''}"/>`;
  }
  s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle" fill="var(--dim)">${esc(xlabel)}</text>`;
  s += `<text x="14" y="${(m.t + h - m.b) / 2}" transform="rotate(-90 14 ${(m.t + h - m.b) / 2})" text-anchor="middle" fill="var(--dim)">${esc(ylabel)}</text></svg>`;
  return s;
}

/** readable HTML bar rows: rows [{label, values:[...]}], series [{name,color}] */
export function htmlBars(rows, series, fmt = (v) => v) {
  const vmax = Math.max(1e-9, ...rows.flatMap((r) => r.values));
  return `<div class="bars">${rows.map((r) => `<div>${esc(r.label)}</div><div class="bar">${r.values.map((v, j) =>
    `<span style="width:${Math.max(0.5, 100 * v / vmax)}%;background:${series[j].color}" title="${esc(series[j].name)}: ${esc(fmt(v))}"
      role="img" aria-label="${esc(r.label)}, ${esc(series[j].name)}: ${esc(fmt(v))}"></span>`).join('')}</div>`).join('')}</div>`;
}

// distinct hues for behaviour labels (no near-duplicates)
export const LABEL_COLORS = ['#ffb347', '#5aa9ff', '#3ddc97', '#ff6fb5', '#c9a0ff', '#ffe066', '#e5e7eb', '#a3e635', '#ff5d5d', '#22d3ee', '#94a3b8', '#b45309'];
