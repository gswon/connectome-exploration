// Region summaries from regions.json for one (stimulus, condition): bars by brain area and neuron class
// with whiskers, time courses as small multiples, and a six-leg schematic. Native entries carry the mean of
// the scoring seeds with the seed range; shuffled entries carry the median over draws with 5–95% of draws.
import { T, fmt, STIM, condInfo } from './text.js';
import { h, esc, onWidth, niceTicks, tickLabel, showTip, hideTip, barPath, PAL, mixRGB } from './ui.js';

const NAT = '#eef1f7', WHISK = '#b4bdcf', GRID = '#2c3446', AXIS = '#4a5368', DRIVE = 'rgba(255,179,71,.09)';
const LEG_POS = { T1_left: [-1, -1], T2_left: [-1, 0], T3_left: [-1, 1], T1_right: [1, -1], T2_right: [1, 0], T3_right: [1, 1] };
const legName = (k) => k.replace('T1', 'front').replace('T2', 'middle').replace('T3', 'hind').replace('_', ' ');
const sgn = (v) => (v > 0 ? `+${fmt.hz(v)}` : fmt.hz(v));
const span = (o, i) => (o.lo?.[i] != null && o.hi?.[i] != null && o.lo[i] !== o.hi[i] ? ` (${fmt.hz(o.lo[i])} to ${fmt.hz(o.hi[i])})` : '');
const who = (c, e) => (c === 'native' ? `Normal brain (mean of ${e?.n ?? 3} seeds)` : `${condInfo(c).short} (${e.n > 1 ? `median of ${e.n} draws` : 'one graph'})`);

function seriesKey(cond, nat, c) {
  const [a, b] = T.barsLegend();
  return `<div class="seriesKey"><span><i style="background:${NAT}"></i>${esc(a)}</span><span><i style="background:${esc(condInfo(cond).color)}"></i>${esc(condInfo(cond).short)}: ${esc(c?.n > 1 ? b.replace('Shuffled', `${c.n} draws`) : 'one graph, no spread')}</span></div>`;
}

/** area bars (always shown) and neuron-class bars (in a details) */
export function areaBars(el, R, key, cond) {
  const G = R.groups[key], nat = G.conds.native, c = G.conds[cond];
  el.innerHTML = `<h3 style="margin-top:0">${T.barsH} <span class="tag">description</span></h3>${seriesKey(cond, nat, c)}<div class="rbars" data-k="area"></div>
    <details><summary>${T.scH}</summary><div class="rbars" data-k="sc"></div></details><details><summary>${T.tableSummary}</summary><div class="tablewrap"></div></details>`;
  const mk = (names, k) => names.map((name, i) => ({ name, i, a: nat[k], b: c?.[k] })).filter((r) => r.a?.mid?.[r.i] != null)
    .sort((p, q) => q.a.mid[q.i] - p.a.mid[p.i]);
  const areas = mk(R.areas.map(([, l]) => l), 'area');
  const scs = mk(R.superclasses.map((s) => s.replaceAll('_', ' ')), 'superclass');
  barChart(el.querySelector('[data-k="area"]'), areas, cond, nat, c);
  barChart(el.querySelector('[data-k="sc"]'), scs, cond, nat, c);
  const row = (r) => `<tr><td class="l">${esc(r.name)}</td><td>${sgn(r.a.mid[r.i])}</td><td>${fmt.hz(r.a.lo?.[r.i])} to ${fmt.hz(r.a.hi?.[r.i])}</td>
    <td>${r.b ? sgn(r.b.mid[r.i]) : '–'}</td><td>${r.b ? `${fmt.hz(r.b.lo?.[r.i])} to ${fmt.hz(r.b.hi?.[r.i])}` : '–'}</td></tr>`;
  el.querySelector('.tablewrap').innerHTML = `<table><thead><tr><th scope="col" class="l">Area or class</th><th scope="col">Normal</th><th scope="col">Seed range</th>
    <th scope="col">${esc(condInfo(cond).short)}</th><th scope="col">5–95% of draws</th></tr></thead><tbody>${areas.map(row).join('')}${scs.map(row).join('')}</tbody></table>`;
}

function barChart(el, rows, cond, nat, c) {
  const color = condInfo(cond).color;
  const vals = rows.flatMap((r) => [r.a.mid[r.i], r.a.lo?.[r.i], r.a.hi?.[r.i], r.b?.mid?.[r.i], r.b?.lo?.[r.i], r.b?.hi?.[r.i]]).filter(Number.isFinite);
  let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const pad = (hi - lo) * 0.04 || 1; lo = lo < 0 ? lo - pad : 0; hi += pad;
  onWidth(el, (W) => {
    if (W < 50) return;
    // narrow: each row's label sits above its bars, so nothing is cut at the left edge
    const stack = W < 560, RH = stack ? 44 : 30, off = stack ? 16 : 0, labW = Math.min(210, Math.round(W * 0.36));
    const L = stack ? 8 : labW + 10, Rr = W - 12, top = 4, H = top + rows.length * RH + 22;
    const X = (v) => L + (v - lo) / (hi - lo) * (Rr - L), ticks = niceTicks(lo, hi, W < 500 ? 3 : 5);
    let s = ticks.map((t) => `<line x1="${X(t)}" x2="${X(t)}" y1="${top}" y2="${H - 20}" stroke="${GRID}"/><text x="${X(t)}" y="${H - 4}" text-anchor="middle">${tickLabel(t)}</text>`).join('');
    s += `<line x1="${X(0)}" x2="${X(0)}" y1="${top}" y2="${H - 20}" stroke="${AXIS}" stroke-width="1.5"/>`;
    rows.forEach((r, k) => {
      const y = top + k * RH + off, name = !stack && r.name.length > 30 ? `${r.name.slice(0, 29)}…` : r.name;
      s += stack ? `<text class="lab" x="${L}" y="${y - 4}">${esc(name)}</text>` : `<text class="lab" x="${labW}" y="${y + 18}" text-anchor="end">${esc(name)}</text>`;
      for (const [o, yy, col] of [[r.a, y + 4, NAT], [r.b, y + 16, color]]) {
        if (!o?.mid || !Number.isFinite(o.mid[r.i])) continue;
        s += `<path d="${barPath(X(0), X(o.mid[r.i]), yy, 9)}" style="fill:${esc(col)}"/>`;
        const a = o.lo?.[r.i], b = o.hi?.[r.i];
        if (Number.isFinite(a) && Number.isFinite(b) && a !== b) s += `<path d="M${X(a)},${yy + 1}v7M${X(a)},${yy + 4.5}H${X(b)}M${X(b)},${yy + 1}v7" stroke="${WHISK}" stroke-width="1.5" fill="none"/>`;
      }
      s += `<rect x="0" y="${y - off}" width="${W}" height="${RH}" fill="transparent" data-r="${k}"/>`;
    });
    el.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="${esc(T.barsAxis)}, ${rows.length} rows">${s}</svg><div class="saxlabel" style="padding:0 0 0 ${stack ? 0 : L}px">${esc(T.barsAxis)}</div>`;
    const svg = el.querySelector('svg');
    svg.onpointermove = (e) => {
      const k = e.target.dataset?.r;
      if (k == null) { hideTip(); return; }
      const r = rows[k], out = [[`${sgn(r.a.mid[r.i])}${span(r.a, r.i)}`, `${r.name} · ${who('native', nat)}`, NAT]];
      if (r.b) out.push([`${sgn(r.b.mid[r.i])}${span(r.b, r.i)}`, who(cond, c), color.startsWith('var') ? null : color]);
      showTip(out, e.clientX, e.clientY);
    };
    svg.onpointerleave = hideTip;
  });
}

/** small multiples of firing rate over time, one per area (and per leg pool for the walking rows) */
export function timeCourses(el, R, key, cond) {
  const G = R.groups[key], nat = G.conds.native, c = G.conds[cond], color = condInfo(cond).color;
  el.innerHTML = `<h3 style="margin-top:0">${T.tcH} <span class="tag">description</span></h3><p class="hint">${T.tcIntro}</p><div class="tcgrid" data-k="area"></div><div data-k="leg"></div>`;
  const order = R.areas.map((a, i) => i).sort((p, q) => (nat.area?.mid?.[q] ?? 0) - (nat.area?.mid?.[p] ?? 0));
  const grid = el.querySelector('[data-k="area"]');
  const bin = R.bin_ms ?? 50, t0 = R.t0_ms ?? 0, win = G.windows_ms;
  const add = (box, label, a, b) => {
    const f = h('figure', {}, `<figcaption>${esc(label)}</figcaption><div></div>`);
    box.append(f);
    smallLine(f.lastChild, a, b, color, bin, t0, win, label, cond);
  };
  if (!nat.tc?.area?.mid) { grid.innerHTML = '<p class="note">No time courses in this data file.</p>'; return; }
  const peak = (o, i) => Math.max(0, ...[o?.mid?.[i], o?.hi?.[i]].flat().filter(Number.isFinite));
  const silent = order.filter((i) => peak(nat.tc.area, i) < 0.01 && peak(c?.tc?.area, i) < 0.01);
  for (const i of order) if (nat.tc.area.mid[i] && !silent.includes(i)) add(grid, R.areas[i][1], pick(nat.tc.area, i), c?.tc?.area ? pick(c.tc.area, i) : null);
  if (silent.length) grid.after(h('p', { class: 'note' }, esc(T.tcSilent(silent.map((i) => R.areas[i][1]).join(', ')))));
  if (['s1', 's2', 's3', 's4'].includes(G.stim) && nat.tc?.legpool?.mid) {
    const box = el.querySelector('[data-k="leg"]');
    box.innerHTML = '<h3>Leg motor pools</h3><div class="tcgrid"></div>';
    R.legpools.forEach((name, i) => add(box.lastChild, legName(name), pick(nat.tc.legpool, i), c?.tc?.legpool ? pick(c.tc.legpool, i) : null));
  }
}
const pick = (o, i) => ({ mid: o.mid?.[i], lo: o.lo?.[i], hi: o.hi?.[i] });

function smallLine(el, a, b, color, bin, t0, win, label, cond) {
  const n = a.mid.length, all = [a, b].filter(Boolean).flatMap((o) => [...(o.hi || o.mid)]).filter(Number.isFinite);
  const ymax = Math.max(0.1, ...all) * 1.05;
  onWidth(el, (W) => {
    if (W < 40) return;
    const Hh = 100, L = 30, Rr = W - 4, top = 4, bot = Hh - 18;
    const X = (k) => L + (k + 0.5) / n * (Rr - L), Y = (v) => bot - v / ymax * (bot - top), tx = (ms) => L + (ms - t0) / (n * bin) * (Rr - L);
    const line = (arr) => arr.map((v, k) => `${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    const band = (o) => (o.lo && o.hi ? `${line(o.hi)} ${o.lo.map((v, k) => [k, v]).reverse().map(([k, v]) => `${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join(' ')}` : '');
    let s = win?.drive ? `<rect x="${tx(win.drive[0])}" y="${top}" width="${tx(win.drive[1]) - tx(win.drive[0])}" height="${bot - top}" fill="${DRIVE}"/>` : '';
    s += `<line x1="${L}" x2="${Rr}" y1="${bot}" y2="${bot}" stroke="${AXIS}"/><text x="${L - 4}" y="${top + 8}" text-anchor="end">${tickLabel(+ymax.toPrecision(2))}</text><text x="${L - 4}" y="${bot}" text-anchor="end">0</text>`;
    for (const ms of [0, 500, 1000, 1500, 2000, 2500].filter((m) => m >= t0 && m <= t0 + n * bin)) s += `<text x="${tx(ms)}" y="${Hh - 4}" text-anchor="middle">${ms / 1000}s</text>`;
    if (b) { const bb = band(b); if (bb) s += `<polygon points="${bb}" style="fill:${esc(color)}" fill-opacity=".2"/>`; }
    const ab = band(a); if (ab) s += `<polygon points="${ab}" fill="${NAT}" fill-opacity=".1"/>`;
    if (b) s += `<polyline points="${line(b.mid)}" fill="none" style="stroke:${esc(color)}" stroke-width="2" stroke-linejoin="round"/>`;
    s += `<polyline points="${line(a.mid)}" fill="none" stroke="${NAT}" stroke-width="2" stroke-linejoin="round"/><line class="xh" y1="${top}" y2="${bot}" stroke="${WHISK}" visibility="hidden"/>`;
    el.innerHTML = `<svg width="${W}" height="${Hh}" role="img" aria-label="${esc(label)}: firing rate over time, normal brain${b ? ` and ${esc(condInfo(cond).short)}` : ''}">${s}</svg>`;
    const svg = el.firstChild, xh = svg.querySelector('.xh');
    svg.onpointermove = (e) => {
      const px = e.clientX - svg.getBoundingClientRect().left, k = Math.max(0, Math.min(n - 1, Math.round((px - L) / (Rr - L) * n - 0.5)));
      xh.setAttribute('x1', X(k)); xh.setAttribute('x2', X(k)); xh.setAttribute('visibility', 'visible');
      const out = [[`${fmt.hz(a.mid[k])}`, `${label}, ${((t0 + k * bin) / 1000).toFixed(2)} s · normal`, NAT]];
      if (b) out.push([`${fmt.hz(b.mid[k])}${b.lo ? ` (${fmt.hz(b.lo[k])} to ${fmt.hz(b.hi[k])})` : ''}`, condInfo(cond).short, color.startsWith('var') ? null : color]);
      showTip(out, e.clientX, e.clientY);
    };
    svg.onpointerleave = () => { xh.setAttribute('visibility', 'hidden'); hideTip(); };
  });
}

/** six legs seen from above, each coloured by its motor pool's change in firing */
export function legView(el, R, key, cond) {
  const G = R.groups[key], stim = G.stim;
  if (!['s1', 's2', 's3', 's4', 's5', 's6'].includes(stim)) { el.innerHTML = `<h3 style="margin-top:0">${T.legH}</h3><p class="note">${T.legOnly}</p>`; return; }
  const nat = G.conds.native.legpool, c = G.conds[cond]?.legpool;
  if (!nat?.mid) { el.innerHTML = `<h3 style="margin-top:0">${T.legH}</h3><p class="note">No leg-pool data in this file.</p>`; return; }
  const vmax = Math.max(1, ...[nat, c].filter(Boolean).flatMap((o) => o.mid.map(Math.abs)));
  const col = (v) => `rgb(${mixRGB(PAL.MID, v < 0 ? PAL.EVOKED.down : PAL.EVOKED.up, 0.25 + 0.75 * Math.min(1, Math.abs(v) / vmax)).join(',')})`;
  const fly = (o, title) => {
    if (!o) return `<figure><figcaption>${esc(title)}</figcaption><p class="note">${T.mapNone}</p></figure>`;
    let s = '<ellipse cx="120" cy="58" rx="20" ry="16" fill="#2a3142"/><ellipse cx="120" cy="112" rx="26" ry="36" fill="#2a3142"/><ellipse cx="120" cy="190" rx="22" ry="44" fill="#232938"/>';
    R.legpools.forEach((name, i) => {
      const [sx, sy] = LEG_POS[name] || [0, 0], v = o.mid[i], x0 = 120 + sx * 22, y0 = 112 + sy * 22;
      const x1 = x0 + sx * 50, y1 = y0 + sy * 18 - 6, x2 = x1 + sx * 22, y2 = y1 + sy * 40 + 10;
      s += `<polyline points="${x0},${y0} ${x1},${y1} ${x2},${y2}" fill="none" stroke="${col(v)}" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"><title>${esc(legName(name))}: ${sgn(v)}</title></polyline>`;
      s += `<text x="${x2 + sx * 6}" y="${y2 + (sy < 0 ? -6 : 16)}" text-anchor="${sx < 0 ? 'end' : 'start'}" style="font-size:16px">${sgn(v)}</text>`;
    });
    return `<figure><figcaption>${esc(title)}</figcaption><svg viewBox="-40 -10 320 280" role="img" aria-label="${esc(title)}: ${R.legpools.map((n, i) => `${legName(n)} ${sgn(o.mid[i])}`).join(', ')}">${s}</svg></figure>`;
  };
  const ramp = `linear-gradient(90deg, rgb(${PAL.EVOKED.down}), rgb(${PAL.MID}), rgb(${PAL.EVOKED.up}))`;
  el.innerHTML = `<h3 style="margin-top:0">${T.legH} <span class="tag">description</span></h3><p class="hint">${T.legIntro} ${esc(STIM[stim].short)}.</p>
    <div class="legs">${fly(nat, 'Normal brain')}${fly(c, `${condInfo(cond).short}${G.conds[cond]?.n > 1 ? ` (median of ${G.conds[cond].n} draws)` : ''}`)}</div>
    <div class="ramp" style="max-width:540px"><span>${T.mapDown} (−${fmt.hz(vmax)})</span><span class="bar" style="background:${ramp}"></span><span>${T.mapUp} (+${fmt.hz(vmax)})</span></div>`;
}
