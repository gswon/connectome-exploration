// "Where the activity goes": per-neuron maps (maps/<stim>.<cond>.u8, listed in summary.json maps_written) and
// the region summaries of regions.json. Everything loads only when the section comes near the viewport.
import { loadNeurons } from '../data.js';
import { buildBackground, drawValues } from '../nulls/brainmap.js';
import { T, fmt, STIM, CONFIRMATORY, DESCRIPTIVE, condInfo } from './text.js';
import { h, esc, onWidth, PAL, mixRGB as mix } from './ui.js';
import { areaBars, timeCourses, legView } from './regions.js';
import { regionModel } from './adapt.js';

const { EVOKED, DIFF, MID } = PAL;
const css = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

/** byte -> Hz (encode_map of the stats script): 0 = driven (NaN), 128 = 0 Hz, |b-128| = 127 is vmax_hz, log1p spacing */
function decoder(ix) {
  const L = Math.log1p(ix.vmax_hz), z = ix.zero ?? 128, lut = new Float32Array(256);
  for (let b = 0; b < 256; b++) { const d = b - z; lut[b] = b === (ix.excluded ?? 0) ? NaN : Math.sign(d) * Math.expm1(Math.abs(d) / 127 * L); }
  return (u8) => { const out = new Float32Array(u8.length); for (let i = 0; i < u8.length; i++) out[i] = lut[u8[i]]; return out; };
}

/** colour and size functions for a symmetric log scale with saturation at vmax */
function scale(pal, vmax) {
  const L = Math.log1p(vmax), cache = new Map();
  const t = (v) => Math.min(1, Math.log1p(Math.abs(v)) / L);
  return {
    color(v) { const k = Math.round(t(v) * 48) * (v < 0 ? -1 : 1); if (!cache.has(k)) cache.set(k, css(mix(MID, v < 0 ? pal.down : pal.up, 0.25 + 0.75 * Math.abs(k) / 48))); return cache.get(k); },
    size: (v) => 0.7 + 1.5 * t(v),
    ramp: `linear-gradient(90deg, ${css(pal.down)}, ${css(MID)}, ${css(pal.up)})`,
  };
}
const robustMax = (arrs, thr) => {
  const a = [];
  for (const x of arrs) if (x) for (let i = 0; i < x.length; i += 7) { const v = Math.abs(x[i]); if (v >= thr) a.push(v); }
  a.sort((p, q) => p - q);
  return Math.max(thr * 2, a.length ? a[Math.floor(0.995 * (a.length - 1))] : thr * 2);
};
function drawOrder(vals, thr) {
  const ix = [];
  for (let i = 0; i < vals.length; i++) if (Math.abs(vals[i]) >= thr) ix.push(i);
  return Uint32Array.from(ix).sort((a, b) => Math.abs(vals[a]) - Math.abs(vals[b]));
}

export function mapsSection(sec, { DIR, S }) {
  const thr = S.protocol?.delta_hz ?? 1;
  sec.append(h('p', {}, T.mapsIntro));
  const stimPills = h('div', { class: 'pills small', role: 'group', 'aria-labelledby': 'fb-stim-l' });
  const condSel = h('select', { id: 'fb-cond' }), runSel = h('select', { id: 'fb-run' });
  const runBox = h('div', { hidden: '' }, `<label for="fb-run" style="font-weight:650;display:block;margin:10px 0 6px">${T.runPick}</label>`);
  runBox.append(runSel);
  const condHelp = h('p', { class: 'hint' });
  const pick = h('div', { class: 'card pickrow' });
  const left = h('div', {}, `<span class="label" id="fb-stim-l" style="font-weight:650;display:block;margin-bottom:6px">${T.stimPick}</span>`);
  left.append(stimPills);
  const right = h('div', {}, `<label for="fb-cond" style="font-weight:650;display:block;margin-bottom:6px">${T.condPick}</label>`);
  right.append(condSel, condHelp, runBox);
  pick.append(left, right);
  const status = h('p', { class: 'hint', 'aria-live': 'polite' }, T.mapsLoading), mapNote = h('p', { class: 'note' });
  const grid = h('div', { class: 'maps3' });
  const panes = ['native', 'example', 'diff'].map((id) => {
    const d = h('div', {}, `<h3></h3><canvas class="brainmap" role="img"></canvas><div class="ramp"></div><p class="note"></p>`);
    grid.append(d);
    return { id, el: d, h3: d.querySelector('h3'), canvas: d.querySelector('canvas'), ramp: d.querySelector('.ramp'), info: d.querySelector('.note') };
  });
  const bars = h('div', { class: 'card' }), legs = h('div', { class: 'card' }), tc = h('div', { class: 'card' });
  sec.append(pick, status, mapNote, grid, bars, legs, tc);

  const st = { stim: null, run: null, cond: null, ix: S.maps, R: null, data: null, bg: null, dec: null, cache: new Map() };
  const groups = () => Object.entries(st.R?.groups || {});
  const stims = () => Object.keys(STIM).filter((k) => st.ix?.stims?.includes(k) || groups().some(([, g]) => g.stim === k));
  const runs = () => groups().filter(([, g]) => g.stim === st.stim).sort(([, a], [, b]) => (a.exp > b.exp ? 1 : -1) || a.drive_ms - b.drive_ms || a.rate - b.rate);
  const conds = () => {
    const have = new Set([...(st.ix?.conds || []), ...Object.keys(st.R?.groups?.[st.run]?.conds || {})]);
    have.delete('native');
    return [...CONFIRMATORY, ...DESCRIPTIVE].filter((k) => have.has(k)).concat([...have].filter((k) => !CONFIRMATORY.includes(k) && !DESCRIPTIVE.includes(k)));
  };
  const getMap = (stim, cond) => {
    const k = `${stim}.${cond}`;
    if (!st.ix || !st.dec || !st.ix.have.has(k)) return Promise.resolve(null);
    if (!st.cache.has(k)) {
      st.cache.set(k, fetch(`${DIR}maps/${k}.u8`).then(async (r) => {
        if (!r.ok) return null;
        const u8 = new Uint8Array(await r.arrayBuffer());
        return u8.length === st.data.N ? st.dec(u8) : null;
      }).catch(() => null));
    }
    return st.cache.get(k);
  };

  async function render() {
    const list = stims();
    if (!st.stim || !list.includes(st.stim)) st.stim = list[0];
    stimPills.innerHTML = list.map((k) => `<button class="pill" aria-pressed="${k === st.stim}" data-v="${k}"><b>${k}</b>&nbsp;${esc(STIM[k].short)}</button>`).join('');
    stimPills.querySelectorAll('button').forEach((b) => { b.onclick = () => { st.stim = b.dataset.v; st.run = null; render(); }; });
    const rs = runs();
    if (!rs.some(([k]) => k === st.run)) st.run = (rs.find(([, g]) => g.exp === 'E1') || rs[0])?.[0] ?? null;
    runBox.hidden = rs.length < 2;
    runSel.innerHTML = rs.map(([k, g]) => `<option value="${esc(k)}"${k === st.run ? ' selected' : ''}>${esc(T.runLabel(g))}</option>`).join('');
    runSel.onchange = () => { st.run = runSel.value; render(); };
    const cs = conds();
    if (!cs.includes(st.cond)) st.cond = cs[0];
    condSel.innerHTML = cs.map((k) => `<option value="${k}"${k === st.cond ? ' selected' : ''}>${esc(condInfo(k).label)}</option>`).join('');
    condSel.onchange = () => { st.cond = condSel.value; render(); };
    const ci = condInfo(st.cond || '');
    condHelp.textContent = ci.help ? `Keeps: ${ci.help}.` : '';
    const { stim, cond, run } = st, G = st.R?.groups?.[run];
    if (G) {
      areaBars(bars, st.R, run, cond);
      legView(legs, st.R, run, cond);
      timeCourses(tc, st.R, run, cond);
    } else for (const el of [bars, legs, tc]) el.innerHTML = `<p class="note">${esc('No region summaries for this input.')}</p>`;
    mapNote.textContent = G && G.exp !== 'E1' ? T.mapsE1Only : '';
    await drawMaps(stim, cond);
  }

  async function drawMaps(stim, cond) {
    if (!st.data) return;
    const [nat, ex] = await Promise.all([getMap(stim, 'native'), getMap(stim, cond)]);
    if (stim !== st.stim || cond !== st.cond) return;     // a newer pick arrived while loading
    const ci = condInfo(cond), driven = [];
    if (nat) for (let i = 0; i < nat.length; i++) if (Number.isNaN(nat[i])) driven.push(i);
    let diff = null;
    if (nat && ex) { diff = new Float32Array(nat.length); for (let i = 0; i < nat.length; i++) diff[i] = Number.isNaN(nat[i]) || Number.isNaN(ex[i]) ? 0 : ex[i] - nat[i]; }
    const vEv = robustMax([nat, ex], thr), vDf = robustMax([diff], thr);
    const sEv = scale(EVOKED, vEv), sDf = scale(DIFF, vDf);
    const spec = [
      [panes[0], nat, sEv, T.mapNative, [T.mapDown, T.mapUp], vEv],
      [panes[1], ex, sEv, T.mapExample(ci.label), [T.mapDown, T.mapUp], vEv],
      [panes[2], diff, sDf, T.mapDiff, [T.diffDown, T.diffUp], vDf],
    ];
    for (const [pn, vals, sc, title, [lo, hi], vmax] of spec) {
      pn.h3.textContent = title;
      if (!vals) {
        drawValues(pn.canvas, st.bg, st.data.soma, new Float32Array(0), { order: [], color: () => '', size: () => 0 });
        pn.info.textContent = T.mapNone; pn.ramp.innerHTML = ''; pn.canvas.setAttribute('aria-label', `${title}: ${T.mapNone}`);
        continue;
      }
      drawValues(pn.canvas, st.bg, st.data.soma, vals, { order: drawOrder(vals, thr / 2), color: sc.color, size: sc.size, ring: pn.id === 'diff' ? null : driven });
      let up = 0, down = 0;
      for (let i = 0; i < vals.length; i++) { if (vals[i] >= thr) up++; else if (vals[i] <= -thr) down++; }
      const info = pn.id === 'diff' ? `${fmt.n(up)} neurons at least ${thr} Hz higher in the draw, ${fmt.n(down)} at least ${thr} Hz lower.` : T.mapInfo(up, down, `${thr} Hz`);
      pn.info.textContent = info;
      pn.canvas.setAttribute('aria-label', `${title}, input ${stim} ${STIM[stim]?.short || ''}: ${info}`);
      pn.ramp.innerHTML = `<span>${esc(lo)} (−${fmt.hz(vmax)})</span><span class="bar" style="background:${sc.ramp}"></span><span>${esc(hi)} (+${fmt.hz(vmax)})</span>`
        + (pn.id === 'diff' ? '' : `<span><i class="ring"></i>${esc(T.driven)}</span>`);
    }
  }

  async function init() {
    const [R, D] = await Promise.allSettled([
      fetch(`${DIR}regions.json`).then((r) => { if (!r.ok) throw new Error(`regions.json ${r.status}`); return r.json(); }),
      loadNeurons((m) => { status.textContent = `${T.mapsLoading} ${m}`; }),
    ]);
    const why = [];
    if (D.status === 'fulfilled') { st.data = D.value; st.bg = buildBackground(st.data.soma, st.data.N); } else why.push(`neurons: ${D.reason?.message}`);
    if (R.status === 'fulfilled') st.R = regionModel(R.value, st.data?.meta?.superclasses, S.protocol?.seeds?.length || 3, S.protocol); else why.push(R.reason?.message);
    if (st.ix) st.dec = decoder(st.ix); else why.push('no maps listed in summary.json');
    status.textContent = why.length ? T.mapsMissing(why.join('; ')) : '';
    status.className = why.length ? 'warn' : 'hint';
    if (!st.ix || !st.data) grid.hidden = true;
    if (!stims().length) { for (const el of [pick, bars, legs, tc]) el.hidden = true; return; }
    await render();
    let first = true;
    onWidth(grid, () => { if (first) { first = false; return; } drawMaps(st.stim, st.cond); });
  }

  if (typeof IntersectionObserver === 'undefined') { init(); return; }
  const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); init(); } }, { rootMargin: '800px 0px' });
  io.observe(sec);
}
