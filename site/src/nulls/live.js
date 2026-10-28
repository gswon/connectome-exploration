// Live brain activity for the "Watch the fly" page: a real-time brain map, brain-area bars, and
// per-brain recordings (by behaviour) so the normal and shuffled brains can be compared.
// Input: the arena's per-neuron activity trace (1 at a spike, decaying) and its behaviour label.
import { COND, pct } from './charts.js';

const AREAS = [
  ['eyes', 'Eyes (photoreceptors)'], ['optic', 'Optic lobes (vision)'], ['smell', 'Smell (antennal lobe)'],
  ['taste', 'Taste'], ['touch', 'Touch and body sense'], ['temp', 'Temperature and humidity'],
  ['kc', 'Mushroom body (learning)'], ['mbon', 'Mushroom body output'], ['dan', 'Dopamine (reward and punishment)'],
  ['cx', 'Central complex (navigation)'], ['brain', 'Other central brain'], ['desc', 'Brain to body commands'],
  ['asc', 'Body to brain signals'], ['cord', 'Nerve cord circuits'], ['motor', 'Motor neurons'],
  ['senses', 'Other senses'], ['other', 'Hormone and other cells'],
];
const BY_CLASS = { visual: 'eyes', ALPN: 'smell', ALLN: 'smell', ALIN: 'smell', ALON: 'smell', olfactory: 'smell',
  gustatory: 'taste', mechanosensory: 'touch', mechanosensory_proprioceptive: 'touch', mechanosensory_tactile: 'touch',
  mechanosensory_tbc: 'touch', hygrosensory: 'temp', thermosensory: 'temp', Kenyon_Cell: 'kc', MBON: 'mbon', DAN: 'dan',
  CX: 'cx', chemosensory: 'senses', unknown_sensory: 'senses' };
function areaOf(cls, sc) {
  if (BY_CLASS[cls]) return BY_CLASS[cls];
  if (sc === 'ol_sensory') return 'eyes';
  if (sc.startsWith('ol_') || sc.startsWith('visual_')) return 'optic';
  if (sc === 'descending_neuron' || sc.endsWith('_descending')) return 'desc';
  if (sc === 'ascending_neuron' || sc.endsWith('_ascending') || sc === 'sensory_ascending_tbc') return 'asc';
  if (sc === 'vnc_intrinsic' || sc === 'vnc_tbc') return 'cord';
  if (sc.endsWith('_motor') || sc.endsWith('_efferent')) return 'motor';
  if (sc.includes('sensory')) return 'senses';
  if (sc === 'cb_intrinsic') return 'brain';
  return 'other';
}

const label = (c) => COND[c]?.label || c;
const fmt = (v) => (100 * v).toFixed(1);

export function createLivePanel(root, data) {
  const $ = (s) => root.querySelector(s);
  const N = data.N, A = AREAS.length;
  const area = new Uint8Array(N), size = new Float64Array(A);
  const key = Object.fromEntries(AREAS.map(([k], i) => [k, i]));
  for (let i = 0; i < N; i++) { area[i] = key[areaOf(data.meta.classes[data.cls[i]] || '', data.meta.superclasses[data.superclass[i]] || '')]; size[area[i]]++; }

  const rec = {};            // rec[cond] = { all: acc, by: {behaviour: acc} }
  const newAcc = () => ({ ms: 0, area: new Float64Array(A), neuron: new Float32Array(N) });
  const st = { cond: 'native', compareWith: 'strength', view: 'live', filter: 'all', behavior: '—', lastT: null, live: new Float32Array(N), liveArea: new Float64Array(A), dirty: false };

  // ---- map geometry (frontal projection: x right, y ventral) ----
  const s = data.soma;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) if (Number.isFinite(s[i * 3])) { x0 = Math.min(x0, s[i * 3]); x1 = Math.max(x1, s[i * 3]); y0 = Math.min(y0, s[i * 3 + 1]); y1 = Math.max(y1, s[i * 3 + 1]); }
  const bg = document.createElement('canvas');
  let frame = null;
  function layout(canvas) {
    const dpr = Math.min(devicePixelRatio, 2), W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
    if (frame && frame.W === W && frame.H === H) return frame;
    canvas.width = W; canvas.height = H;
    const k = 0.94 * Math.min(W / (x1 - x0), H / (y1 - y0));
    frame = { W, H, k, dpr, ox: x0 - (W / k - (x1 - x0)) / 2, oy: y0 - (H / k - (y1 - y0)) / 2 };
    bg.width = W; bg.height = H;
    const c = bg.getContext('2d');
    c.fillStyle = '#05070c'; c.fillRect(0, 0, W, H); c.fillStyle = 'rgba(140,160,200,.13)';
    for (let i = 0; i < N; i++) if (Number.isFinite(s[i * 3])) c.fillRect((s[i * 3] - frame.ox) * k, (s[i * 3 + 1] - frame.oy) * k, 1, 1);
    return frame;
  }

  function accFor(cond) {
    rec[cond] ||= { all: newAcc(), by: {} };
    return rec[cond];
  }
  const pick = (cond) => { const r = rec[cond]; if (!r) return null; return st.filter === 'all' ? r.all : r.by[st.filter] || null; };

  function onTap(type, m) {
    if (type === 'pose') { if (m.behavior) st.behavior = m.behavior; return; }
    if (type !== 'activity' || !m.trace) return;
    const tr = m.trace;
    const dt = st.lastT == null ? 0 : m.t - st.lastT;
    st.lastT = m.t;
    st.live.set(tr);
    st.liveArea.fill(0);
    for (let i = 0; i < N; i++) st.liveArea[area[i]] += tr[i];
    for (let a = 0; a < A; a++) st.liveArea[a] /= size[a] || 1;
    if (dt > 0 && dt < 2000) {            // time-weighted recording for the current brain and behaviour
      const r = accFor(st.cond);
      for (const acc of [r.all, (r.by[st.behavior] ||= newAcc())]) {
        acc.ms += dt;
        for (let a = 0; a < A; a++) acc.area[a] += st.liveArea[a] * dt;
        const nv = acc.neuron;
        for (let i = 0; i < N; i++) if (tr[i] > 0) nv[i] += tr[i] * dt;
      }
    }
    st.dirty = true;
  }

  // ---- rendering ----
  function drawMap() {
    const canvas = $('#liveMap'), f = layout(canvas), ctx = canvas.getContext('2d');
    ctx.drawImage(bg, 0, 0);
    const px = (i) => (s[i * 3] - f.ox) * f.k, py = (i) => (s[i * 3 + 1] - f.oy) * f.k;
    ctx.globalCompositeOperation = 'lighter';
    let hint = '';
    if (st.view === 'live' || st.view === 'avg') {
      const acc = st.view === 'avg' ? pick(st.cond) : null;
      const v = acc ? acc.neuron : st.live, scale = acc ? 1 / Math.max(acc.ms, 1) : 1;
      let top = 1;
      if (acc) { top = 0; for (let i = 0; i < N; i += 7) top = Math.max(top, v[i] * scale); top = top || 1; }
      for (let i = 0; i < N; i++) {
        const x = v[i] * scale / top;
        if (x < 0.04 || !Number.isFinite(s[i * 3])) continue;
        const u = Math.min(1, x);
        ctx.fillStyle = `hsla(${40 - 40 * u}, 100%, ${50 + 25 * u}%, ${0.25 + 0.7 * u})`;
        const r = (0.8 + 2.2 * u) * f.dpr;
        ctx.fillRect(px(i) - r / 2, py(i) - r / 2, r, r);
      }
      hint = acc ? `Average activity of the ${label(st.cond).toLowerCase()} while ${st.filter === 'all' ? 'running' : `“${st.filter}”`} (${(acc.ms / 1000).toFixed(1)} s recorded).`
        : !acc && st.view === 'avg' ? 'Nothing recorded yet for this brain and behaviour.' : 'Each dot is a neuron that fired in the last moments. Brighter = more recent and more frequent.';
    } else {
      const a = pick('native'), b = pick(st.compareWith);
      if (a && b) {
        const d = new Float32Array(N);
        let top = 0;
        for (let i = 0; i < N; i++) { d[i] = a.neuron[i] / a.ms - b.neuron[i] / b.ms; if (i % 5 === 0) top = Math.max(top, Math.abs(d[i])); }
        for (let i = 0; i < N; i++) {
          const u = Math.min(1, Math.abs(d[i]) / (top || 1));
          if (u < 0.08 || !Number.isFinite(s[i * 3])) continue;
          ctx.fillStyle = d[i] > 0 ? `rgba(90,169,255,${0.3 + 0.7 * u})` : `rgba(255,179,71,${0.3 + 0.7 * u})`;
          const r = (0.8 + 2.2 * u) * f.dpr;
          ctx.fillRect(px(i) - r / 2, py(i) - r / 2, r, r);
        }
        hint = `Blue: more active in the normal brain. Orange: more active in the ${label(st.compareWith).toLowerCase()}. Grey background: no clear difference.`;
      } else hint = `Run the fly with both the normal and the ${label(st.compareWith).toLowerCase()}${st.filter === 'all' ? '' : ` while “${st.filter}”`} to see a difference map.`;
    }
    ctx.globalCompositeOperation = 'source-over';
    $('#liveMapHint').textContent = hint;
    canvas.setAttribute('aria-label', `Brain map, ${st.view} view. ${hint}`);
  }

  function drawAreas() {
    const a = pick('native'), b = pick(st.compareWith);
    const avg = (acc, i) => (acc ? acc.area[i] / Math.max(acc.ms, 1) : null);
    const vmax = Math.max(1e-4, ...st.liveArea, ...AREAS.map((_, i) => avg(a, i) || 0), ...AREAS.map((_, i) => avg(b, i) || 0));
    const order = AREAS.map((_, i) => i).sort((p, q) => st.liveArea[q] - st.liveArea[p]);
    $('#areaBars').innerHTML = `<div class="bars live-bars">${order.map((i) => {
      const live = st.liveArea[i], an = avg(a, i), bn = avg(b, i);
      return `<div>${AREAS[i][1]}<span class="note"> · ${fmt(live)}</span></div><div class="bar">
        <span style="width:${Math.max(0.5, 100 * live / vmax)}%;background:${COND[st.cond].color}" title="now: ${fmt(live)}"></span>
        ${an != null ? `<span style="width:${Math.max(0.5, 100 * an / vmax)}%;background:var(--nat);opacity:.55;height:5px" title="normal brain average: ${fmt(an)}"></span>` : ''}
        ${bn != null ? `<span style="width:${Math.max(0.5, 100 * bn / vmax)}%;background:${COND[st.compareWith].color};opacity:.55;height:5px" title="${label(st.compareWith)} average: ${fmt(bn)}"></span>` : ''}</div>`;
    }).join('')}</div>`;
    const topNames = order.slice(0, 3).filter((i) => st.liveArea[i] > 0).map((i) => AREAS[i][1].toLowerCase());
    $('#liveNow').textContent = st.lastT == null ? 'Start the fly to see its brain activity.'
      : `${label(st.cond)} · the fly is ${st.behavior}. Most active right now: ${topNames.join(', ') || 'nothing yet'}.`;
  }

  function drawCompare() {
    const behaviours = new Set(['all']);
    for (const r of Object.values(rec)) for (const k of Object.keys(r.by)) behaviours.add(k);
    const sel = $('#liveFilter');
    const opts = [...behaviours].map((b) => `<option value="${b}" ${b === st.filter ? 'selected' : ''}>${b === 'all' ? 'All behaviours' : b}</option>`).join('');
    if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; }
    const secs = (c) => ((pick(c)?.ms || 0) / 1000).toFixed(1);
    const a = pick('native'), b = pick(st.compareWith);
    $('#recInfo').textContent = `Recorded so far${st.filter === 'all' ? '' : ` while “${st.filter}”`}: normal brain ${secs('native')} s · ${label(st.compareWith).toLowerCase()} ${secs(st.compareWith)} s (simulated time).`;
    if (!a || !b) { $('#compareTable').innerHTML = `<p class="hint">Run the same scene with the <b>normal brain</b> and the <b>${label(st.compareWith).toLowerCase()}</b> (use the toggle above). The averages fill in automatically.</p>`; return; }
    const rows = AREAS.map(([, name], i) => ({ name, n: a.area[i] / a.ms, x: b.area[i] / b.ms }))
      .map((r) => ({ ...r, ratio: r.n > 0 ? r.x / r.n : (r.x > 0 ? Infinity : 1) })).sort((p, q) => Math.abs(Math.log(q.ratio || 1e-9)) - Math.abs(Math.log(p.ratio || 1e-9)));
    $('#compareTable').innerHTML = `<table><caption class="note" style="caption-side:bottom;text-align:left;padding-top:8px">Average activity (share of each area's neurons recently active, %). Sorted by how much the two brains differ. Short recordings are noisy; the same brain also varies between runs.</caption>
      <tr><th scope="col">Brain area</th><th scope="col">Normal</th><th scope="col" style="color:${COND[st.compareWith].color}">${COND[st.compareWith].short}</th><th scope="col">Shuffled vs normal</th></tr>
      ${rows.map((r) => `<tr><td>${r.name}</td><td>${fmt(r.n)}</td><td>${fmt(r.x)}</td><td>${r.n === 0 && r.x === 0 ? '—' : !Number.isFinite(r.ratio) ? 'only shuffled' : r.ratio >= 1 ? `${pct(r.ratio - 1)} more` : `${pct(1 - r.ratio)} less`}</td></tr>`).join('')}</table>`;
  }

  // ---- controls ----
  root.querySelectorAll('[data-view]').forEach((b) => { b.onclick = () => { st.view = b.dataset.view; root.querySelectorAll('[data-view]').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); drawMap(); }; });
  $('#liveFilter').onchange = (e) => { st.filter = e.target.value; drawMap(); drawAreas(); drawCompare(); };
  $('#clearRec').onclick = () => { for (const k of Object.keys(rec)) delete rec[k]; st.filter = 'all'; drawMap(); drawAreas(); drawCompare(); };
  let lastSlow = 0;
  (function loop(t) {
    requestAnimationFrame(loop);
    if (!st.dirty && t - lastSlow < 1000) return;
    if (st.dirty && (st.view === 'live')) drawMap();
    drawAreas();
    if (t - lastSlow > 1000) { lastSlow = t; if (st.view !== 'live') drawMap(); drawCompare(); }
    st.dirty = false;
  })(0);
  addEventListener('resize', () => { frame = null; drawMap(); });

  return {
    onTap,
    setCondition(cond) { st.cond = cond; if (cond !== 'native') st.compareWith = cond; st.lastT = null; st.live.fill(0); st.liveArea.fill(0); st.behavior = '—'; st.dirty = true; },
  };
}
