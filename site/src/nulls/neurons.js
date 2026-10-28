// "Which neurons fire": recorded runs (same scene and noise) under each brain, per behaviour.
import { loadNeurons } from '../data.js';
import { COND, condOptions, htmlBars, LABEL_COLORS, num, pct } from './charts.js';

const $ = (s) => document.querySelector(s);
const BASE = import.meta.env.BASE_URL;
const SCENES = { nearodor: 'Food smell ahead', onfood: 'Standing on sugar', threat: 'Looming threat', default: 'Free exploring' };
const labelColor = new Map();
const colorFor = (l) => { if (!labelColor.has(l)) labelColor.set(l, LABEL_COLORS[labelColor.size % LABEL_COLORS.length]); return labelColor.get(l); };
const sec = (ms) => `${(ms / 1000).toFixed(1)} s`;
let data, A, bg;
const sel = { scene: null, cmp: 'strength', action: null };
const BASELINE = 'native@8';   // same normal brain, different noise seed: how much runs differ by chance
const info = (c) => (c.startsWith('native@') ? { label: 'Normal brain, different noise', color: '#7dd3fc' } : COND[c]);

function pills(el, items, current, onPick) {
  el.innerHTML = items.map(([v, label, color]) => `<button class="pill" aria-pressed="${v === current}" data-v="${v}">${color ? `<i style="background:${color}"></i>` : ''}${label}</button>`).join('');
  el.querySelectorAll('button').forEach((b) => { b.onclick = () => onPick(b.dataset.v); });
}

const run = (cond) => A.runs[`${sel.scene}/${cond}`] || { actions: {}, timeline: [] };
const topAction = (r) => Object.entries(r.actions).sort((a, b) => b[1].ms - a[1].ms)[0];

function render() {
  const nat = run('native'), nul = run(sel.cmp), cn = info(sel.cmp), base = run(BASELINE);
  pills($('#scenes'), Object.keys(SCENES).filter((s) => A.runs[`${s}/native`]).map((s) => [s, SCENES[s]]), sel.scene, (v) => { sel.scene = v; sel.action = null; render(); });
  const has = (c) => !!A.runs[`${sel.scene}/${c}`];
  if (!has(sel.cmp)) sel.cmp = 'strength';
  $('#cmp').innerHTML = condOptions(sel.cmp, has) + (has(BASELINE) ? `<optgroup label="For scale"><option value="${BASELINE}"${sel.cmp === BASELINE ? ' selected' : ''}>${info(BASELINE).label}</option></optgroup>` : '');
  $('#cmp').onchange = () => { sel.cmp = $('#cmp').value; render(); };
  $('#cmpHelp').textContent = sel.cmp === BASELINE ? 'Same normal brain, different random noise: how much two runs differ by chance.' : `Keeps: ${COND[sel.cmp].help}.`;

  const [an, am] = topAction(nat), [un, um] = topAction(nul);
  const bt = base.timeline.length ? topAction(base) : null;
  $('#story').innerHTML = `The <b>normal brain</b> spent most of its time <b>${an}</b> (${sec(am.ms)}). The <b style="color:${cn.color}">${cn.label.toLowerCase()}</b> spent most of its time <b>${un}</b> (${sec(um.ms)}).`
    + (bt && sel.cmp !== BASELINE ? ` <span class="hint">For scale: the normal brain re-run with different noise spent most of its time <b>${bt[0]}</b> (${sec(bt[1].ms)}).</span>` : '');
  const strip = (r, c) => `<div class="hint"><b style="color:${info(c).color}">${info(c).label}</b></div>
    <div class="timeline" role="img" aria-label="${info(c).label} behaviour over time: ${r.timeline.map((x) => x[1]).filter((l, i, a) => l !== a[i - 1]).join(', then ')}">
    ${r.timeline.map((x) => `<div title="${(x[0] / 1000).toFixed(2)} s: ${x[1]}" style="flex:1;background:${colorFor(x[1])}"></div>`).join('')}</div>`;
  $('#timelines').innerHTML = strip(nat, 'native') + strip(nul, sel.cmp) + `<div class="hint">Time runs left to right (${A.secs} s). Colours match the behaviour buttons below.</div>`;

  const total = (l) => (nat.actions[l]?.ms || 0) + (nul.actions[l]?.ms || 0);
  const labels = [...new Set([...Object.keys(nat.actions), ...Object.keys(nul.actions)])].sort((a, b) => total(b) - total(a));
  if (!labels.includes(sel.action)) sel.action = labels.find((l) => nat.actions[l] && nul.actions[l]) || labels[0];
  pills($('#acts'), labels.map((l) => [l, `${l} <span class="note">· ${sec(nat.actions[l]?.ms || 0)} vs ${sec(nul.actions[l]?.ms || 0)}</span>`, colorFor(l)]), sel.action, (v) => { sel.action = v; render(); });

  const a = sel.action, x = nat.actions[a], y = nul.actions[a];
  const vmax = Math.max(x?.topRate[0] || 0, y?.topRate[0] || 0, 1);
  $('#map-null-label').innerHTML = `<span style="color:${cn.color}">${cn.label}</span>`;
  for (const [id, act, c] of [['native', x, 'native'], ['null', y, sel.cmp]]) {
    drawBrain($(`#map-${id}`), act, vmax);
    const text = act ? `${num(act.activeNeurons)} neurons fired while “${a}” (${sec(act.ms)}).` : `This fly never did “${a}” in this run.`;
    $(`#map-${id}-info`).textContent = text;
    $(`#map-${id}`).setAttribute('aria-label', `${info(c).label}: ${text}`);
  }
  if (x && y) {
    const k = 500, s1 = new Set(x.top.slice(0, k)), inter = y.top.slice(0, k).filter((i) => s1.has(i)).length;
    const bx = base.actions[a];
    const scale = bx && sel.cmp !== BASELINE ? (() => { const sb = bx.top.slice(0, k).filter((i) => s1.has(i)).length;
      return ` The normal brain re-run with different noise shares <b>${sb}</b> (${pct(sb / k)}). A shuffled brain only looks different if its overlap is clearly below this.`; })() : '';
    $('#overlap').innerHTML = `Of the 500 busiest neurons during “${a}”, <b>${inter}</b> are the same in the normal brain and the ${cn.label.toLowerCase()} (${pct(inter / k)}).${scale}`;
    const rows = A.superclasses.map((name, i) => ({ label: name.replaceAll('_', ' '), values: [x.superclassRate[i], y.superclassRate[i]] }))
      .filter((r) => Math.max(...r.values) > 0).sort((p, q) => Math.max(...q.values) - Math.max(...p.values)).slice(0, 12);
    $('#scbars').innerHTML = htmlBars(rows, [{ name: 'Normal brain', color: 'var(--nat)' }, { name: cn.label, color: cn.color }], (v) => `${v.toFixed(1)} spikes/s`)
      + '<p class="note">Average firing rate per neuron in each class. Top bar: normal brain; bottom bar: shuffled.</p>';
  } else {
    $('#overlap').textContent = `Only one of the two flies did “${a}”, so there is nothing to match. Pick a behaviour both flies did (both times above zero).`;
    $('#scbars').innerHTML = '';
  }
  renderPaths(nat, nul);
}

function renderPaths(nat, nul) {
  const w = 320, R = 2.3, X = (v) => w / 2 + v / R * w / 2, Y = (v) => w / 2 - v / R * w / 2;
  let s = `<svg viewBox="0 0 ${w} ${w}" width="320" role="img" aria-label="Walking paths seen from above"><circle cx="${w / 2}" cy="${w / 2}" r="${w / 2 - 2}" fill="none" stroke="#2c3446"/>`;
  for (const [r, c] of [[nat, 'native'], [nul, sel.cmp]]) {
    if (!r.timeline.length) continue;
    s += `<polyline fill="none" stroke="${info(c).color}" stroke-width="2.5" points="${r.timeline.map((t) => `${X(t[2]).toFixed(1)},${Y(t[3]).toFixed(1)}`).join(' ')}"/>`;
  }
  $('#traj').innerHTML = s + `</svg><p class="note">Seen from above. White: normal brain; coloured: shuffled. Both start at the same spot.</p>`;
}

function drawBrain(canvas, act, vmax) {
  const dpr = Math.min(devicePixelRatio, 2), W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
  canvas.width = W; canvas.height = H;
  if (bg.w !== W || bg.h !== H) bg.render(W, H);
  const ctx = canvas.getContext('2d'), s = data.soma, f = bg.frame(W, H);
  ctx.drawImage(bg.canvas, 0, 0);
  if (!act) return;
  ctx.globalCompositeOperation = 'lighter';
  for (let j = act.top.length - 1; j >= 0; j--) {
    const i = act.top[j];
    if (!Number.isFinite(s[i * 3])) continue;
    const v = Math.min(1, act.topRate[j] / vmax);
    ctx.fillStyle = `hsla(${40 - 40 * v}, 100%, ${50 + 25 * v}%, ${0.4 + 0.6 * v})`;
    ctx.beginPath(); ctx.arc((s[i * 3] - f.x0) * f.k, (s[i * 3 + 1] - f.y0) * f.k, (1.2 + 3.5 * Math.sqrt(v)) * dpr, 0, 6.283); ctx.fill();
  }
  ctx.globalCompositeOperation = 'source-over';
}

function buildBackground() {
  const s = data.soma;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < data.N; i++) if (Number.isFinite(s[i * 3])) { x0 = Math.min(x0, s[i * 3]); x1 = Math.max(x1, s[i * 3]); y0 = Math.min(y0, s[i * 3 + 1]); y1 = Math.max(y1, s[i * 3 + 1]); }
  bg = { canvas: document.createElement('canvas'), w: 0, h: 0,
    frame(W, H) { const k = 0.94 * Math.min(W / (x1 - x0), H / (y1 - y0)); return { k, x0: x0 - (W / k - (x1 - x0)) / 2, y0: y0 - (H / k - (y1 - y0)) / 2 }; },
    render(W, H) {
      this.canvas.width = W; this.canvas.height = H; this.w = W; this.h = H;
      const c = this.canvas.getContext('2d'), f = this.frame(W, H);
      c.fillStyle = '#05070c'; c.fillRect(0, 0, W, H); c.fillStyle = 'rgba(140,160,200,.14)';
      for (let i = 0; i < data.N; i++) if (Number.isFinite(s[i * 3])) c.fillRect((s[i * 3] - f.x0) * f.k, (s[i * 3 + 1] - f.y0) * f.k, 1, 1);
    } };
}

async function main() {
  try {
    [data, A] = await Promise.all([loadNeurons(), fetch(`${BASE}data/nulls/actions.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })]);
  } catch (e) { $('#actions').innerHTML = `<p class="warn">Recorded runs are not available yet (${e.message}).</p>`; return; }
  buildBackground();
  sel.scene = Object.keys(SCENES).find((s) => A.runs[`${s}/native`]);
  $('#actions-meta').textContent = `Each run: one fly, ${A.secs} s, same start for every brain. Shuffled brains use noise seed 7 like the normal brain; the “different noise” runs show how much two normal runs differ by chance. Each shuffled brain is one random draw. Single runs illustrate differences; they do not prove them.`;
  render();
  addEventListener('resize', render);
}
main();
