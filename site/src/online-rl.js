// RL training dashboard: fetch site/public/data/online_rl/{index.json,<run>.json} (written by
// scripts/14_export_online_rl.py) and render return / TD-error / gain charts via src/nulls/charts.js's
// linLines. Polls on an interval for live monitoring (see online-rl.html's "Live updates" note on what
// that requires -- npm run dev + scripts/14_export_online_rl.py --watch, not vite preview).
import { linLines, num } from './nulls/charts.js';

const BASE = import.meta.env.BASE_URL;
const $ = (s) => document.querySelector(s);
const sel = { run: null, data: null, lastFetch: 0 };
let pollTimer = null;

async function fetchJSON(path) {
  const r = await fetch(`${BASE}data/online_rl/${path}?t=${Date.now()}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

function rollingMean(ys, window) {
  if (ys.length < window) return ys.map(() => null);
  const out = new Array(ys.length).fill(null);
  let acc = 0;
  for (let i = 0; i < ys.length; i++) {
    acc += ys[i];
    if (i >= window) acc -= ys[i - window];
    if (i >= window - 1) out[i] = acc / window;
  }
  return out;
}

// reuses nulls.css's existing .legend/.legend i classes (already used elsewhere on the site)
const legend = (items) => `<div class="legend">${items.map(([label, color]) =>
  `<span><i style="background:${color}"></i>${label}</span>`).join('')}</div>`;

function renderCharts(d) {
  const ep = d.episode;
  const window = Math.max(3, Math.floor(ep.length / 20));

  $('#chart-return').innerHTML = linLines(
    [
      { name: 'return', xs: ep, ys: d.total_reward, color: '#b4bdcf' },
      { name: 'rolling mean', xs: ep, ys: rollingMean(d.total_reward, window).map((v) => v ?? NaN), color: 'var(--acc)', bold: true },
    ],
    { xlabel: 'episode', ylabel: 'return', zeroLine: 0 },
  ) + legend([[`episode return`, '#b4bdcf'], [`rolling mean (w=${window})`, 'var(--acc)']]);
  $('#chart-td').innerHTML = linLines(
    [
      { name: '|TD error|', xs: ep, ys: d.mean_abs_td_error, color: '#b4bdcf' },
      { name: 'rolling mean', xs: ep, ys: rollingMean(d.mean_abs_td_error, window).map((v) => v ?? NaN), color: 'var(--acc)', bold: true },
    ],
    { xlabel: 'episode', ylabel: '|TD error|' },
  ) + legend([['mean |TD error| / episode', '#b4bdcf'], [`rolling mean (w=${window})`, 'var(--acc)']]);
  $('#chart-gain').innerHTML = linLines(
    [{ name: 'gain mean', xs: ep, ys: d.gain_mean, color: 'var(--acc)', bold: true }],
    {
      xlabel: 'episode', ylabel: 'gain g_i', zeroLine: 1.0,
      band: ep.map((x, i) => ({ x, lo: d.gain_min[i], hi: d.gain_max[i], color: 'var(--acc)' })),
    },
  ) + legend([['gain mean', 'var(--acc)'], ['gain min-max range', 'rgba(255,179,71,.35)'], ['native (gain=1)', '#52514e']]);

  const s = d.summary || {};
  const last = ep.length - 1;
  $('#summary').innerHTML = `<table>
    <tr><th>environment</th><td>${s.env ?? '(in progress, no summary.json yet)'}</td></tr>
    <tr><th>episodes logged</th><td>${num(ep.length)}${s.episodes ? ` of ${num(s.episodes)}` : ''}</td></tr>
    <tr><th>mean return, last fifth</th><td>${s.mean_return_last_fifth?.toFixed(3) ?? '–'}</td></tr>
    <tr><th>latest gain range</th><td>${d.gain_min[last]?.toFixed(3)} – ${d.gain_max[last]?.toFixed(3)}</td></tr>
    <tr><th>total wall-clock</th><td>${s.total_seconds ? `${(s.total_seconds / 60).toFixed(1)} min` : `${(d.cumulative_seconds[last] / 60).toFixed(1)} min so far`}</td></tr>
  </table>`;
}

function render() {
  if (!sel.data || !sel.data.episode.length) {
    $('#charts').hidden = true;
    $('#empty').hidden = false;
    return;
  }
  $('#empty').hidden = true;
  $('#charts').hidden = false;
  renderCharts(sel.data);
  $('#updated').textContent = `Updated ${new Date(sel.lastFetch).toLocaleTimeString()}.`;
}

async function loadRun(name) {
  sel.run = name;
  try {
    const json = await fetchJSON(`${name}.json`);
    sel.data = json;
    sel.lastFetch = Date.now();
    render();
  } catch (e) {
    $('#updated').textContent = `Could not load ${name}: ${e.message}`;
  }
}

function schedulePoll() {
  clearInterval(pollTimer);
  if ($('#live').checked) pollTimer = setInterval(() => sel.run && loadRun(sel.run), 3000);
}

async function init() {
  let index;
  try {
    index = await fetchJSON('index.json');
  } catch {
    index = [];
  }
  if (!index.length) {
    $('#empty').hidden = false;
    $('#run').innerHTML = '<option>no runs exported</option>';
    return;
  }
  $('#run').innerHTML = index.map((r) => `<option value="${r.name}">${r.name} (${r.episodes} episodes${r.env ? `, ${r.env}` : ''})</option>`).join('');
  $('#run').addEventListener('change', (e) => loadRun(e.target.value));
  $('#live').addEventListener('change', schedulePoll);
  $('#runHelp').textContent = `${index.length} run(s) found under results/online_rl/.`;
  await loadRun(index[0].name);
  schedulePoll();
}

init().catch((e) => { $('#runHelp').textContent = `Failed to load: ${e.message}`; });
