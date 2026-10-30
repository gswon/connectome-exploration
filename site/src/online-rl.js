// RL training dashboard: fetch site/public/data/online_rl/{index.json,<run>.json} (written by
// scripts/14_export_online_rl.py) and render return / TD-error / gain charts via src/nulls/charts.js's
// linLines. Polls on an interval for live monitoring (see online-rl.html's "Live updates" note on what
// that requires -- npm run dev + scripts/14_export_online_rl.py --watch, not vite preview).
//
// Also talks to scripts/15_control_server.py (localhost:8787, stdlib http.server, started separately)
// to list environments and start/stop training runs from the browser. If that server isn't reachable,
// the "Start a run" panel degrades to showing the equivalent CLI command -- the dashboard is a
// convenience layer over the CLI/CSV/checkpoint files, never a hard requirement to train.
import { linLines, num } from './nulls/charts.js';

const BASE = import.meta.env.BASE_URL;
const CONTROL = 'http://127.0.0.1:8787';
const $ = (s) => document.querySelector(s);
const sel = { run: null, data: null, lastFetch: 0 };
const cmp = { a: null, b: null, dataA: null, dataB: null };
let pollTimer = null;
let runIndex = [];
let activeRunName = null;

async function fetchJSON(path) {
  const r = await fetch(`${BASE}data/online_rl/${path}?t=${Date.now()}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function control(path, opts) {
  const r = await fetch(`${CONTROL}${path}`, opts);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  return body;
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

// ---------------- single-run monitor ----------------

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
    <tr><th>epoch</th><td>${d.epoch ? d.epoch[last] : '–'}${s.epochs ? ` of ${s.epochs}` : ''}</td></tr>
    <tr><th>episodes logged</th><td>${num(ep.length)}${s.episodes ? ` of ${num(s.episodes)}` : ''}</td></tr>
    <tr><th>mean return, last fifth</th><td>${s.mean_return_last_fifth?.toFixed(3) ?? '–'}</td></tr>
    <tr><th>latest gain range</th><td>${d.gain_min[last]?.toFixed(3)} – ${d.gain_max[last]?.toFixed(3)}</td></tr>
    <tr><th>total wall-clock</th><td>${s.total_seconds ? `${(s.total_seconds / 60).toFixed(1)} min` : `${(d.cumulative_seconds[last] / 60).toFixed(1)} min so far`}</td></tr>
    ${s.checkpoint_dir ? `<tr><th>checkpoints</th><td><code>${s.checkpoint_dir}/</code></td></tr>` : ''}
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
    $('#updated').textContent = `Could not load ${name}: ${e.message}. If you just started this run from ` +
      `the panel above, it won't appear here until scripts/14_export_online_rl.py (or --watch) exports it.`;
  }
}

function schedulePoll() {
  clearInterval(pollTimer);
  if ($('#live').checked) pollTimer = setInterval(() => sel.run && loadRun(sel.run), 3000);
}

function populateRunSelects(index) {
  const opts = index.map((r) => `<option value="${r.name}">${r.name} (${r.episodes} episodes${r.env ? `, ${r.env}` : ''})</option>`).join('');
  $('#run').innerHTML = opts;
  $('#runA').innerHTML = opts;
  $('#runB').innerHTML = opts;
  if (index.length > 1) $('#runB').value = index[1].name;
}

async function refreshRunIndex() {
  try {
    runIndex = await fetchJSON('index.json');
  } catch {
    runIndex = [];
  }
  if (!runIndex.length) {
    $('#empty').hidden = false;
    $('#run').innerHTML = '<option>no runs exported</option>';
    return;
  }
  populateRunSelects(runIndex);
  $('#runHelp').textContent = `${runIndex.length} run(s) found under results/online_rl/.`;
}

// ---------------- start-a-run panel ----------------

async function initStartPanel() {
  try {
    const envs = await control('/envs');
    $('#envPick').innerHTML = envs.map((e, i) => `<option value="${i}">${e.label}</option>`).join('');
    const showHelp = () => { $('#envHelp').textContent = envs[$('#envPick').value].env; };
    $('#envPick').addEventListener('change', showHelp);
    showHelp();
    $('#startPanel').hidden = false;
    $('#cliFallback').hidden = true;
    $('#serverHelp').textContent = 'Control server reachable.';

    $('#startBtn').addEventListener('click', async () => {
      const preset = envs[$('#envPick').value];
      $('#startBtn').disabled = true;
      $('#trainStatus').textContent = 'Starting…';
      try {
        const body = {
          env: preset.env, use_cx: preset.use_cx, k_steps: preset.k_steps, max_steps: preset.max_steps,
          epochs: Number($('#epochs').value), episodes_per_epoch: Number($('#episodesPerEpoch').value),
        };
        if ($('#runName').value.trim()) body.run_name = $('#runName').value.trim();
        if ($('#resumeFrom').value.trim()) body.resume_from = $('#resumeFrom').value.trim();
        const res = await control('/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        activeRunName = res.run_name;
        $('#trainStatus').textContent = `Training "${res.run_name}" started (pid ${res.pid}). Run ` +
          `scripts/14_export_online_rl.py --watch in another terminal to see it appear in Monitor/Compare below.`;
        $('#stopBtn').disabled = false;
        pollTrainStatus();
      } catch (e) {
        $('#trainStatus').textContent = `Could not start: ${e.message}`;
      } finally {
        $('#startBtn').disabled = false;
      }
    });
    $('#stopBtn').addEventListener('click', async () => {
      if (!activeRunName) return;
      await control(`/stop?run=${encodeURIComponent(activeRunName)}`, { method: 'POST' }).catch(() => {});
      $('#stopBtn').disabled = true;
    });
  } catch {
    $('#startPanel').hidden = true;
    $('#cliFallback').hidden = false;
    $('#serverHelp').textContent = 'Control server not reachable.';
  }
}

async function pollTrainStatus() {
  if (!activeRunName) return;
  try {
    const st = await control(`/status?run=${encodeURIComponent(activeRunName)}`);
    if (st.latest_episode != null) {
      $('#trainStatus').textContent = `"${activeRunName}": ${st.running ? 'running' : 'finished'}, ` +
        `epoch ${st.latest_epoch}, episode ${st.latest_episode}, last return ${st.latest_return?.toFixed(2)}.`;
    }
    if (!st.running) { $('#stopBtn').disabled = true; return; }
  } catch { /* server may have restarted; stop polling quietly */ return; }
  setTimeout(pollTrainStatus, 3000);
}

// ---------------- compare panel ----------------

function rollingSeries(d, field, window, color, label) {
  return { name: label, xs: d.episode, ys: rollingMean(d[field], window).map((v) => v ?? NaN), color, bold: true };
}

function renderCompare() {
  const { dataA, dataB } = cmp;
  if (!dataA || !dataB) {
    $('#compareCharts').hidden = true;
    $('#compareEmpty').hidden = false;
    return;
  }
  $('#compareEmpty').hidden = true;
  $('#compareCharts').hidden = false;
  const [colorA, colorB] = ['var(--acc)', '#5aa9ff'];
  const wA = Math.max(3, Math.floor(dataA.episode.length / 20));
  const wB = Math.max(3, Math.floor(dataB.episode.length / 20));

  $('#cmp-return').innerHTML = linLines(
    [rollingSeries(dataA, 'total_reward', wA, colorA, cmp.a), rollingSeries(dataB, 'total_reward', wB, colorB, cmp.b)],
    { xlabel: 'episode', ylabel: 'return', zeroLine: 0 },
  ) + legend([[cmp.a, colorA], [cmp.b, colorB]]);
  $('#cmp-td').innerHTML = linLines(
    [rollingSeries(dataA, 'mean_abs_td_error', wA, colorA, cmp.a), rollingSeries(dataB, 'mean_abs_td_error', wB, colorB, cmp.b)],
    { xlabel: 'episode', ylabel: '|TD error|' },
  ) + legend([[cmp.a, colorA], [cmp.b, colorB]]);
  $('#cmp-gain').innerHTML = linLines(
    [rollingSeries(dataA, 'gain_mean', wA, colorA, cmp.a), rollingSeries(dataB, 'gain_mean', wB, colorB, cmp.b)],
    { xlabel: 'episode', ylabel: 'gain g_i', zeroLine: 1.0 },
  ) + legend([[cmp.a, colorA], [cmp.b, colorB]]);

  const row = (label, fn) => `<tr><th>${label}</th><td>${fn(dataA)}</td><td>${fn(dataB)}</td></tr>`;
  const lastFifthReturn = (d) => d.summary?.mean_return_last_fifth?.toFixed(3) ?? '–';
  const episodes = (d) => num(d.episode.length);
  const wallClock = (d) => d.summary?.total_seconds ? `${(d.summary.total_seconds / 60).toFixed(1)} min` : '–';
  const gainRange = (d) => `${d.gain_min[d.gain_min.length - 1]?.toFixed(3)} – ${d.gain_max[d.gain_max.length - 1]?.toFixed(3)}`;
  $('#cmp-summary').innerHTML = `<table>
    <tr><th></th><th>${cmp.a}</th><th>${cmp.b}</th></tr>
    ${row('environment', (d) => d.summary?.env ?? '–')}
    ${row('episodes logged', episodes)}
    ${row('mean return, last fifth', lastFifthReturn)}
    ${row('final gain range', gainRange)}
    ${row('total wall-clock', wallClock)}
  </table>`;
}

async function loadCompareSide(side, name) {
  cmp[side] = name;
  cmp[`data${side.toUpperCase()}`] = null;
  if (!name) { renderCompare(); return; }
  try {
    cmp[`data${side.toUpperCase()}`] = await fetchJSON(`${name}.json`);
  } catch { /* leave null, renderCompare shows the empty state */ }
  renderCompare();
}

// ---------------- init ----------------

async function init() {
  await refreshRunIndex();
  if (runIndex.length) {
    $('#run').addEventListener('change', (e) => loadRun(e.target.value));
    $('#live').addEventListener('change', schedulePoll);
    await loadRun(runIndex[0].name);
    schedulePoll();
  }
  $('#runA').addEventListener('change', (e) => loadCompareSide('a', e.target.value));
  $('#runB').addEventListener('change', (e) => loadCompareSide('b', e.target.value));
  if (runIndex.length) await loadCompareSide('a', runIndex[0].name);
  if (runIndex.length > 1) await loadCompareSide('b', runIndex[1].name);
  await initStartPanel();
}

init().catch((e) => { $('#runHelp').textContent = `Failed to load: ${e.message}`; });
