// Live three-cue lab: choose an experiment, a wiring and an intervention for up to two flies, then
// watch MuJoCo and the spiking connectome run the archived protocol in this browser.
import * as THREE from 'three';
import { createArena } from '../three-cue-arena.js';
import { readNeurons } from '../connectome-data.js';
import { cues, loomCues, pursuitCues, protocol, matchedBlank, validState } from '../three-cue-protocol.js';

const ROOT = new URL('../', location.href).href; // the demo server's root
const $ = selector => document.querySelector(selector);
const COLORS = ['#f0a35e', '#6cb8ff'];

const CUE_INFO = {
  loom: ['Three-cue assay', 'Looming threat', 'Two seconds to settle, then a dark sphere approaches from a ±34° bearing over 700 ms and holds for 300 ms. Endpoint: peak thorax height in the next second, against the matched blank.'],
  female: ['Three-cue assay', 'Female decoy', 'A stationary female appears 0.7 cm away at a ±34° bearing (the sign follows seed parity). Endpoint: horizontal distance gained toward her in one second.'],
  food: ['Three-cue assay', 'Food odour', 'Vinegar odour switches on at the fixed arena point (2 cm, 0 cm), σ = 0.9 cm. Endpoint: distance gained toward the source in one second.'],
  blank: ['Three-cue assay', 'Blank', 'No stimulus. The matched control for loom, female and food.'],
  pulse: ['Vinegar benchmark', 'Vinegar pulse', 'Four seconds of baseline, a three-second bilateral antennal pulse, then three seconds of recovery. Readout: γ Kenyon cells (Aragon et al. 2022, Figure 6).'],
  pulseBlank: ['Vinegar benchmark', 'Pulse blank', 'The same ten seconds at odour strength 0.'],
  expansion: ['Looming benchmark', 'Expanding disk', 'Open-loop retinal screen on 50% grey. Two-second hold, a dark disk expands from 5° to 90° (r/v = 40 ms), then holds for two seconds. Readout: LPLC2 (Klapoetke et al. 2017).'],
  contraction: ['Looming benchmark', 'Contracting disk', 'The expansion trajectory reversed, from 90° to 5°.'],
  luminance: ['Looming benchmark', 'Luminance control', 'A stationary 60° aperture dims uniformly, following the luminance of the expanding disk.'],
  loomBlank: ['Looming benchmark', 'Looming blank', 'A grey screen for the same duration.'],
  moving: ['Pursuit benchmark', 'Moving target', 'A 28° dark disk sweeps a 75° arc at 75°/s and returns over two seconds. Readout: LC10a (Hindmarsh Sten et al. 2021). The courtship proxy drives pC1 at 100 Hz.'],
  pursuitBlank: ['Pursuit benchmark', 'Pursuit blank', 'A grey screen for the same duration.'],
};
const STATES = { baseline: 'Baseline', courtshipProxy: 'Courtship proxy (pC1 at 100 Hz)' };
const GROUPS = [
  ['all', 'All neurons', () => true],
  ['LPLC2', 'LPLC2 · looming detectors', (t) => t === 'LPLC2'],
  ['GF', 'Giant fibre DNp01 · escape', (t) => t === 'DNp01'],
  ['LC10a', 'LC10a · small moving targets', (t) => t === 'LC10a'],
  ['pC1', 'pC1 · courtship state', (t) => /^pC1_/.test(t)],
  ['ORN', 'Olfactory receptor neurons', (t) => /^ORN_/.test(t)],
  ['KCg', 'γ Kenyon cells', (t) => /^KCg(?:-|$)/.test(t)],
  ['MBON', 'Mushroom-body output neurons', (t, c) => c === 'MBON'],
  ['DN', 'Descending neurons', (t, c, s) => s === 'descending_neuron'],
  ['silenced', 'Silenced cells (each fly)', null],
];
const METRICS = {
  height: ['Thorax height (cm)', f => f.center[2]],
  gain: ['Distance gained toward target (cm)', null],
  distance: ['Distance to target (cm)', null],
  speed: ['Ground speed (cm/s)', null],
  yawRate: ['Yaw velocity (°/s, + = left)', null],
};
const defaultMetric = cue => ['female', 'food'].includes(cue) ? 'gain' : [...pursuitCues].includes(cue) ? 'yawRate'
  : ['loom', ...loomCues].includes(cue) ? 'height' : 'speed';
const defaultGroup = cue => ({ loom: 'GF', female: 'LC10a', food: 'ORN', blank: 'all', pulse: 'KCg', pulseBlank: 'KCg',
  moving: 'LC10a', pursuitBlank: 'LC10a' })[cue] || 'LPLC2';

let catalog, meta, neurons, eyeMap, bodyIndex, groupIndices = {};
const uploads = { wirings: [], masks: [] };
const lanes = [0, 1].map(id => ({
  id, worker: null, loaded: null, arena: null, extras: null, config: null, info: null, frame: null,
  series: [], bins: [], lastCounts: null, silenced: [], state: 'idle', running: false,
  view: $(`.view[data-lane="${id}"]`), form: $(`.lane-config[data-lane="${id}"]`),
}));
let paused = false;
window.threeCueLab = { lanes }; // read-only handle for scripted checks

// ---------- page setup ----------
function setStatus(text, error = false) {
  $('#status').textContent = text;
  $('#status').classList.toggle('error', error);
}

async function getJSON(path) {
  const response = await fetch(new URL(path, ROOT));
  if (!response.ok) throw Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function option(value, label, selected = false) {
  const o = document.createElement('option');
  o.value = value; o.textContent = label; o.selected = selected;
  return o;
}

function fillCueSelect() {
  const select = $('#cue');
  const groups = new Map();
  for (const cue of cues) {
    const [group, label] = CUE_INFO[cue];
    if (!groups.has(group)) { const g = document.createElement('optgroup'); g.label = group; groups.set(group, g); select.append(g); }
    groups.get(group).append(option(cue, label, cue === 'loom'));
  }
}

function fillLaneSelects() {
  for (const lane of lanes) {
    const wiring = lane.form.querySelector('.wiring'), mask = lane.form.querySelector('.mask');
    const keep = [wiring.value, mask.value];
    wiring.replaceChildren(...catalog.wirings.map(w => option(w.id, w.label)),
      ...uploads.wirings.map(w => option(w.id, w.label)));
    const groups = new Map();
    mask.replaceChildren();
    for (const m of [...catalog.masks, ...uploads.masks]) {
      if (!groups.has(m.group)) { const g = document.createElement('optgroup'); g.label = m.group; groups.set(m.group, g); mask.append(g); }
      groups.get(m.group).append(option(m.id, m.label));
    }
    if ([...wiring.options].some(o => o.value === keep[0])) wiring.value = keep[0];
    else if (lane.id === 1 && [...wiring.options].some(o => o.value === 'global')) wiring.value = 'global';
    if ([...mask.options].some(o => o.value === keep[1])) mask.value = keep[1];
  }
  updateForm();
}

function laneCue(lane) {
  const cue = $('#cue').value;
  return lane.id === 1 && lane.form.querySelector('.cue-mode').value === 'blank' ? matchedBlank(cue) : cue;
}

function updateForm() {
  const cue = $('#cue').value;
  $('#cue-note').textContent = CUE_INFO[cue][2];
  for (const lane of lanes) {
    const state = lane.form.querySelector('.state'), current = state.value || 'baseline';
    const allowed = Object.keys(STATES).filter(s => validState(laneCue(lane), s));
    state.replaceChildren(...allowed.map(s => option(s, STATES[s], s === current)));
    state.disabled = allowed.length < 2;
    const wiring = findWiring(lane.form.querySelector('.wiring').value), mask = findMask(lane.form.querySelector('.mask').value);
    lane.form.querySelector('.lane-note').textContent = [wiring?.note, mask?.note].filter(Boolean).join(' ');
  }
  const compare = $('#compare').checked;
  lanes[1].form.querySelector('.lane-fields').hidden = !compare;
  lanes[1].view.hidden = !compare;
  if (compare && catalog) ensureArena(lanes[1]);
  $('.brain-map[data-lane="1"]').hidden = !compare;
  drawCharts();
}

function cueChanged() {
  const cue = $('#cue').value;
  $('#metric').value = defaultMetric(cue);
  $('#group').value = defaultGroup(cue);
  updateForm();
}

const findWiring = id => [...catalog.wirings, ...uploads.wirings].find(w => w.id === id);
const findMask = id => [...catalog.masks, ...uploads.masks].find(m => m.id === id);

async function setup() {
  fillCueSelect();
  for (const [id, [label]] of Object.entries(METRICS)) $('#metric').append(option(id, label));
  for (const [id, label] of GROUPS) $('#group').append(option(id, label));
  if (!crossOriginIsolated) {
    setStatus('This page needs cross-origin isolation for the shared WebAssembly memory. Open it through ' +
      'scripts/serve_three_cue_demo.py, which sends the required headers.', true);
    $('#run').disabled = true;
    return;
  }
  try {
    let neuronBuffer, mapJson;
    [catalog, meta, neuronBuffer, mapJson] = await Promise.all([
      getJSON('api/lab/catalog'), getJSON('data/meta.json'),
      fetch(new URL('data/neurons.bin', ROOT)).then(r => { if (!r.ok) throw Error('neurons.bin unavailable'); return r.arrayBuffer(); }),
      getJSON('vision/flyvis_map.json'),
    ]);
    neurons = readNeurons(neuronBuffer, meta.N);
    eyeMap = mapJson;
  } catch (error) {
    setStatus('Could not load the lab catalog: ' + error.message, true);
    return;
  }
  bodyIndex = new Map();
  neurons.bodyIds.forEach((id, i) => bodyIndex.set(String(id), i));
  const groups = Object.fromEntries(GROUPS.filter(g => g[2] && g[0] !== 'all').map(([id]) => [id, []]));
  for (let i = 0; i < meta.N; i++) {
    const type = meta.types[i] || '', cls = meta.classes[neurons.cls[i]], sc = meta.superclasses[neurons.sc[i]];
    for (const [id, , test] of GROUPS) if (groups[id] && test(type, cls, sc)) groups[id].push(i);
  }
  groupIndices = Object.fromEntries(Object.entries(groups).map(([id, list]) => [id, Int32Array.from(list)]));
  fillLaneSelects();
  cueChanged();
  for (const lane of lanes) {
    lane.form.querySelectorAll('select').forEach(s => s.addEventListener('change', updateForm));
    lane.view.querySelector('.reset-camera').onclick = () => lane.arena?.reset();
  }
  $('#cue').addEventListener('change', cueChanged);
  $('#compare').addEventListener('change', updateForm);
  $('#metric').addEventListener('change', drawCharts);
  $('#group').addEventListener('change', drawCharts);
  $('#upload-graph').addEventListener('change', uploadGraph);
  $('#upload-mask').addEventListener('change', uploadMask);
  $('#run').onclick = runAll;
  $('#pause').onclick = togglePause;
  $('#step').onclick = () => {
    paused = true;
    $('#pause').textContent = 'Resume';
    for (const lane of activeLanes()) if (lane.running) lane.worker.postMessage({ type: 'step' });
  };
  $('#stop').onclick = stopAll;
  const resized = new ResizeObserver(() => { drawCharts(); drawBrains(true); drawEyes(); });
  for (const element of [$('#panels'), ...document.querySelectorAll('.brain-map')]) resized.observe(element);
  for (const lane of lanes) lane.view.querySelector('.sub').textContent = 'Choose an experiment and press Run.';
  setStatus(`Ready. ${catalog.wirings.length} wirings and ${catalog.masks.length} interventions available.\n` +
    'The first run downloads about 95 MB of connectome, eye and body data.');
  // Start the 3D view while the user chooses.
  ensureArena(lanes[0]);
}

// ---------- user wirings and masks ----------
async function uploadGraph(event) {
  const files = [...event.target.files];
  event.target.value = '';
  if (!files.length) return;
  const draw = { weights: null, partners: null };
  for (const file of files) {
    if (file.name.endsWith('.dst.u32')) draw.partners = await file.arrayBuffer();
    else if (file.name.endsWith('.u16')) draw.weights = await file.arrayBuffer();
    else { setStatus(`${file.name}: expected .u16 weights or .dst.u32 partners.`, true); return; }
  }
  const E = meta.edges;
  if (draw.weights && draw.weights.byteLength !== 2 * E) { setStatus(`Weight file holds ${draw.weights.byteLength / 2} edges; the native graph has ${E}.`, true); return; }
  if (draw.partners && draw.partners.byteLength !== 4 * E) { setStatus(`Partner file holds ${draw.partners.byteLength / 4} edges; the native graph has ${E}.`, true); return; }
  const name = files[0].name.replace(/\.(u16|dst\.u32)$/, '');
  const id = 'upload:' + uploads.wirings.length;
  uploads.wirings.push({ id, label: `${name} (uploaded)`, draw,
    note: `Uploaded ${[draw.weights && 'weights', draw.partners && 'partners'].filter(Boolean).join(' and ')}. Native values fill the rest.` });
  fillLaneSelects();
  lanes[0].form.querySelector('.wiring').value = id;
  updateForm();
  setStatus(`Added wiring “${name}”.`);
}

async function uploadMask(event) {
  const [file] = event.target.files;
  event.target.value = '';
  if (!file) return;
  try {
    const mask = JSON.parse(await file.text());
    if (!/^[A-Za-z0-9_]+$/.test(mask.name) || !Array.isArray(mask.body_ids) || !mask.body_ids.length) throw Error('Expected a name of letters, digits or _ and a nonempty body_ids list');
    const missing = mask.body_ids.filter(id => !bodyIndex.has(String(id)));
    if (missing.length) throw Error(`${missing.length} body IDs are not in the connectome, for example ${missing[0]}`);
    if (new Set(mask.body_ids.map(String)).size !== mask.body_ids.length) throw Error('Duplicate body IDs');
    const id = 'upload:' + uploads.masks.length;
    uploads.masks.push({ id, label: `${mask.name} · ${mask.body_ids.length} cells (uploaded)`, group: 'Uploaded', mask: { name: mask.name, body_ids: mask.body_ids } });
    fillLaneSelects();
    lanes[0].form.querySelector('.mask').value = id;
    updateForm();
    setStatus(`Added intervention “${mask.name}”.`);
  } catch (error) {
    setStatus(`${file.name}: ${error.message}`, true);
  }
}

// ---------- running ----------
const activeLanes = () => lanes.filter(lane => lane.id === 0 || $('#compare').checked);

function ensureWorker(lane) {
  if (lane.worker) return lane.loaded;
  lane.worker = new Worker(new URL('./sim.worker.js', import.meta.url), { type: 'module' });
  lane.loaded = new Promise((resolve, reject) => {
    lane.worker.onmessage = ({ data }) => {
      if (data.type === 'loaded') resolve();
      else if (data.type === 'error' && !lane.running) reject(Error(data.message));
      onWorker(lane, data);
    };
    lane.worker.onerror = event => { reject(Error(event.message)); onWorker(lane, { type: 'error', message: event.message || 'Worker failed' }); };
  });
  lane.worker.postMessage({ type: 'init', base: ROOT });
  return lane.loaded;
}

// A standing fly from a recorded trial, shown until the first simulated frame arrives.
let previewPose;
const loadPreviewPose = () => previewPose ??= fetch(new URL('lab-pose.json', ROOT))
  .then(r => r.ok ? r.json() : null).catch(() => null);

function showPreview(lane) {
  loadPreviewPose().then(pose => {
    if (!pose || lane.frame || !lane.arena) return;
    lane.arena.draw(pose);
    if (!lane.config) lane.view.querySelector('.sub').textContent = 'Standing fly preview. Choose an experiment and press Run.';
  });
}

async function ensureArena(lane) {
  if (lane.arena || lane.arenaPending) return lane.arenaPending;
  const canvas = lane.view.querySelector('canvas');
  if (!lane.config) lane.view.querySelector('.sub').textContent = 'Loading the 3D fly and arena…';
  // three.js asks the browser to restore a lost context; redraw once it does.
  canvas.addEventListener('webglcontextlost', () => {
    lane.view.querySelector('.sub').textContent = 'The browser paused the 3D view (WebGL context lost). The simulation continues; the view returns when the browser restores it.';
  });
  canvas.addEventListener('webglcontextrestored', () => {
    setTimeout(() => {
      if (lane.frame) drawLane(lane);
      else showPreview(lane);
      brainCache.clear();
      drawCharts();
      drawBrains(true);
      if (!lane.config) lane.view.querySelector('.sub').textContent = 'Standing fly preview. Choose an experiment and press Run.';
    }, 100);
  });
  lane.arenaPending = createArena(canvas, ROOT, { view: [1.05, -1.3, .75] }).then(arena => {
    lane.arena = arena;
    lane.extras = createExtras(arena);
    if (lane.frame) drawLane(lane);
    else showPreview(lane);
    return arena;
  }).catch(error => { console.warn('3D view unavailable', error); lane.view.querySelector('.sub').textContent = '3D view unavailable: ' + error.message; });
  return lane.arenaPending;
}

function laneConfig(lane) {
  const cue = laneCue(lane), seed = Number($('#seed').value);
  const wiring = findWiring(lane.form.querySelector('.wiring').value);
  const maskEntry = findMask(lane.form.querySelector('.mask').value);
  const state = lane.form.querySelector('.state').value || 'baseline';
  if (!Number.isSafeInteger(seed) || seed < 1) throw Error('The seed must be a positive integer.');
  if (!validState(cue, state)) throw Error('The courtship proxy applies only to pursuit cues.');
  const graph = wiring.draw ? { weights: wiring.draw.weights?.slice(0), partners: wiring.draw.partners?.slice(0) }
    : { weightsUrl: wiring.weights || null, partnersUrl: wiring.partners || null };
  return { lane: lane.id, cue, seed, state, graph, mask: maskEntry.mask, paused,
    wiringLabel: wiring.label, maskLabel: maskEntry.label, wiringId: wiring.id };
}

async function runAll() {
  let configs;
  try { configs = activeLanes().map(lane => [lane, laneConfig(lane)]); }
  catch (error) { setStatus(error.message, true); return; }
  paused = false;
  $('#pause').textContent = 'Pause';
  setStatus('Loading data into the simulation workers…');
  $('#run').disabled = true;
  for (const lane of lanes) { lane.running = false; lane.state = 'idle'; }
  try {
    await Promise.all(configs.map(([lane]) => Promise.all([ensureWorker(lane), ensureArena(lane)])));
  } catch (error) {
    setStatus('Could not start: ' + error.message, true);
    $('#run').disabled = false;
    return;
  }
  for (const [lane, config] of configs) {
    Object.assign(lane, { config, info: null, frame: null, series: [], bins: [], lastCounts: null, running: true, state: 'starting',
      silenced: config.mask.body_ids.map(id => bodyIndex.get(String(id))) });
    lane.extras?.reset();
    lane.worker.postMessage({ type: 'start', config }, [config.graph.weights, config.graph.partners].filter(Boolean));
  }
  $('#pause').disabled = $('#step').disabled = $('#stop').disabled = false;
  $('#run').disabled = false;
  $('#run').textContent = 'Restart';
  updateTimeline();
  drawCharts();
  drawBrains(true);
}

function togglePause() {
  paused = !paused;
  for (const lane of activeLanes()) if (lane.running) lane.worker.postMessage({ type: paused ? 'pause' : 'resume' });
  $('#pause').textContent = paused ? 'Resume' : 'Pause';
}

function stopAll() {
  for (const lane of lanes) if (lane.worker && lane.running) { lane.worker.postMessage({ type: 'stop', lane: lane.id }); lane.running = false; lane.state = 'stopped'; }
  $('#pause').disabled = $('#step').disabled = $('#stop').disabled = true;
  $('#run').textContent = 'Run';
  setStatus('Stopped.');
}

function onWorker(lane, message) {
  switch (message.type) {
    case 'progress':
      if (lane.running || lane.state === 'idle') setStatus(`Fly ${'AB'[lane.id]}: ${message.text}…`);
      break;
    case 'ready':
      lane.info = message;
      lane.state = 'running';
      lane.names = message.bodies;
      if (activeLanes().every(l => l.state !== 'starting')) {
        setStatus('Running. Time 0 s is cue onset; the shaded band is the stimulus window.\n' +
          'Pause, step one millisecond or stop at any time.');
      }
      updateTimeline();
      break;
    case 'frame':
      lane.frame = message;
      recordFrame(lane, message);
      scheduleRender();
      break;
    case 'bin':
      recordBin(lane, message);
      break;
    case 'done':
      lane.running = false;
      lane.state = 'done';
      if (lane.info) lane.info.cutEdges = message.cutEdges;
      if (!lanes.some(l => l.running)) {
        $('#pause').disabled = $('#step').disabled = $('#stop').disabled = true;
        $('#run').textContent = 'Run again';
        setStatus('Trial complete.\n' + summaries());
      }
      scheduleRender();
      break;
    case 'error':
      lane.running = false;
      lane.state = 'failed';
      setStatus(`Fly ${'AB'[lane.id]} stopped: ${message.message}`, true);
      break;
  }
}

// ---------- recordings ----------
function recordFrame(lane, f) {
  const s = lane.series, prev = s.at(-1);
  // Only female and food define a target to approach; a matched blank borrows fly A's.
  const approach = ['female', 'food'].includes(lane.config.cue) ? f.target
    : lane.id === 1 && ['female', 'food'].includes(lanes[0].config?.cue) ? lanes[0].frame?.target : null;
  const target = approach || null;
  const row = { ms: f.ms, height: f.center[2], x: f.center[0], y: f.center[1], yaw: f.yaw, distance: null, gain: null, speed: null, yawRate: null };
  if (target) {
    row.distance = Math.hypot(f.center[0] - target.x, f.center[1] - target.y);
    const atOnset = s.find(r => r.ms >= 0);
    if (f.ms >= 0) row.gain = (atOnset?.distanceAt?.(target) ?? row.distance) - row.distance;
  }
  if (prev && f.ms > prev.ms) {
    const dt = (f.ms - prev.ms) / 1000;
    row.speed = Math.hypot(row.x - prev.x, row.y - prev.y) / dt;
    row.yawRate = Math.atan2(Math.sin(row.yaw - prev.yaw), Math.cos(row.yaw - prev.yaw)) / dt * 180 / Math.PI;
  }
  row.distanceAt = t => Math.hypot(row.x - t.x, row.y - t.y);
  s.push(row);
}

function recordBin(lane, message) {
  const counts = message.counts, rates = { ms: message.ms };
  const scale = 1000 / (lane.info?.binMs || 50);
  let total = 0;
  for (let i = 0; i < counts.length; i++) total += counts[i];
  rates.all = total / counts.length * scale;
  for (const [id, list] of Object.entries(groupIndices)) {
    let sum = 0;
    for (const i of list) sum += counts[i];
    rates[id] = list.length ? sum / list.length * scale : null;
  }
  let silenced = 0;
  for (const i of lane.silenced) silenced += counts[i];
  rates.silenced = lane.silenced.length ? silenced / lane.silenced.length * scale : null;
  lane.bins.push(rates);
  lane.lastCounts = counts;
  lane.brainDirty = true;
  scheduleRender();
}

function windowMean(lane, group, from, to) {
  const rows = lane.bins.filter(b => b.ms - 50 >= from && b.ms <= to && b[group] != null);
  return rows.length ? rows.reduce((sum, b) => sum + b[group], 0) / rows.length : null;
}

function endpoint(lane) {
  const cue = lane.config.cue, s = lane.series;
  const after = s.filter(r => r.ms >= 0 && r.ms <= 1000);
  if (['loom', 'blank'].includes(cue) && after.length) return ['peak thorax height in 1 s', Math.max(...after.map(r => r.height)), 'cm'];
  if (['female', 'food'].includes(cue) || (lane.id === 1 && ['female', 'food'].includes(lanes[0].config?.cue))) {
    const last = after.at(-1);
    if (last?.gain != null) return ['distance gained toward target in 1 s', last.gain, 'cm'];
  }
  if (['pulse', 'pulseBlank'].includes(cue)) {
    const during = windowMean(lane, 'KCg', 0, 3000), before = windowMean(lane, 'KCg', -2000, 0);
    if (during != null && before != null) return ['γ KC rate, pulse minus prior 2 s', during - before, 'spikes/s per cell'];
  }
  if (loomCues.includes(cue)) {
    const p = protocol(cue, 0), value = windowMean(lane, 'LPLC2', p.motionStart, p.motionEnd + 1000);
    if (value != null) return ['mean LPLC2 rate, motion onset to 1 s after', value, 'spikes/s per cell'];
  }
  if (pursuitCues.includes(cue)) {
    const value = windowMean(lane, 'LC10a', 0, 2000);
    if (value != null) return ['mean LC10a rate during the sweep', value, 'spikes/s per cell'];
  }
  return null;
}

function summaries() {
  const lines = [], values = [];
  for (const lane of activeLanes()) {
    if (!lane.config) continue;
    const e = endpoint(lane);
    values.push(e);
    lines.push(`Fly ${'AB'[lane.id]} (${CUE_INFO[lane.config.cue][1]}): ` + (e ? `${e[0]} ${e[1].toFixed(3)} ${e[2]}` : 'no endpoint'));
  }
  if (values.length === 2 && values[0] && values[1] && values[0][0] === values[1][0]) {
    lines.push(`A − B: ${(values[0][1] - values[1][1]).toFixed(3)} ${values[0][2]}. One seed, descriptive only.`);
  }
  return lines.join('\n');
}

// ---------- 3D extras: female decoy, odour, retinal screen, antennal pulse ----------
function radialTexture(inner, outer) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d', { willReadFrequently: true }), g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, inner); g.addColorStop(1, outer);
  ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 128);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function createExtras(arena) {
  const { scene } = arena;
  let female = null, femalePose = null;
  const plume = new THREE.Mesh(new THREE.CircleGeometry(1, 64), new THREE.MeshBasicMaterial({
    map: radialTexture('rgba(170,255,120,1)', 'rgba(170,255,120,0)'), transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, opacity: .55 }));
  const antenna = new THREE.Mesh(new THREE.SphereGeometry(.05, 24, 16), new THREE.MeshBasicMaterial({
    map: radialTexture('rgba(150,230,120,.9)', 'rgba(150,230,120,0)'), transparent: true, depthWrite: false, opacity: .8 }));
  const screen = new THREE.Mesh(new THREE.CircleGeometry(1, 64), new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.DoubleSide, transparent: true, opacity: .92 }));
  const rim = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(
    Array.from({ length: 64 }, (_, i) => new THREE.Vector3(Math.cos(i / 32 * Math.PI), Math.sin(i / 32 * Math.PI), 0))),
  new THREE.LineBasicMaterial({ color: 0xf0a35e }));
  screen.add(rim);
  for (const object of [plume, antenna, screen]) { object.visible = false; scene.add(object); }
  const q = new THREE.Quaternion(), v = new THREE.Vector3(), head = new THREE.Vector3();

  arena.addUpdater(frame => {
    // Female decoy: the male's own standing pose, moved to the decoy's position and heading.
    if (frame.female && !female) {
      female = arena.createFly('f');
      const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), frame.female.yaw - frame.yaw);
      femalePose = Object.entries(frame.bodies).map(([name, [x, y, z, w, qx, qy, qz]]) => {
        const p = new THREE.Vector3(x - frame.center[0], y - frame.center[1], z).applyQuaternion(turn);
        p.x += frame.female.x; p.y += frame.female.y;
        return [name, p, turn.clone().multiply(new THREE.Quaternion(qx, qy, qz, w))];
      });
      for (const [name, p, rot] of femalePose) {
        const body = female.bodies[name];
        if (!body) continue;
        body.position.copy(p); body.quaternion.copy(rot); body.updateMatrix();
      }
    }
    if (female) female.group.visible = !!frame.female;
    // Food odour: a plume of the source's width at the fixed source.
    plume.visible = !!frame.odor;
    if (frame.odor) {
      plume.position.set(frame.odor.x, frame.odor.y, .004);
      plume.scale.setScalar(2 * frame.odor.sigma);
    }
    // Bilateral antennal vinegar pulse.
    const h = frame.bodies.head;
    if (h) head.set(h[0], h[1], h[2]);
    antenna.visible = !!frame.pulse && frame.pulse.strength > 0 && !!h;
    if (antenna.visible) antenna.position.copy(head);
    // Open-loop retinal screen: drawn in the thorax frame at 0.5 cm from the head.
    const s = frame.screen, thorax = frame.bodies.thorax;
    screen.visible = !!s && s.visible && !!thorax;
    if (screen.visible) {
      const luminanceCue = frame.cue === 'luminance', diameter = luminanceCue ? 60 : s.diameter, distance = .5;
      q.set(thorax[4], thorax[5], thorax[6], thorax[3]);
      v.set(Math.cos(s.bearing * Math.PI / 180), Math.sin(s.bearing * Math.PI / 180), 0).applyQuaternion(q);
      screen.position.copy(head).addScaledVector(v, distance);
      screen.lookAt(head);
      screen.scale.setScalar(distance * Math.tan(diameter / 2 * Math.PI / 180));
      screen.material.color.setScalar(s.foreground);
      rim.visible = luminanceCue;
    }
  });
  return {
    reset() {
      if (female) { arena.scene.remove(female.group); female = null; }
      plume.visible = antenna.visible = screen.visible = false;
    },
  };
}

// ---------- drawing ----------
// The 3D views follow every animation frame; plots redraw at most four times a second so that
// the simulation workers keep the CPU.
let renderQueued = false, lastPlots = 0;
function scheduleRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(now => {
    renderQueued = false;
    for (const lane of activeLanes()) if (lane.frame) drawLane(lane);
    updateTimeline();
    const finished = !lanes.some(l => l.running);
    if (now - lastPlots > 250 || finished) {
      lastPlots = now;
      drawCharts();
      drawBrains();
      drawEyes();
    } else setTimeout(scheduleRender, 260);
  });
}

function phaseOf(lane, f) {
  const cue = lane.config.cue, i = lane.info;
  if (!i) return '';
  if (f.ms < 0) return 'Baseline';
  if (i.offsetMs != null && f.ms >= i.offsetMs) return 'Recovery';
  return cue.toLowerCase().includes('blank') ? 'Blank window' : 'Stimulus';
}

function drawLane(lane) {
  const f = lane.frame, c = lane.config, i = lane.info;
  if (!f || !c) return;
  const bodies = {};
  lane.names.forEach((name, k) => { bodies[name] = Array.from(f.bodies.subarray(7 * k, 7 * k + 7)); });
  const frame = { ...f, cue: c.cue, bodies };
  lane.arena?.draw(frame);
  const hud = lane.view;
  hud.querySelector('.title').textContent = `Fly ${'AB'[lane.id]} · ${CUE_INFO[c.cue][1]} · seed ${c.seed}`;
  hud.querySelector('.sub').textContent = `${c.wiringLabel}${i?.fingerprint && c.wiringId !== 'native' ? ' · ' + i.fingerprint : ''} · ${c.maskLabel} · ${STATES[c.state]}`;
  const last = lane.series.at(-1), speed = f.wallMs > 0 ? 1 / f.wallMs : 0;
  const parts = [`${f.ms >= 0 ? '+' : ''}${(f.ms / 1000).toFixed(3)} s`, f.behavior, `thorax ${f.center[2].toFixed(3)} cm`];
  if (last?.distance != null) parts.push(`${last.distance.toFixed(2)} cm to target`);
  if (speed) parts.push(`${speed >= .1 ? speed.toFixed(2) : speed.toFixed(3)}× real time`);
  hud.querySelector('.readout').textContent = parts.join(' · ');
  const badges = [[phaseOf(lane, f), f.ms >= 0 && !c.cue.includes('Blank') && c.cue !== 'blank']];
  if (c.mask.body_ids.length) badges.push([f.ms >= 0 ? `${c.mask.body_ids.length} cells silenced · ${f.cutEdges.toLocaleString()} edges cut` : `${c.mask.body_ids.length} cells silenced at onset`, f.ms >= 0]);
  if (f.pulse) badges.push([`Odour ${f.pulse.strength ? 'on' : 'off'}`, f.pulse.strength > 0]);
  if (f.screen) badges.push([f.screen.visible ? `Disk ${f.screen.diameter.toFixed(0)}° at ${f.screen.bearing.toFixed(0)}°` : 'Grey screen', f.screen.visible]);
  if (f.takeoffs) badges.push([`${f.takeoffs} takeoff${f.takeoffs > 1 ? 's' : ''}`, true]);
  if (lane.state === 'done') badges.push(['Complete', false]);
  hud.querySelector('.badges').replaceChildren(...badges.map(([text, on]) => {
    const span = document.createElement('span'); span.textContent = text; span.className = on ? 'on' : ''; return span;
  }));
}

function timeRange() {
  const infos = activeLanes().map(l => l.info).filter(Boolean);
  if (!infos.length) return null;
  return {
    from: Math.min(...infos.map(i => i.start - i.onset)), to: Math.max(...infos.map(i => i.end - i.onset)),
    windowEnd: Math.max(...infos.map(i => i.offsetMs ?? 1000)),
  };
}

function updateTimeline() {
  const range = timeRange();
  const span = range ? range.to - range.from : 1;
  const x = ms => `${((ms - range.from) / span * 100).toFixed(2)}%`;
  const win = $('.track .window');
  win.hidden = !range;
  if (!range) return;
  win.style.left = x(0);
  win.style.width = `${(range.windowEnd / span * 100).toFixed(2)}%`;
  for (const lane of lanes) {
    const bar = $(`.lane-progress[data-lane="${lane.id}"]`);
    bar.style.width = lane.frame && activeLanes().includes(lane) ? x(lane.frame.ms) : '0';
  }
  $('#time-start').textContent = `${(range.from / 1000).toFixed(1)} s`;
  $('#time-end').textContent = `+${(range.to / 1000).toFixed(1)} s`;
  const now = lanes[0].frame;
  $('#time-now').textContent = now ? `now ${now.ms >= 0 ? '+' : ''}${(now.ms / 1000).toFixed(2)} s · onset at 0 s` + remaining() : '';
}

function remaining() {
  const lane = activeLanes().filter(l => l.running && l.frame?.wallMs).sort((a, b) => b.frame.wallMs - a.frame.wallMs)[0];
  if (!lane) return '';
  const left = (lane.info.end - lane.frame.t) * lane.frame.wallMs / 1000;
  return ` · about ${left > 90 ? Math.round(left / 60) + ' min' : Math.round(left) + ' s'} left`;
}

function chart(canvas, series, { yLabel, range, window: shade }) {
  const ratio = devicePixelRatio || 1, { width, height } = canvas.getBoundingClientRect();
  if (!width) return;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.clearRect(0, 0, width, height);
  const pad = { l: 46, r: 10, t: 8, b: 22 };
  const values = series.flatMap(s => s.points.map(p => p[1])).filter(Number.isFinite);
  ctx.font = '11px system-ui';
  ctx.fillStyle = '#8b98ab';
  if (!range || !values.length) { ctx.fillText('Run a trial to plot ' + yLabel.toLowerCase(), pad.l, height / 2); return; }
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const m = (hi - lo) * .08; lo -= m; hi += m;
  const X = ms => pad.l + (ms - range.from) / (range.to - range.from) * (width - pad.l - pad.r);
  const Y = v => pad.t + (hi - v) / (hi - lo) * (height - pad.t - pad.b);
  ctx.fillStyle = '#f0a35e14';
  ctx.fillRect(X(0), pad.t, X(shade) - X(0), height - pad.t - pad.b);
  ctx.strokeStyle = '#253041'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, height - pad.b); ctx.lineTo(width - pad.r, height - pad.b); ctx.stroke();
  ctx.strokeStyle = '#f0a35e88'; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(X(0), pad.t); ctx.lineTo(X(0), height - pad.b); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#8b98ab'; ctx.textAlign = 'right';
  for (const v of [lo + m, (lo + hi) / 2, hi - m]) ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3), pad.l - 4, Y(v) + 4);
  ctx.textAlign = 'center';
  for (let s = Math.ceil(range.from / 1000); s <= range.to / 1000; s++) ctx.fillText(`${s} s`, X(s * 1000), height - 6);
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.beginPath();
    let started = false;
    for (const [ms, v] of s.points) {
      if (!Number.isFinite(v)) { started = false; continue; }
      if (started) ctx.lineTo(X(ms), Y(v)); else { ctx.moveTo(X(ms), Y(v)); started = true; }
    }
    ctx.stroke();
  }
}

function drawCharts() {
  const range = timeRange(), shade = range?.windowEnd ?? 1000;
  const metric = $('#metric').value, group = $('#group').value, active = activeLanes().filter(l => l.config);
  chart($('#behavior-chart'), active.map(l => ({ color: COLORS[l.id], points: l.series.map(r => [r.ms, r[metric]]) })),
    { yLabel: METRICS[metric][0], range, window: shade });
  chart($('#neural-chart'), active.map(l => ({ color: COLORS[l.id], points: l.bins.map(b => [b.ms - 25, b[group]]) })),
    { yLabel: 'spikes/s per cell', range, window: shade });
}

// Brain map: soma positions seen from the front, each lane's last 50 ms bin on top.
const brainCache = new Map();
function brainLayout(canvas) {
  const ratio = Math.min(devicePixelRatio || 1, 2), { width, height } = canvas.getBoundingClientRect();
  const W = Math.round(width * ratio), H = Math.round(height * ratio);
  const cached = brainCache.get(canvas);
  if (cached && cached.W === W && cached.H === H) return cached;
  const s = neurons.soma;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < meta.N; i++) if (Number.isFinite(s[3 * i])) {
    x0 = Math.min(x0, s[3 * i]); x1 = Math.max(x1, s[3 * i]); y0 = Math.min(y0, s[3 * i + 1]); y1 = Math.max(y1, s[3 * i + 1]);
  }
  const k = .94 * Math.min(W / (x1 - x0), H / (y1 - y0)), ox = (W - k * (x1 - x0)) / 2, oy = (H - k * (y1 - y0)) / 2;
  const px = new Float32Array(meta.N), py = new Float32Array(meta.N);
  const background = document.createElement('canvas');
  background.width = W; background.height = H;
  const ctx = background.getContext('2d');
  ctx.fillStyle = '#05070c'; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(140,160,200,.12)';
  for (let i = 0; i < meta.N; i++) {
    px[i] = Number.isFinite(s[3 * i]) ? ox + (s[3 * i] - x0) * k : NaN;
    py[i] = Number.isFinite(s[3 * i]) ? oy + (s[3 * i + 1] - y0) * k : NaN;
    if (px[i] === px[i]) ctx.fillRect(px[i], py[i], 1, 1);
  }
  const layout = { W, H, px, py, background, ratio };
  brainCache.set(canvas, layout);
  return layout;
}

function drawBrains(force = false) {
  if (!meta) return;
  for (const lane of activeLanes()) {
    if (!lane.brainDirty && !force) continue;
    const canvas = $(`.brain-map[data-lane="${lane.id}"]`), L = brainLayout(canvas);
    if (!L.W) continue;
    lane.brainDirty = false;
    canvas.width = L.W; canvas.height = L.H;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(L.background, 0, 0);
    const counts = lane.lastCounts;
    if (counts) {
      // One spike in 50 ms is 20 Hz. Draw quiet cells faintly and busy ones larger and hotter.
      const styles = [1, 2, 3, 4].map(n => {
        const u = (n - 1) / 3;
        return [`hsla(${45 - 45 * u},100%,${55 + 15 * u}%,${.1 + .55 * u})`, (.8 + 1.4 * u) * L.ratio];
      });
      for (let i = 0; i < counts.length; i++) {
        const n = counts[i];
        if (!n || L.px[i] !== L.px[i]) continue;
        const [style, r] = styles[Math.min(4, n) - 1];
        ctx.fillStyle = style;
        ctx.fillRect(L.px[i] - r / 2, L.py[i] - r / 2, r, r);
      }
    }
    ctx.strokeStyle = COLORS[lane.id];
    ctx.lineWidth = L.ratio;
    for (const i of lane.silenced) {
      if (L.px[i] !== L.px[i]) continue;
      ctx.beginPath(); ctx.arc(L.px[i], L.py[i], 3 * L.ratio, 0, 2 * Math.PI); ctx.stroke();
    }
    ctx.font = `${11 * L.ratio}px system-ui`;
    const bin = lane.bins.at(-1);
    ctx.fillStyle = '#05070cd0';
    ctx.fillRect(0, 0, L.W, 22 * L.ratio);
    ctx.fillStyle = COLORS[lane.id];
    ctx.fillText(`Fly ${'AB'[lane.id]}${bin ? ` · bin ending ${bin.ms >= 0 ? '+' : ''}${bin.ms} ms · ${bin.all.toFixed(2)} spikes/s per cell` : ''}`, 8 * L.ratio, 16 * L.ratio);
  }
}

// Eye view: luminance in each FlyVis column, placed by nominal azimuth and elevation.
function eyeCoordinates() {
  if (eyeMap.coords) return eyeMap.coords;
  const { thetaC, kTheta, elC, kEl } = eyeMap.lattice;
  eyeMap.coords = ['L', 'R'].flatMap(side => eyeMap.hex_u.map((u, i) => {
    const v = eyeMap.hex_v[i], az = (side === 'L' ? 1 : -1) * (thetaC - kTheta * v), el = elC - kEl * (u + v / 2);
    return [az, el];
  }));
  return eyeMap.coords;
}

function drawEyes() {
  const visualLanes = activeLanes().filter(l => l.frame?.luminance);
  const panel = $('.panel.eyes');
  panel.hidden = !visualLanes.length;
  if (!visualLanes.length) return;
  const maps = panel.querySelector('.maps');
  const coords = eyeCoordinates();
  for (const lane of visualLanes) {
    let canvas = maps.querySelector(`canvas[data-lane="${lane.id}"]`);
    if (!canvas) { canvas = document.createElement('canvas'); canvas.dataset.lane = lane.id; maps.append(canvas); }
    const ratio = devicePixelRatio || 1, { width, height } = canvas.getBoundingClientRect();
    if (!width) continue;
    canvas.width = width * ratio; canvas.height = height * ratio;
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    ctx.fillStyle = '#05070c'; ctx.fillRect(0, 0, width, height);
    const k = Math.min(width / 380, height / 200), cx = width / 2, cy = height / 2 + 6;
    const lum = lane.frame.luminance, r = Math.max(1.2, 2.6 * k);
    for (let i = 0; i < lum.length; i++) {
      const [az, el] = coords[i], g = Math.round(255 * Math.min(1, Math.max(0, lum[i])));
      ctx.fillStyle = `rgb(${g},${g},${g})`;
      ctx.beginPath(); ctx.arc(cx - az * k, cy - el * k, r, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.fillStyle = COLORS[lane.id]; ctx.font = '11px system-ui';
    ctx.fillText(`Fly ${'AB'[lane.id]} · left eye ← front → right eye`, 8, 14);
    ctx.strokeStyle = '#ffffff30'; ctx.beginPath(); ctx.moveTo(cx, 20); ctx.lineTo(cx, height - 4); ctx.stroke();
  }
  for (const canvas of maps.querySelectorAll('canvas')) canvas.hidden = !visualLanes.some(l => String(l.id) === canvas.dataset.lane);
}

setup();
