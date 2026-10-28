// "Watch the fly": one arena at a time, with a Normal / Shuffled brain toggle.
// Switching brains reloads the arena with ?weights=<condition>; the scene is kept.
import { PRESETS } from '../sim/world.js';
import { COND, condOptions } from './charts.js';
import { loadNeurons } from '../data.js';
import { createLivePanel } from './live.js';

const $ = (s) => document.querySelector(s);
const BASE = import.meta.env.BASE_URL;
const state = { brain: 'native', kind: 'strength', loaded: false, wantRun: false };
let live = null;   // live brain panel, created once the neuron table has loaded
const condition = () => (state.brain === 'native' ? 'native' : state.kind);
const say = (msg) => { $('#status').textContent = msg; };
const arenaDoc = () => $('#arenaBody iframe')?.contentDocument;

// Behaviour readout: sim-time spent in each behaviour, plus the result of the last looming threat
// (peak giant-fibre and takeoff-DN rates, whether the fly jumped). Spontaneous walking and turning
// are largely scheduled by scaffold rules shared by every brain; the escape test is the brain's own.
let rd = null;
const resetReadout = () => { rd = { t: null, ms: {}, threat: null }; $('#readout').hidden = true; };
function onPose(m) {
  if (rd.t !== null && m.t > rd.t) { const k = m.behavior.replace(/ \(proboscis out\)/, ''); rd.ms[k] = (rd.ms[k] || 0) + (m.t - rd.t); }
  rd.t = m.t;
  const T = rd.threat;
  if (T && T.t0 === null) { T.t0 = m.t; T.jumps0 = m.jumps; T.flights0 = m.flights; }
  if (T && m.t - T.t0 <= 1300) { T.gf = Math.max(T.gf, m.cmd?.escape || 0); T.to = Math.max(T.to, m.cmd?.takeoff || 0); T.jumped ||= m.jumps > T.jumps0 || m.flights > T.flights0; }
  if (T) T.done = m.t - T.t0 > 1300;
  renderReadout();
}
function renderReadout() {
  const tot = Object.values(rd.ms).reduce((a, b) => a + b, 0); if (!tot) return;
  const top = Object.entries(rd.ms).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, v]) => `${k} <b>${Math.round(100 * v / tot)}%</b>`).join(' · ');
  const T = rd.threat;
  const th = !T ? 'Send a looming threat to test the escape circuit.'
    : `Last threat: giant fibre peak <b>${T.gf.toFixed(0)} Hz</b>, takeoff DNs peak <b>${T.to.toFixed(0)} Hz</b> → ${T.jumped ? '<b>escaped</b>' : T.done ? '<b>no escape</b>' : 'watching…'}`;
  $('#readout').innerHTML = `${(tot / 1000).toFixed(1)} s simulated: ${top}<br>${th}`;
  $('#readout').hidden = false;
}

function load() {
  const c = condition();
  resetReadout();
  const q = new URLSearchParams({ env: $('#env').value, flies: '1', weights: c });
  if ($('#vision').checked) q.set('vision', '0');
  state.loaded = false;
  setRunControls(false);
  live?.setCondition(c);
  $('#arenaTitle').innerHTML = `<b style="color:${COND[c].color}">${COND[c].label}</b>`;
  $('#arenaInfo').textContent = PRESETS[$('#env').value].label;
  $('#arenaBody').innerHTML = `<iframe title="Fly arena simulation, ${COND[c].label}" src="${BASE}arena.html?${q}"></iframe>`;
  say(`Loading the fly with the ${COND[c].label.toLowerCase()}… this takes about 20–40 seconds.`);
  waitReady();
}

function waitReady() {
  const t0 = performance.now();
  const tick = () => {
    const play = arenaDoc()?.querySelector('#play');
    const ready = play && !play.disabled && !arenaDoc().querySelector('#loading');
    if (ready) {
      // embedded mode: this page holds the controls, so hide the arena's own panels and keep the fly in view
      const st = arenaDoc().createElement('style');
      st.textContent = '#panel, #brainpanel { display: none !important; }';
      arenaDoc().head.append(st);
      arenaDoc().defaultView.flyTap = (type, id, m) => { if (id === 0) { live?.onTap(type, m); if (type === 'pose') onPose(m); } };
      state.loaded = true;
      setRunControls(true);
      if (state.wantRun && !isRunning()) play.click();
      syncStart();
      say(`${COND[condition()].label} is ready. ${isRunning() ? 'Running.' : 'Press Start.'}`);
      return;
    }
    if (performance.now() - t0 > 180000) { say('The simulation is taking a long time to load. Try Faster mode or reload the page.'); return; }
    setTimeout(tick, 500);
  };
  setTimeout(tick, 800);
}

const isRunning = () => /pause/i.test(arenaDoc()?.querySelector('#play')?.textContent || '');
function syncStart() { $('#start').textContent = isRunning() ? '❚❚ Pause' : '▶ Start'; }
function setRunControls(on) { $('#threat').disabled = !on; $('#takeoff').disabled = !on; }

function setBrain(brain) {
  state.brain = brain;
  document.querySelectorAll('.toggle [role=radio]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.brain === brain)));
  if ($('#arenaBody iframe')) { state.wantRun = isRunning() || state.wantRun; load(); }
}

function wire() {
  $('#env').innerHTML = Object.entries(PRESETS).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join('');
  const radios = [...document.querySelectorAll('.toggle [role=radio]')];
  radios.forEach((b, i) => {
    b.onclick = () => setBrain(b.dataset.brain);
    b.onkeydown = (e) => {   // arrow keys move between the two options
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const next = radios[(i + 1) % radios.length];
      next.focus(); setBrain(next.dataset.brain);
    };
  });
  $('#kind').innerHTML = condOptions(state.kind);
  const kindHelp = () => { $('#kindHelp').textContent = COND[state.kind].help; };
  $('#kind').onchange = () => { state.kind = $('#kind').value; kindHelp(); if (state.brain !== 'shuffled') setBrain('shuffled'); else if ($('#arenaBody iframe')) { state.wantRun = isRunning(); load(); } };
  kindHelp();
  $('#env').onchange = () => { if ($('#arenaBody iframe')) { state.wantRun = isRunning(); load(); } };
  $('#vision').onchange = () => { if ($('#arenaBody iframe')) { state.wantRun = isRunning(); load(); } };
  $('#start').onclick = () => {
    if (!$('#arenaBody iframe')) { state.wantRun = true; load(); return; }
    if (!state.loaded) { state.wantRun = !state.wantRun; return; }
    arenaDoc().querySelector('#play').click();
    state.wantRun = isRunning();
    syncStart();
    say(`${COND[condition()].label}: ${isRunning() ? 'running' : 'paused'}.`);
  };
  $('#threat').onclick = () => { rd.threat = { t0: null, gf: 0, to: 0, jumped: false, done: false }; arenaDoc()?.querySelector('#threat')?.click(); say('Looming threat sent. Watch whether the fly escapes.'); };
  $('#takeoff').onclick = () => { arenaDoc()?.querySelector('#takeoff')?.click(); say('Escape (takeoff) neurons activated.'); };
}

resetReadout();
wire();
loadNeurons().then((data) => { live = createLivePanel(document.querySelector('#live'), data); live.setCondition(condition()); });
