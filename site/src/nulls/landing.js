// Landing page: the MaleCNS connectome as reconstructed, then the same wiring after a constrained
// random shuffle of synapse counts. Edges drawn are the union of the heaviest connections under each
// condition; colour = source sign, brightness = weight at interpolation U_a = (1-a) U_native + a U_null.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadNeurons, loadGraph } from '../data.js';
import { COND, TOPOLOGY, condOptions, logLines, htmlBars, pct, num } from './charts.js';

const $ = (s) => document.querySelector(s);
const BASE = import.meta.env.BASE_URL;
const SIGN_RGB = { E: [1.0, 0.6, 0.22], I: [0.28, 0.6, 1.0], M: [0.78, 0.45, 1.0], U: [0.6, 0.6, 0.6] };
const fetchJSON = (p) => fetch(`${BASE}${p}`).then((r) => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); });

let data, L, renderer, scene, camera, controls, edgeColors, edgeMesh, edgeIdx = [];
let alpha = 0, target = 'strength', mode = 'weight', anim = null, logMax = 1;

async function main() {
  [data, L] = await Promise.all([loadNeurons((s) => { $('#status').textContent = s; }), fetchJSON('data/nulls/landing.json')]);
  $('#status').remove();
  buildScene();
  renderStats();
  renderHistogram();
  wireControls();
  wireInspector();
  setAlpha(0);
  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
}

function um(i) { const s = data.soma; return Number.isFinite(s[i * 3]) ? [s[i * 3] * 8e-3, s[i * 3 + 1] * 8e-3, s[i * 3 + 2] * 8e-3] : null; }

function buildScene() {
  const stage = $('#stage');
  renderer = new THREE.WebGLRenderer({ canvas: $('#c'), antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(40, 1, 1, 20000);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches; controls.autoRotateSpeed = 0.4;
  renderer.domElement.addEventListener('pointerdown', () => { controls.autoRotate = false; });

  const pos = [], center = new THREE.Vector3();
  for (let i = 0; i < data.N; i++) { const p = um(i); if (p) { pos.push(...p); center.add(new THREE.Vector3(...p)); } }
  center.multiplyScalar(3 / pos.length);
  const pg = new THREE.BufferGeometry();
  pg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: 0x46557a, size: 1, sizeAttenuation: false, transparent: true, opacity: 0.045, depthWrite: false })));

  const ep = [];
  for (let k = 0; k < L.src.length; k++) {
    const a = um(L.src[k]), b = um(L.dst[k]);
    if (a && b && L.src[k] !== L.dst[k]) { ep.push(...a, ...b); edgeIdx.push(k); }
  }
  logMax = Math.log(L.conditions.reduce((m, c) => L[c].reduce((a, b) => Math.max(a, b), m), 1) / 3);
  const eg = new THREE.BufferGeometry();
  eg.setAttribute('position', new THREE.Float32BufferAttribute(ep, 3));
  edgeColors = new Float32Array(edgeIdx.length * 6);
  eg.setAttribute('color', new THREE.BufferAttribute(edgeColors, 3));
  edgeMesh = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.4, depthWrite: false }));
  scene.add(edgeMesh);

  controls.target.copy(center);
  camera.up.set(0, -1, 0);   // EM y points ventral
  camera.position.copy(center).add(new THREE.Vector3(0, -150, -1250));
  const resize = () => { const r = stage.getBoundingClientRect(); renderer.setSize(r.width, r.height, false); camera.aspect = r.width / r.height; camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(stage); resize();
  $('#edgecount').textContent = `Showing ${num(edgeIdx.length)} connections: the strongest 4,000 in the normal brain and in each shuffle. A line at zero brightness is a connection that this shuffle removed or never had.`;
}

function setAlpha(a) {
  alpha = a;
  const nul = L[target];
  for (let j = 0; j < edgeIdx.length; j++) {
    const k = edgeIdx[j], n0 = L.native[k], w = (1 - a) * n0 + a * nul[k];
    let rgb;
    if (mode === 'weight') {
      const v = w > 0 ? Math.max(0, Math.log(w / 3) / logMax) ** 1.6 : 0, c = SIGN_RGB[L.sign_names[L.sign[k]]];
      rgb = [c[0] * v, c[1] * v, c[2] * v];
    } else {
      const top = Math.max(w, n0, 1e-9), r = (w - n0) / top, v = Math.min(1, Math.abs(r)) * Math.min(1, Math.max(0, Math.log(Math.max(top, 3) / 3)) / logMax + 0.25);
      rgb = r >= 0 ? [0.29 * v, 0.87 * v, 0.5 * v] : [0.96 * v, 0.45 * v, 0.71 * v];
    }
    edgeColors.set(rgb, j * 6); edgeColors.set(rgb, j * 6 + 3);
  }
  edgeMesh.geometry.attributes.color.needsUpdate = true;
  $('#alpha').value = a; $('#alphav').textContent = pct(a);
  $('#alpha').setAttribute('aria-valuetext', `${pct(a)} shuffled`);
  $('#condbadge').textContent = a === 0 ? 'Normal brain wiring' : a === 1 ? `${COND[target].label}` : `${pct(a)} of the way to the ${COND[target].short.toLowerCase()}`;
}

function animateTo(a1, ms = 2600) {
  cancelAnimationFrame(anim);
  const a0 = alpha, t0 = performance.now();
  const step = (t) => { const u = Math.min(1, (t - t0) / ms), e = u * u * (3 - 2 * u); setAlpha(a0 + (a1 - a0) * e); if (u < 1) anim = requestAnimationFrame(step); };
  anim = requestAnimationFrame(step);
}

function wireControls() {
  $('#shuffle').onclick = () => animateTo(1);
  $('#native').onclick = () => animateTo(0, 1600);
  $('#alpha').oninput = (e) => { cancelAnimationFrame(anim); setAlpha(+e.target.value); };
  $('#target').innerHTML = condOptions(target);
  const help = () => { $('#targetHelp').textContent = `Keeps: ${COND[target].help}.`; };
  help();
  $('#target').onchange = () => { target = $('#target').value; help(); setAlpha(alpha); renderStats(); renderHistogram(); if ($('#typeQuery').value) renderInspector(); };
  $('#mode').onchange = (e) => { mode = e.target.checked ? 'change' : 'weight'; $('#legend-weight').hidden = mode !== 'weight'; $('#legend-change').hidden = mode === 'weight'; setAlpha(alpha); };
}

function renderStats() {
  const row = (c) => {
    const x = L.stats[c], t = Math.max(x.total_change.out, x.total_change.in);
    return `<tr${c === target ? ' class="sel" aria-current="true"' : ''}><td style="color:${COND[c].color}">${COND[c].short}</td><td>${pct(x.changed_frac)}</td>
      <td>${pct(x.moved_frac)}</td><td>${t ? pct(t, 1) : 'none'}</td></tr>`;
  };
  $('#stats').innerHTML = `<div class="tablewrap"><table><caption class="note" style="text-align:left;caption-side:bottom;padding-top:8px">
    The selected shuffle is highlighted. “Connections changed”: synapse count changed, or (rewired brains) moved to a new partner.
    “Typical change in a neuron’s total”: median change in a neuron’s total input or output, whichever is larger, counting only connections with at least 6 synapses (the ones the simulator uses).</caption>
    <tr><th scope="col">Shuffle</th><th scope="col">Connections changed</th><th scope="col">Synapses moved</th><th scope="col">Typical change in a neuron’s total</th></tr>
    ${L.conditions.filter((c) => c !== 'native').map(row).join('')}</table></div>`;
}

function renderHistogram() {
  const xs = [...Array(200).keys()];   // bin 200 holds the >=200 overflow; omit it
  const cs = TOPOLOGY.has(target) ? ['native'] : ['native', target];
  $('#hist').innerHTML = logLines(cs.map((c) => ({ name: c, color: COND[c].color, xs, ys: L.weight_hist[c].slice(0, 200), dash: c === 'native' ? '' : '4 3' })),
    { xlabel: 'synapses per connection', ylabel: 'connections' });
}

// ---- inspector: one neuron's outgoing allocation under each condition ----
let graphP = null, typeIndex = null;
const nullW = {}, nullD = {};
function wireInspector() {
  typeIndex = new Map();
  data.meta.types.forEach((t, i) => { if (t && !typeIndex.has(t)) typeIndex.set(t, i); });
  $('#typeList').innerHTML = [...typeIndex.keys()].sort().map((t) => `<option value="${t}">`).join('');
  $('#inspect').onclick = renderInspector;
  $('#typeQuery').onkeydown = (e) => { if (e.key === 'Enter') renderInspector(); };
}

async function ensureGraph() {
  graphP ||= (async () => {
    $('#inspector').innerHTML = '<p class="note">loading connectome and null weights (≈60 MB, once)…</p>';
    await loadGraph(data, (s) => { $('#inspector').innerHTML = `<p class="note">${s}</p>`; });
  })();
  await graphP;
  if (target !== 'native' && !nullW[target] && !nullD[target]) {
    $('#inspector').innerHTML = `<p class="note">loading the ${COND[target].short.toLowerCase()} (≈20–40 MB, once)…</p>`;
    const buf = await (await fetch(`${BASE}data/nulls/${target}${TOPOLOGY.has(target) ? '.dst.u32' : '.u16'}`)).arrayBuffer();
    if (TOPOLOGY.has(target)) nullD[target] = new Uint32Array(buf); else nullW[target] = new Uint16Array(buf);
  }
}

async function renderInspector() {
  const type = $('#typeQuery').value.trim();
  if (!typeIndex.has(type)) { $('#inspector').innerHTML = '<p class="hint">That name was not found. Start typing and pick one from the list, for example DNp01 or MN9.</p>'; return; }
  await ensureGraph();
  const c = target, cn = COND[c], i = typeIndex.get(type), lo = data.indptr[i], hi = data.indptr[i + 1];
  const nat = new Map(), nul = new Map();
  for (let k = lo; k < hi; k++) {
    nat.set(data.indices[k], data.weights[k]);
    const d = nullD[c] ? nullD[c][k] : data.indices[k];
    nul.set(d, (nul.get(d) || 0) + (nullW[c] ? nullW[c][k] : data.weights[k]));
  }
  if (!nat.size) { $('#inspector').innerHTML = '<p class="note">This neuron has no ≥3-synapse outputs.</p>'; return; }
  const sum = (m) => [...m.values()].reduce((a, b) => a + b, 0);
  const partners = [...new Set([...nat.keys(), ...nul.keys()])].sort((a, b) => Math.max(nat.get(b) || 0, nul.get(b) || 0) - Math.max(nat.get(a) || 0, nul.get(a) || 0));
  const top = partners.slice(0, 12).map((d) => ({ label: data.meta.types[d] || `neuron ${d}`, values: [nat.get(d) || 0, nul.get(d) || 0] }));
  const same = sum(nul) === sum(nat), kept = [...nul.keys()].filter((d) => nat.has(d)).length;
  $('#inspector').innerHTML = `<p><b>${type}</b> sends synapses to ${nat.size} partner neurons${TOPOLOGY.has(c) ? `; after rewiring it keeps ${kept} of them and gains ${nul.size - kept} new ones` : ''}. Its 12 biggest partners in either brain:</p>
    ${htmlBars(top, [{ name: 'Normal', color: COND.native.color }, { name: cn.short, color: cn.color }], (v) => `${v} synapses`)}
    <p class="hint">Bars per partner, top to bottom: <b style="color:var(--nat)">normal</b>, <b style="color:${cn.color}">${cn.short.toLowerCase()}</b>. A missing bar means no connection in that brain.</p>
    <table><tr><th scope="col">Total synapses sent</th><th scope="col"></th></tr>
    <tr><td>Normal brain</td><td>${num(sum(nat))}</td></tr>
    <tr><td style="color:${cn.color}">${cn.label}</td><td>${num(sum(nul))}${same ? ' (unchanged)' : ''}</td></tr></table>`;
}

main().catch((e) => { const s = $('#status'); if (s) s.textContent = `failed: ${e.message}`; console.error(e); });
