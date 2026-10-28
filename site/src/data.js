// Loads the packed connectome files (src/codec) from /data. Each file is fetched and decoded in its own
// worker, so the viewer can show somas while the connectivity and skeletons are still arriving.
const BASE = import.meta.env.BASE_URL; // "/" in dev, "/fly-brain/" on GitHub Pages
const FILES = __DATA_FILES__;          // { name: { v: content hash, size: bytes } }, injected by vite.config.js

function decodeInWorker(name, kind, onStatus, label) {
  const f = FILES[name], url = new URL(`${BASE}data/${name}?v=${f.v}`, location.href).href;
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('./codec/decode.worker.js', import.meta.url), { type: 'module' });
    w.onmessage = ({ data: m }) => {
      if (m.progress) onStatus?.(`${label} ${(m.progress[0] / 1e6).toFixed(1)} / ${(m.progress[1] / 1e6).toFixed(1)} MB`);
      else if (m.decoding) onStatus?.(`decoding ${label}`);
      else { w.terminate(); m.error ? reject(new Error(m.error)) : resolve(m.result); }
    };
    w.onerror = (e) => { w.terminate(); reject(e); };
    w.postMessage({ url, kind, size: f.size });
  });
}

/** meta + per-neuron table (types, classes, somas): small, enough to draw the brain */
export async function loadNeurons(onStatus) {
  const [meta, t] = await Promise.all([fetch(`${BASE}data/meta.json?v=${FILES['meta.json'].v}`).then(r => r.json()), decodeInWorker('neurons.flyn', 'neurons', onStatus, 'neurons')]);
  return { meta, ...t };
}

// Newer-approach: ?weights=strength|histogram swaps in a null weight vector aligned with graph.flyg's CSR
// (written by Newer-approach/scripts/04_export_browser_nulls.py). Support, signs and model are unchanged.
// Topology surrogates (rewire, rewirerecip) also ship <name>.dst.u32: new targets, same row order.
export const WEIGHT_CONDITIONS = ['native', 'strength', 'histogram', 'global', 'binary', 'strength6', 'motif', 'typepair', 'typemean', 'variability', 'rewire', 'rewirerecip'];
const TOPOLOGY_CONDITIONS = ['rewire', 'rewirerecip'];
export const weightCondition = () => {
  const w = new URLSearchParams(location.search).get('weights') || 'native';
  return WEIGHT_CONDITIONS.includes(w) ? w : 'native';
};

async function nullWeights(name, E, onStatus) {
  onStatus?.(`loading ${name} null weights`);
  const r = await fetch(`${BASE}data/nulls/${name}.u16`);
  if (!r.ok) throw new Error(`null weights ${name}: ${r.status}`);
  const w = new Uint16Array(await r.arrayBuffer());
  if (w.length !== E) throw new Error(`null weights ${name}: ${w.length} edges, graph has ${E}`);
  return w;
}

/** adds the synaptic graph (indptr/indices/weights, E, in/out degree) to `data` */
export async function loadGraph(data, onStatus) {
  const g = await decodeInWorker('graph.flyg', 'graph', onStatus, 'connectome');
  const condition = weightCondition();
  // topology surrogates keep every edge's weight (it travels with the edge): only the targets change
  if (condition !== 'native' && !TOPOLOGY_CONDITIONS.includes(condition)) g.weights = await nullWeights(condition, g.E, onStatus);
  if (TOPOLOGY_CONDITIONS.includes(condition)) {
    const r = await fetch(`${BASE}data/nulls/${condition}.dst.u32`);
    if (!r.ok) throw new Error(`rewired targets ${condition}: ${r.status}`);
    const d = new Uint32Array(await r.arrayBuffer());
    if (d.length !== g.E) throw new Error(`rewired targets ${condition}: ${d.length} edges, graph has ${g.E}`);
    g.indices = d;
  }
  data.weightCondition = condition;
  const { N } = data, indeg = new Uint32Array(N), outdeg = new Uint32Array(N);
  for (let i = 0; i < N; i++) outdeg[i] = g.indptr[i + 1] - g.indptr[i];
  for (let k = 0; k < g.E; k++) indeg[g.indices[k]]++;
  return Object.assign(data, { E: g.E, indptr: g.indptr, indices: g.indices, weights: g.weights, indeg, outdeg });
}

/** skeleton line geometry: { V, pos (µm), seg (vertex pairs), vOff (per neuron), bbox (µm) } */
export const loadSkeletons = (onStatus) => decodeInWorker('skeletons.flys', 'skel', onStatus, 'skeletons');

export async function loadConnectome(onStatus) { return loadGraph(await loadNeurons(onStatus), onStatus); }
