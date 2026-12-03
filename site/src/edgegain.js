// Edge-gain rules for model variants (.conn-agents/tasks/adoption-review-plan.md, R0d).
//
// A rule names a set of edges by presynaptic class and graded sign, postsynaptic classes and a raw-count gate, and gives
// them one multiplicative gain on the delivered weight (writeGraph's `edgeGain`). The minSyn gate still reads the raw
// count, so a gain weakens an edge and never deletes it. The resolved set is fingerprinted: the hash covers every
// (edge index, source, target, raw count, gain) and N, E, so the same hash means the same edges of the same graph.
// Pure JS (no fs, no crypto) so the browser can use it too.
//
// N1 v1 = site/scripts/lesion/build_modelcheck.mjs candGainsN({gEA: 0.1}): ALLN with ntsign > 0 -> ALPN | ALLN, raw >= 6, x0.1.

export const RULES = {
  N1: { version: 1, pre: { cls: 'ALLN', sign: 'pos' }, post: { cls: ['ALPN', 'ALLN'] }, minSyn: 6, gain: 0.1 },
};

const SIGNS = { pos: s => s > 0, neg: s => s < 0, any: () => true };

function checkRule(rule) {
  if (!rule || rule.version !== 1) throw new Error(`edge-gain rule: unknown version ${rule?.version}`);
  if (!SIGNS[rule.pre?.sign]) throw new Error(`edge-gain rule: unknown sign ${rule.pre?.sign}`);
  if (typeof rule.pre.cls !== 'string' || !Array.isArray(rule.post?.cls) || !rule.post.cls.length) throw new Error('edge-gain rule: bad classes');
  if (!(Number.isInteger(rule.minSyn) && rule.minSyn >= 1)) throw new Error('edge-gain rule: bad minSyn');
  if (!(Number.isFinite(rule.gain) && rule.gain >= 0)) throw new Error('edge-gain rule: gain must be finite and >= 0');
}

// FNV-1a over 32-bit words, two independent lanes -> 16 hex chars. Integrity check, not security.
function hasher() {
  let a = 0x811c9dc5, b = 0x01000193 ^ 0x5bd1e995;
  const word = (w) => { for (let i = 0; i < 4; i++) { const by = (w >>> (8 * i)) & 255; a = Math.imul(a ^ by, 0x01000193) >>> 0; b = Math.imul(b ^ by, 0x5bd1e995) >>> 0; b = (b ^ (b >>> 15)) >>> 0; } };
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  return { word, float: (x) => { f32[0] = x; word(u32[0]); }, hex: () => a.toString(16).padStart(8, '0') + b.toString(16).padStart(8, '0') };
}

/**
 * data: { N, E, indptr, indices, weights (raw counts), cls (class index per cell) }, classes: class-name list (meta.classes),
 * sign: per-cell graded sign (ntsign.bin). Returns { gain: Float32Array(E) (1 = untouched), n, hash }.
 */
export function resolveEdgeGain(data, classes, sign, rule) {
  checkRule(rule);
  const { N, E, indptr, indices, weights, cls } = data;
  if (indptr.length !== N + 1 || indices.length !== E || weights.length !== E || cls.length !== N || sign.length !== N) throw new Error('edge-gain: data shape mismatch');
  const ci = (name) => { const i = classes.indexOf(name); if (i < 0) throw new Error(`edge-gain: unknown class ${name}`); return i; };
  const pre = ci(rule.pre.cls), post = new Set(rule.post.cls.map(ci)), sg = SIGNS[rule.pre.sign];
  const gain = new Float32Array(E).fill(1), h = hasher();
  h.word(N); h.word(E); let n = 0;
  for (let s = 0; s < N; s++) {
    if (cls[s] !== pre || !sg(sign[s])) continue;
    for (let k = indptr[s]; k < indptr[s + 1]; k++) {
      if (weights[k] < rule.minSyn || !post.has(cls[indices[k]])) continue;
      gain[k] = rule.gain; n++;
      h.word(k); h.word(s); h.word(indices[k]); h.word(weights[k]); h.float(rule.gain);
    }
  }
  return { gain, n, hash: h.hex() };
}

/** Resolve a model artifact's rule and check it against the recorded count and hash; throws on any mismatch. */
export function edgeGainForModel(model, data, classes, sign) {
  if (!model.edgeGainRule) { if (model.edgeGainHash) throw new Error('edge-gain: hash without rule'); return null; }
  if (model.params?.edgeGainFile || model.params?.edgeGain) throw new Error('edge-gain: params also carry a gain (double application)');
  const r = resolveEdgeGain(data, classes, sign, model.edgeGainRule);
  if (r.n !== model.edgeGainCount || r.hash !== model.edgeGainHash) throw new Error(`edge-gain: resolved ${r.n} edges hash ${r.hash}, artifact says ${model.edgeGainCount} / ${model.edgeGainHash}`);
  return r.gain;
}
