// Dumps a tiny, hand-built connectome graph's RateNetwork trajectory to JSON, for
// tests/test_conncore.py to check the JAX port (src/mcns_nulls/conncore_jax.py) against the real
// site/src/ratenet.js dynamics. Per-neuron params (a/theta/tau/rmax) are overwritten directly after
// construction so the dump tests only the dynamics equation, not ratenet.js's RNG (mulberry32/
// truncNormal) -- that RNG isn't ported to Python/JAX, and parity doesn't need it to be.
// Run from site/: node scripts/conncore_parity_dump.mjs [out_path]
import fs from 'node:fs';
import { RateNetwork } from '../src/ratenet.js';

const N = 6;
const indptr = Int32Array.from([0, 2, 4, 6, 8, 9, 9]);           // rows = presynaptic neuron
const indices = Int32Array.from([1, 2, 2, 3, 3, 4, 4, 5, 5]);     // postsynaptic target
const weights = Uint16Array.from([10, 5, 8, 3, 6, 2, 9, 4, 7]);   // synapse counts
const nt = Uint8Array.from([1, 2, 3, 7, 4, 0]);                   // ACh, GABA, Glu, histamine, DA(mod), unknown

const a = Float32Array.from([1.0, 0.9, 1.1, 0.8, 1.2, 1.0]);
const theta = Float32Array.from([0.5, 0.05, 0.05, 0.05, 0.05, 0.05]);
const tau = Float32Array.from([20.0, 15.0, 25.0, 18.0, 22.0, 20.0]);
const rmax = Float32Array.from([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]);
const K = 20;

function run(params) {
  // minSyn: 1 disables ratenet.js's own gating -- the gate is a separate layer in the Python port
  // (conncore_jax.build_edges), not inside step(), so the parity test compares step()/unroll() in
  // isolation on these already-"effective" weights.
  const net = new RateNetwork(N, indptr, indices, weights, nt, null, { minSyn: 1, ...params });
  net.a.set(a); net.theta.set(theta); net.tau.set(tau); net.rmax.set(rmax);
  net.setDrive([0], 5.0); // constant external drive on neuron 0 only
  const trace = [];
  for (let s = 0; s < K; s++) { net.step(); trace.push(Array.from(net.r)); }
  return trace;
}

const dump = {
  N, indptr: Array.from(indptr), indices: Array.from(indices), weights: Array.from(weights),
  nt: Array.from(nt), a: Array.from(a), theta: Array.from(theta), tau: Array.from(tau),
  rmax: Array.from(rmax), ext0: 5.0, K,
  base: run({ adaptK: 0, depU: 0 }),
  adapt_depress: run({ adaptK: 0.5, adaptTau: 50, depU: 0.3, depTau: 40 }),
};
const out = process.argv[2] || '../tests/fixtures/conncore_parity.json';
fs.mkdirSync(new URL(out, `file://${process.cwd()}/`).pathname.replace(/\/[^/]+$/, ''), { recursive: true });
fs.writeFileSync(out, JSON.stringify(dump));
console.log('wrote', out);
