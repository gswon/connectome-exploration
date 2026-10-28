// Check that graph.flyg decodes to exactly graph_w3.bin (same CSR order and weights),
// so a per-edge null weight file aligned with graph_w3.bin also aligns with the browser graph.
import fs from 'fs';
import { decodeGraph } from '../../site/src/codec/graph.js';
const D = new URL('../../site/public/data/', import.meta.url).pathname;
const g = decodeGraph(new Uint8Array(fs.readFileSync(D + 'graph.flyg')));
const raw = fs.readFileSync(D + 'graph_w3.bin');
const [N, E] = new Uint32Array(raw.buffer, raw.byteOffset, 2);
let o = raw.byteOffset + 8;
const indptr = new Uint32Array(raw.buffer, o, N + 1); o += 4 * (N + 1);
const qi = new Int32Array(raw.buffer.slice(o, o + 4 * E)); o += 4 * E;
const w = new Uint16Array(raw.buffer.slice(o, o + 2 * E));
let bad = 0;
for (let i = 0; i <= N; i++) if (g.indptr[i] !== indptr[i]) bad++;
for (let k = 0; k < E; k++) if (g.indices[k] !== qi[k] || g.weights[k] !== w[k]) bad++;
console.log(JSON.stringify({ N, E, decodedE: g.E, weightsType: g.weights.constructor.name, mismatches: bad }));
process.exit(bad ? 1 : 0);
