// Load the prepared connectome for headless simulations. The browser uses a packed codec.
import fs from 'node:fs';

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function readBuffer(file) {
  const bytes = fs.readFileSync(file);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function readNeurons(buffer, count) {
  // The 8-byte header precedes one contiguous array for each field.
  let offset = 8;
  function readArray(Type, length = count) {
    const values = new Type(buffer, offset, length);
    offset += values.byteLength;
    return values;
  }

  return {
    bodyIds: readArray(BigInt64Array),
    soma: readArray(Float32Array, count * 3),
    indeg: readArray(Uint32Array),
    outdeg: readArray(Uint32Array),
    cls: readArray(Uint16Array),
    nt: readArray(Uint8Array),
    sc: readArray(Uint8Array),
    side: readArray(Uint8Array),
  };
}

function readGraph(buffer, count) {
  const edgeCount = new Uint32Array(buffer, 0, 2)[1];
  const indptr = new Uint32Array(buffer, 8, count + 1);
  const indices = new Uint32Array(buffer, 8 + indptr.byteLength, edgeCount);
  const weights = new Uint16Array(buffer, 8 + indptr.byteLength + indices.byteLength, edgeCount);
  return { E: edgeCount, indptr, indices, weights };
}

export function loadAll() {
  const meta = readJson('public/data/meta.json');
  const N = meta.N;
  const neurons = readNeurons(readBuffer('public/data/neurons.bin'), N);
  const graph = readGraph(readBuffer(`public/data/graph_w${meta.minWeight}.bin`), N);
  const bodymapFile = 'public/data/bodymap.json';
  const bodymap = fs.existsSync(bodymapFile) ? readJson(bodymapFile) : null;

  function byType(type, side = 0) {
    const matches = [];
    for (let index = 0; index < N; index++) {
      if (meta.types[index] === type && (!side || neurons.side[index] === side)) {
        matches.push(index);
      }
    }
    return matches;
  }

  return { meta, N, E: graph.E, ...neurons, indptr: graph.indptr, indices: graph.indices,
    weights: graph.weights, bodymap, byType };
}

export function loadNeuromod() {
  const file = 'public/data/neuromod.json';
  return fs.existsSync(file) ? { calib: readJson(file) } : null;
}
