// Parse the prepared connectome files. Shared by the headless runner and the browser lab.

export function readNeurons(buffer, count) {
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

export function readGraph(buffer, count) {
  const edgeCount = new Uint32Array(buffer, 0, 2)[1];
  const indptr = new Uint32Array(buffer, 8, count + 1);
  const indices = new Uint32Array(buffer, 8 + indptr.byteLength, edgeCount);
  const weights = new Uint16Array(buffer, 8 + indptr.byteLength + indices.byteLength, edgeCount);
  return { E: edgeCount, indptr, indices, weights };
}

/** Assemble the connectome record the brain and fly expect. */
export function connectome(meta, neuronBuffer, graphBuffer, bodymap = null) {
  const N = meta.N;
  const neurons = readNeurons(neuronBuffer, N);
  const graph = readGraph(graphBuffer, N);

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

/**
 * Replace weights, partners or both with a graph draw. Edge order and neuron IDs stay aligned
 * with the native graph, as in scripts/graph.mjs.
 */
export function applyGraphDraw(data, { weights = null, partners = null } = {}) {
  if (weights) {
    if (weights.byteLength !== data.E * 2) throw Error(`Weight file has ${weights.byteLength / 2} edges; expected ${data.E}`);
    data.weights = new Uint16Array(weights);
  }
  if (partners) {
    if (partners.byteLength !== data.E * 4) throw Error(`Partner file has ${partners.byteLength / 4} edges; expected ${data.E}`);
    const indices = new Uint32Array(partners);
    if (indices.some(id => id >= data.N)) throw Error('Invalid neuron index in partner file');
    data.indices = indices;
  }
  return data;
}
