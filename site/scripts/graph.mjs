import fs from 'node:fs';
import path from 'node:path';

function readArray(file, Type, edgeCount) {
  const bytes = fs.readFileSync(file);
  if (bytes.length !== edgeCount * Type.BYTES_PER_ELEMENT) throw Error('Incorrect edge count in ' + file);
  return new Type(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
}

// A draw can replace weights, partners, or both. Edge order and neuron IDs stay aligned.
export function loadGraph(spec, data) {
  if (spec === 'native') return { src: spec, weights: data.weights, indices: data.indices };
  const file = path.resolve(spec);
  const base = file.replace(/\.(json|u16|dst\.u32)$/, '');
  if (base !== file && !fs.existsSync(file)) throw Error('Missing graph file: ' + file);
  const hasWeights = fs.existsSync(base + '.u16');
  const hasPartners = fs.existsSync(base + '.dst.u32');
  if (!hasWeights && !hasPartners) throw Error('Missing graph draw: ' + base);
  const weights = hasWeights ? readArray(base + '.u16', Uint16Array, data.E) : data.weights;
  const indices = hasPartners ? readArray(base + '.dst.u32', Uint32Array, data.E) : data.indices;
  if (hasPartners && indices.some(id => id >= data.N)) throw Error('Invalid neuron index in ' + base);
  return { src: base, weights, indices };
}
