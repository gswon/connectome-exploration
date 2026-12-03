// Brain areas used by the Newer-approach pages and the full-brain runners (scripts/fullbrain/).
// Built from the annotated class and superclass, since the site data has no neuropil labels.
// One module so the "Watch the fly" page (live.js) and the Node runners cannot disagree.
// No DOM and no imports: it runs in the browser and in Node.

export const AREAS = [
  ['eyes', 'Eyes (photoreceptors)'], ['optic', 'Optic lobes (vision)'], ['smell', 'Smell (antennal lobe)'],
  ['taste', 'Taste'], ['touch', 'Touch and body sense'], ['temp', 'Temperature and humidity'],
  ['kc', 'Mushroom body (learning)'], ['mbon', 'Mushroom body output'], ['dan', 'Dopamine (reward and punishment)'],
  ['cx', 'Central complex (navigation)'], ['brain', 'Other central brain'], ['desc', 'Brain to body commands'],
  ['asc', 'Body to brain signals'], ['cord', 'Nerve cord circuits'], ['motor', 'Motor neurons'],
  ['senses', 'Other senses'], ['other', 'Hormone and other cells'],
];
const BY_CLASS = { visual: 'eyes', ALPN: 'smell', ALLN: 'smell', ALIN: 'smell', ALON: 'smell', olfactory: 'smell',
  gustatory: 'taste', mechanosensory: 'touch', mechanosensory_proprioceptive: 'touch', mechanosensory_tactile: 'touch',
  mechanosensory_tbc: 'touch', hygrosensory: 'temp', thermosensory: 'temp', Kenyon_Cell: 'kc', MBON: 'mbon', DAN: 'dan',
  CX: 'cx', chemosensory: 'senses', unknown_sensory: 'senses' };
/** area key of a neuron from its class name and superclass name (both strings, '' when missing) */
export function areaOf(cls, sc) {
  if (BY_CLASS[cls]) return BY_CLASS[cls];
  if (sc === 'ol_sensory') return 'eyes';
  if (sc.startsWith('ol_') || sc.startsWith('visual_')) return 'optic';
  if (sc === 'descending_neuron' || sc.endsWith('_descending')) return 'desc';
  if (sc === 'ascending_neuron' || sc.endsWith('_ascending') || sc === 'sensory_ascending_tbc') return 'asc';
  if (sc === 'vnc_intrinsic' || sc === 'vnc_tbc') return 'cord';
  if (sc.endsWith('_motor') || sc.endsWith('_efferent')) return 'motor';
  if (sc.includes('sensory')) return 'senses';
  if (sc === 'cb_intrinsic') return 'brain';
  return 'other';
}

/** per-neuron area index into AREAS (Uint8Array of length N). cls and sc are the per-neuron class and
 *  superclass codes; classes and superclasses are the name tables of meta.json. */
export function areaIndex(N, cls, sc, classes, superclasses) {
  const key = Object.fromEntries(AREAS.map(([k], i) => [k, i])), out = new Uint8Array(N);
  for (let i = 0; i < N; i++) out[i] = key[areaOf(classes[cls[i]] || '', superclasses[sc[i]] || '')];
  return out;
}
