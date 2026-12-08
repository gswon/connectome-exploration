// sign of fast synaptic effect by predicted transmitter: unknown, ACh, GABA, Glu, DA, 5HT, OA, histamine
// (unknown = 0: no invented sign; monoamines excitatory as in Shiu et al. unless overridden via ntSign)
export const EXC_SIGN = [0, 1, -1, -1, 1, 1, 1, -1];
export const DEFAULTS = {
  dt: 0.5, vRest: -52, vThresh: -45, vReset: -52, tauM: 20, tauSyn: 5, tRef: 2.2, delay: 1.8,
  wSyn: 0.275, noise: 0, traceTau: 30,
  adaptInc: 2.0, adaptTau: 100,   // spike-frequency adaptation: threshold rises adaptInc mV per spike, decays with adaptTau ms
  depU: 0.2, depTau: 200,          // short-term synaptic depression (per presynaptic neuron): resource x -= depU*x per spike, recovers with depTau
  inScale: null, outScale: null, minSyn: 1, sensoryMask: null, ntSign: null, preSign: null,
  preInh: 0,   // presynaptic gain control on driven (sensory) neurons: release scaled by 1/(1 + preInh*|gI|). See src/wasm/lif.c.
  coba: false, eExc: 0, eInh: -70, inhGain: 1,   // conductance-based synapses: reversal potentials (mV); weights calibrated to wSyn PSP at rest
  // preSign: per-neuron graded sign (overrides nt table)
};
