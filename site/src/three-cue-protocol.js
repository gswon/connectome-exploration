// One trial of the three-cue lab: timing, stimulus delivery, lesion and 50 ms spike-count recording.
// The headless runner (scripts/three_cue_trial.mjs) and the browser lab (src/lab/sim.worker.js)
// share this code, so a trial watched in the browser follows the archived protocol step for step.
import { loomCues, pursuitCues, protocol, retinalScreen } from '../scripts/retinal_benchmarks.mjs';

export { loomCues, pursuitCues, protocol };
export const threeCues = ['loom', 'female', 'food', 'blank'];
export const pulseCues = ['pulse', 'pulseBlank'];
export const cues = [...threeCues, ...pulseCues, ...loomCues, ...pursuitCues];
export const states = ['baseline', 'courtshipProxy'];
export const BIN_MS = 50;
export const FOOD_SOURCE = Object.freeze({ x: 2, y: 0 }); // cm in arena coordinates, shared across all runs

/** The matched control recorded with the same wiring, intervention, seed and state. */
export function matchedBlank(cue) {
  if (threeCues.includes(cue)) return 'blank';
  if (pulseCues.includes(cue)) return 'pulseBlank';
  return loomCues.includes(cue) ? 'loomBlank' : 'pursuitBlank';
}

export function validState(cue, state) {
  return state === 'baseline' || (state === 'courtshipProxy' && pursuitCues.includes(cue));
}

/** Onset, recorded window and trial end, all in simulated ms from the start of the run. */
export function trialTiming(cue) {
  const pulse = pulseCues.includes(cue);
  const visual = [...loomCues, ...pursuitCues].includes(cue);
  const onset = pulse ? 4000 : 2000;
  const start = pulse || visual ? 0 : onset - 1000;
  const end = onset + (pulse ? 6000 : visual ? Math.ceil(protocol(cue, 0).offset / BIN_MS) * BIN_MS + 1000 : 1000);
  return { pulse, visual, onset, start, end, binMs: BIN_MS };
}

/** Arena for every trial: empty, with a 6 cm radius. Pass a clone of DEFAULT_ENV. */
export function prepareEnv(env) {
  Object.assign(env, { obstacles: [], hazards: [], food: [], odors: [], bitterPatches: [] });
  env.arena.radius = 6;
  return env;
}

export function checkMask(mask) {
  if (!/^[A-Za-z0-9_]+$/.test(mask?.name) || !Array.isArray(mask.body_ids) ||
      (mask.name === 'intact') !== (mask.body_ids.length === 0)) throw Error('Invalid lesion mask');
  return mask;
}

/** Connectome indices for a lesion mask's body IDs. Throws on missing or duplicate IDs. */
export function maskIndices(mask, data) {
  checkMask(mask);
  const requested = new Set(mask.body_ids.map(String));
  const silenced = [];
  if (requested.size) {
    for (let i = 0; i < data.N; i++) if (requested.has(String(data.bodyIds[i]))) silenced.push(i);
  }
  if (silenced.length !== mask.body_ids.length) throw Error('Missing or duplicate lesion body IDs');
  return silenced;
}

/**
 * Drives one fly through one trial. Call step() until done, then finish().
 * onMs(ms, target) runs once per simulated millisecond, after stimulus updates and before physics.
 * onBin(index, counts) receives each completed 50 ms bin of spike counts (one byte per neuron).
 * hash, when given, fingerprints each delivered retinal luminance array.
 */
export class ThreeCueTrial {
  constructor({ fly, env, data, mem, cue, seed, silenced = [], state = 'baseline', directions = null,
    hash = null, onMs = null, onBin = null }) {
    if (!cues.includes(cue)) throw Error('Unknown cue: ' + cue);
    if (!validState(cue, state)) throw Error('Invalid state');
    Object.assign(this, trialTiming(cue));
    Object.assign(this, { fly, env, data, cue, seed, silenced, state, onMs, onBin, t: 0 });
    this.brain = fly.brain;
    this.delivered = new Float32Array(mem.memory.buffer, mem.graph.weights, data.E);
    this.cutEdges = 0;
    this.stateIndices = state === 'courtshipProxy' ? data.meta.types.flatMap((v, i) => /^pC1_/.test(v) ? [i] : []) : [];
    if (state === 'courtshipProxy') {
      if (!this.stateIndices.length) throw Error('Empty proxy population');
      env.stateDrive = { indices: this.stateIndices, hz: 100 };
    }
    this.retina = [];
    if (this.visual) {
      env.retinalScreen = lum => {
        const ms = fly.t - this.onset;
        const frame = retinalScreen(cue, directions, lum, ms);
        if (this.retina.at(-1)?.ms !== ms) this.retina.push(hash ? { ...frame, luminance_sha256: hash(lum) } : frame);
      };
    }
    if (this.pulse) env.vinegarPulse = { strength: 0, rates: { left: {}, right: {} } };
    this.driveLog = [];
    this.gammaBodyIds = this.pulse
      ? data.meta.types.flatMap((type, i) => /^KCg(?:-|$)/.test(type) ? [String(data.bodyIds[i])] : [])
      : [];
    if (this.pulse && !this.gammaBodyIds.length) throw Error('Empty gamma Kenyon-cell population');
    this.bins = new Uint8Array((this.end - this.start) / this.binMs * data.N);
    this.previous = new Uint32Array(data.N);
    this.poses = [];
    this.bearing = seed % 2 ? 0.6 : -0.6;
    this.target = undefined;
  }

  get done() { return this.t > this.end; }
  get ms() { return this.t - this.onset; }

  yaw() {
    const { fly } = this;
    return Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]);
  }

  /** Advance one simulated millisecond. */
  step() {
    const { fly, env, brain, data, cue, onset, start, end, binMs } = this;
    const t = this.t, width = data.N;
    if (t === start) this.previous.set(brain.spikeCount);
    if (t >= start && (t - start) % binMs === 0) {
      const state = fly.state();
      this.poses.push({ ms: t - onset, xyz_cm: state.pos, yaw_rad: this.yaw(), behavior: fly.behavior(state),
        alive: fly.alive, takeoffs: fly.flights, jumps: fly.jumps, court: fly.cmd?.court ?? 0, jumpT: fly.motor.jumpT });
      if (t > start) {
        const index = (t - start) / binMs - 1, offset = index * width;
        for (let i = 0; i < width; i++) {
          const n = brain.spikeCount[i] - this.previous[i];
          if (n < 0 || n > 255) throw Error('Invalid 50 ms count');
          this.bins[offset + i] = n;
        }
        if (this.pulse) this.driveLog.push({ binEndMs: t - onset, strength: env.vinegarPulse.strength,
          ratesHz: structuredClone(env.vinegarPulse.rates) });
        this.previous.set(brain.spikeCount);
        this.onBin?.(index, this.bins.subarray(offset, offset + width));
      }
    }
    if (t === onset) {
      for (const i of this.silenced) {
        const row = this.delivered.subarray(data.indptr[i], data.indptr[i + 1]);
        for (const w of row) if (w !== 0) this.cutEdges++;
        row.fill(0);
      }
      const [px, py] = this.poses.at(-1).xyz_cm;
      const a = this.yaw() + this.bearing;
      this.target = cue === 'food' ? FOOD_SOURCE : { x: px + 0.7 * Math.cos(a), y: py + 0.7 * Math.sin(a) };
      if (cue === 'loom') fly.launchThreat({ bearing: this.bearing, loomMs: 700, holdMs: 300 });
      if (cue === 'female') fly.others = [{ ...this.target, sex: 'f', yaw: a + Math.PI }];
      if (cue === 'food') env.odors = [{ ...this.target, odor: 'vinegar', strength: 1, sigma: 0.9 }];
    }
    if (this.pulse) env.vinegarPulse.strength = cue === 'pulse' && t >= onset && t < onset + 3000 ? 1 : 0;
    this.onMs?.(t - onset, this.target);
    if (t < end) fly.step();
    this.t++;
  }

  /** Confirm that every lesion removed transmission and stayed in force to the end. */
  finish() {
    if (this.silenced.length && !this.cutEdges) throw Error('Lesion removed no effective edges');
    for (const i of this.silenced) {
      if (this.delivered.subarray(this.data.indptr[i], this.data.indptr[i + 1]).some(w => w !== 0)) {
        throw Error('Lesioned outgoing transmission was restored during the trial');
      }
    }
  }
}
