// Shared plumbing for the full-brain runners (.conn-agents/tasks/fullbrain-plan.md, WP-B):
// paths and CLI, the panel file (config/fullbrain_panel.json), graph loading (--graph PATH|native),
// neuron selectors, NDJSON output with resume, the gain argument, and the closed-loop fly setup
// shared by fb_loom.mjs and fb_record.mjs (logic of scripts/nulls_threat_check.mjs and
// scripts/nulls_record_actions.mjs).
//
// The runners never read public/data/nulls/: a shuffled brain is always a file named on the command
// line, so they work where those files are absent (the Mac checkout, the HPC scratch folder).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { loadAll, loadNeuromod } from '../lib_node.mjs';
import { AREAS, areaIndex } from '../../src/nulls/areas.js';
import { LEG_ORDER } from '../../src/exp/gait.js';

export const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const REPO = path.resolve(SITE, '..');
const CWD0 = process.cwd();
process.chdir(SITE);   // lib_node.mjs and the sim read public/... relative to site/
/** a path given on the command line, resolved against the directory the runner was started from */
export const argPath = (p) => path.resolve(CWD0, p);
export { LEG_ORDER, AREAS };

// ---------------------------------------------------------------- CLI
/** --key value | --key=value | --flag. `spec` maps key -> default; a boolean default makes a flag.
 *  Unknown keys are an error, so a typo cannot silently run the default. */
export function parseArgs(spec, usage, argv = process.argv.slice(2)) {
  const out = { ...spec };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') { console.log(usage); process.exit(0); }
    if (!a.startsWith('--')) throw new Error(`unexpected argument '${a}'\n${usage}`);
    const eq = a.indexOf('='), k = a.slice(2, eq < 0 ? undefined : eq);
    if (!(k in spec)) throw new Error(`unknown option --${k}\n${usage}`);
    if (typeof spec[k] === 'boolean') { out[k] = eq < 0 ? true : a.slice(eq + 1) !== 'false'; continue; }
    const v = eq < 0 ? argv[++i] : a.slice(eq + 1);
    if (v == null) throw new Error(`--${k} needs a value`);
    out[k] = v;
  }
  return out;
}
export const numList = (s) => String(s).split(',').filter(Boolean).map(Number);
export const optNum = (v) => (v == null || v === '' ? null : Number(v));

// ---------------------------------------------------------------- files
export const sha256 = (buf) => crypto.createHash('sha256').update(buf).digest('hex');
export function readTyped(p, T, len = null) {
  const b = fs.readFileSync(p);
  if (b.byteLength % T.BYTES_PER_ELEMENT) throw new Error(`${p}: size ${b.byteLength} is not a multiple of ${T.BYTES_PER_ELEMENT}`);
  const a = new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  if (len != null && a.length !== len) throw new Error(`${p}: ${a.length} entries, expected ${len} (graph_w3.bin edge count)`);
  return { a, sha: sha256(b) };
}
/** the panel path: as given (relative to the start directory), else relative to the repo root */
export function resolvePanelPath(p = 'config/fullbrain_panel.json') {
  const f = [argPath(p), path.resolve(REPO, p)].find((x) => fs.existsSync(x));
  if (!f) throw new Error(`panel file not found: ${p}`);
  return f;
}
/** canonical hash of the generated index sets (pools, driven per stimulus, E_excluded) */
export const panelPoolsSha = (gen) => sha256(Buffer.from(JSON.stringify(gen))).slice(0, 16);
/** hashes of the data files the index sets were resolved against */
export const dataShas = () => Object.fromEntries(['meta.json', 'neurons.bin', 'bodymap.json'].map((f) => [f, sha256(fs.readFileSync(`public/data/${f}`)).slice(0, 16)]));
/** a built panel (fb_panel_build.mjs --write), checked against its own hashes and the data files */
export function loadPanel(p) {
  const f = resolvePanelPath(p), raw = fs.readFileSync(f), panel = JSON.parse(raw);
  if (!panel.pools || !panel.sha256_inputs) throw new Error(`${f} is not built: run node scripts/fullbrain/fb_panel_build.mjs --write`);
  const gen = { pools: panel.pools, driven: Object.fromEntries(panel.stimuli.map((s) => [s.id, s.driven])), E_excluded: panel.e3?.E_excluded };
  const want = { ...dataShas(), pools: panelPoolsSha(gen) }, bad = Object.keys(want).filter((k) => panel.sha256_inputs[k] !== want[k]);
  if (bad.length) throw new Error(`${f}: ${bad.join(', ')} do not match sha256_inputs (index sets edited by hand, or different data); rebuild the panel`);
  return { panel, path: f, sha: sha256(raw).slice(0, 16) };
}
/** --band: native-only descriptive seeds. 'all' = panel.band.seeds; N = its first N; a,b = explicit */
export function bandSeeds(arg, panel, g, seeds) {
  if (!arg) return [];
  if (g.method !== 'native') throw new Error('--band is for descriptive extra seeds of the native graph only');
  const all = panel.band?.seeds || [];
  if (arg !== 'all' && !/,/.test(arg) && !(Number.isInteger(Number(arg)) && Number(arg) >= 1 && Number(arg) <= all.length))
    throw new Error(`--band ${arg}: a bare number is a count, 1..${all.length}; give explicit seeds as a list (e.g. '1105,')`);
  const out = arg === 'all' ? all : /,/.test(arg) ? numList(arg) : all.slice(0, Number(arg));
  if (!out.length) throw new Error(`--band ${arg}: no seeds`);
  if (out.some((s) => seeds.includes(s))) throw new Error('--band seeds overlap the inferential seeds');
  return out;
}

let _D = null;
/** the native connectome (public/data), loaded once per process */
export function nativeData() { return (_D ||= loadAll()); }
export function brainAssets() {
  const f32 = (p) => { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
  return { size: f32('public/data/neuron_size.bin'), sign: f32('public/data/ntsign.bin'), wasm: fs.readFileSync('public/lif.wasm'),
    flyvisMap: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
}

// ---------------------------------------------------------------- graphs
/** --graph native | PATH. PATH names a draw by its base: <dir>/<method>.<index>[.u16|.dst.u32|.json].
 *  Whichever of <base>.u16 (weights) and <base>.dst.u32 (rewired targets, same row order) exist are
 *  applied over the native graph; <base>.json (WP-A sidecar) supplies method/index/role when present. */
export function loadGraph(spec, D, { method = null, index = null } = {}) {
  if (!spec || spec === 'native') return { method: method || 'native', index: index == null ? 0 : Number(index), src: 'native', files: {}, sidecar: null, weights: D.weights, indices: D.indices };
  const p = argPath(spec), base = p.replace(/\.(json|u16|dst\.u32)$/, '');
  if (p !== base && !fs.existsSync(p)) throw new Error(`graph file not found: ${p}`);
  const files = {};
  let weights = D.weights, indices = D.indices;
  if (fs.existsSync(`${base}.u16`)) { const r = readTyped(`${base}.u16`, Uint16Array, D.E); weights = r.a; files.u16 = r.sha.slice(0, 16); }
  if (fs.existsSync(`${base}.dst.u32`)) {
    const r = readTyped(`${base}.dst.u32`, Uint32Array, D.E); indices = r.a; files['dst.u32'] = r.sha.slice(0, 16);
    for (let k = 0; k < indices.length; k++) if (indices[k] >= D.N) throw new Error(`${base}.dst.u32: target ${indices[k]} at edge ${k} >= N`);
  }
  if (!Object.keys(files).length) throw new Error(`no ${base}.u16 or ${base}.dst.u32`);
  const sidecar = fs.existsSync(`${base}.json`) ? JSON.parse(fs.readFileSync(`${base}.json`)) : null;
  const m = path.basename(base).match(/^(.*)\.(\d+)$/);
  const ix = index ?? sidecar?.index ?? sidecar?.draw ?? (m ? m[2] : null);
  return { method: method || sidecar?.method || (m ? m[1] : path.basename(base)), index: ix == null ? null : Number(ix), role: sidecar?.role ?? null,
    src: base, files, sidecar, weights, indices };
}
/** the graph fields every record carries */
export const graphInfo = (g) => ({ src: g.src === 'native' ? 'native' : path.basename(g.src), files: g.files, role: g.role ?? null, hub_sha256: g.sidecar?.hub_sha256 ?? null });

/** --gain: a plain positive number (plan v2: no gain fitting; the fixed grid is 1, 0.7, 0.5) */
export function parseGain(v) {
  const g = v == null || v === '' ? 1 : Number(v);
  if (!(g > 0) || !Number.isFinite(g)) throw new Error(`--gain must be a positive number, got '${v}'`);
  return g;
}

// ---------------------------------------------------------------- selectors (panel builder only)
const RE_CHARS = /[\\^$*+?()[\]{}|]/;
/** resolve the selectors of panel.spec.pools and stimuli[].drive (see the panel's spec._doc) to
 *  sorted Int32Array index lists. Also gives the per-neuron leg-pool code used by the readouts. */
export function makeSelectors(D, panel) {
  const N = D.N, types = D.meta.types, inst = D.meta.instances, bm = D.bodymap;
  const sideOf = (i) => (D.side[i] === 1 ? 'left' : D.side[i] === 2 ? 'right' : /_L$/.test(inst[i]) ? 'left' : /_R$/.test(inst[i]) ? 'right' : 'mid');
  const legpoolOf = new Int8Array(N).fill(-1);
  const legPools = LEG_ORDER.map(() => new Set());   // a neuron listed in two muscle groups of one leg counts once
  for (const m of bm.muscles) {
    const g = m.name.match(/\bT([123])\b.*\b(left|right)\b/); if (!g) continue;
    const l = LEG_ORDER.indexOf(`T${g[1]}_${g[2]}`);
    for (const i of m.idx) { if (legpoolOf[i] >= 0 && legpoolOf[i] !== l) throw new Error(`neuron ${i} is in two leg pools`); legpoolOf[i] = l; legPools[l].add(i); }
  }
  let area = null;
  const areaOfN = () => (area ||= areaIndex(N, D.cls, D.sc, D.meta.classes, D.meta.superclasses));
  const memo = new Map();
  const uniq = (a) => Int32Array.from(new Set(a)).sort();
  const matchType = (k) => { if (!RE_CHARS.test(k)) return (t) => t === k; const re = new RegExp(`^(?:${k})$`); return (t) => re.test(t); };
  const stimDrive = (id) => {
    const s = (panel.stimuli || []).find((x) => x.id === id); if (!s) throw new Error(`unknown stimulus '${id}'`);
    return resolve(s.drive);
  };
  function resolve(sel) {
    if (typeof sel === 'string') {
      if (memo.has(sel)) { const r = memo.get(sel); if (!r) throw new Error(`pool '${sel}' is defined in terms of itself`); return r; }
      const def = panel.spec?.pools?.[sel]; if (!def) throw new Error(`unknown pool '${sel}'`);
      memo.set(sel, null);   // cycle guard
      const r = resolve(def); memo.set(sel, r); return r;
    }
    if (sel.minus) { const [a, ...rest] = sel.minus, drop = new Set(rest.flatMap((s) => [...resolve(s)])); return uniq([...resolve(a)].filter((i) => !drop.has(i))); }
    const out = [];
    if (sel.all) for (let i = 0; i < N; i++) out.push(i);
    if (sel.any) for (const s of sel.any) out.push(...resolve(s));
    if (sel.stimDrive) for (const id of sel.stimDrive === 'all' ? panel.stimuli.map((s) => s.id) : sel.stimDrive) out.push(...stimDrive(id));
    if (sel.ix) for (const i of sel.ix) { if (!(Number.isInteger(i) && i >= 0 && i < N)) throw new Error(`neuron index ${i} out of range`); out.push(i); }
    if (sel.types) {
      const ms = sel.types.map(matchType), side = sel.side || 'both';
      for (let i = 0; i < N; i++) if (ms.some((f) => f(types[i])) && (side === 'both' || sideOf(i) === side)) out.push(i);
    }
    if (sel.legpool) for (const name of sel.legpool === 'all' ? LEG_ORDER : sel.legpool) {
      const l = LEG_ORDER.indexOf(name); if (l < 0) throw new Error(`unknown leg pool '${name}'`); out.push(...legPools[l]);
    }
    if (sel.bodymap) for (const key of [sel.bodymap].flat()) {
      const [k, sub] = key.split('.');
      const v = bm[k]; if (!v) throw new Error(`bodymap has no '${k}'`);
      if (Array.isArray(v)) out.push(...v);
      else { if (sub && !v[sub]) throw new Error(`bodymap.${k} has no '${sub}'`); for (const [name, ix] of Object.entries(v)) if (!sub || name === sub) out.push(...ix); }
    }
    if (sel.muscle) { const re = new RegExp(sel.muscle); for (const m of bm.muscles) if (re.test(m.name)) out.push(...m.idx); }
    if (sel.sensorKind) for (const s of bm.sensors) if (s.kind === sel.sensorKind) out.push(...s.idx);
    if (sel.sensor) { const re = new RegExp(sel.sensor); for (const s of bm.sensors) if (re.test(s.name)) out.push(...s.idx); }
    if (sel.superclass) { const ks = new Set(sel.superclass.map((s) => D.meta.superclasses.indexOf(s))); if (ks.has(-1)) throw new Error(`unknown superclass in ${sel.superclass}`); for (let i = 0; i < N; i++) if (ks.has(D.sc[i])) out.push(i); }
    if (sel.area) { const ks = new Set(sel.area.map((a) => AREAS.findIndex(([k]) => k === a))); if (ks.has(-1)) throw new Error(`unknown area in ${sel.area}`);
      const a = areaOfN(); for (let i = 0; i < N; i++) if (ks.has(a[i])) out.push(i); }
    return uniq(out);
  }
  return { resolve, stimDrive, legpoolOf, legPools: legPools.map((p) => Int32Array.from(p).sort()), area: areaOfN, sideOf };
}

/** JSON with short values on one line and long objects/arrays of objects expanded (panel file) */
export function formatPanel(obj) {
  const fmt = (v, ind) => {
    const flat = JSON.stringify(v);
    if (v === null || typeof v !== 'object' || flat.length <= 110 || (Array.isArray(v) && v.every((x) => typeof x === 'number'))) return flat;
    const pad = ' '.repeat(ind + 2);
    if (Array.isArray(v)) return `[\n${v.map((x) => pad + fmt(x, ind + 2)).join(',\n')}\n${' '.repeat(ind)}]`;
    return `{\n${Object.entries(v).map(([k, x]) => `${pad}${JSON.stringify(k)}: ${fmt(x, ind + 2)}`).join(',\n')}\n${' '.repeat(ind)}}`;
  };
  return fmt(obj, 0) + '\n';
}

// ---------------------------------------------------------------- output
const round = (k, v) => (typeof v === 'number' && !Number.isInteger(v) ? (Number.isFinite(v) ? Math.round(v * 1e4) / 1e4 : null) : v);
export const recKey = (r) => [r.exp, r.method, r.index, r.seed, round('', r.gain), r.tag ?? '', r.stim ?? ''].join('|');   // gain rounded as written
/** Append-only NDJSON (never truncates good records). FILE.gz: gzip, one member per flush (multi-member
 *  gzip; Python's gzip.open and zcat read it). A torn tail from a killed job is repaired on open: the
 *  complete records are kept and rewritten. resume: skip records whose key is already in the file. */
export function ndjsonOut(file, { resume = false } = {}) {
  const p = argPath(file), gz = p.endsWith('.gz'), done = new Set();
  fs.mkdirSync(path.dirname(p), { recursive: true });
  if (fs.existsSync(p)) {
    const raw = fs.readFileSync(p);
    let text, torn = false;
    if (!gz) text = raw.toString('utf8');
    else try { text = zlib.gunzipSync(raw).toString('utf8'); } catch { torn = true; text = zlib.gunzipSync(raw, { finishFlush: zlib.constants.Z_SYNC_FLUSH }).toString('utf8'); }
    const lines = text.split('\n'), good = [];
    if (lines.length && lines[lines.length - 1] !== '') torn = true;   // unterminated last line
    for (const line of lines) { if (!line.trim()) continue; try { const r = JSON.parse(line); good.push(line); if (resume) done.add(recKey(r)); } catch { torn = true; } }
    if (torn) {
      const body = good.length ? good.join('\n') + '\n' : '';
      fs.writeFileSync(`${p}.tmp`, gz ? zlib.gzipSync(body) : body); fs.renameSync(`${p}.tmp`, p);
      console.warn(`${p}: torn tail repaired, ${good.length} complete records kept`);
    }
  }
  let buf = [];
  const flush = () => { if (buf.length) { fs.appendFileSync(p, zlib.gzipSync(buf.join(''))); buf = []; } };
  if (gz) { process.on('exit', flush); for (const sig of ['SIGTERM', 'SIGINT']) process.once(sig, () => { flush(); process.exit(128 + (sig === 'SIGTERM' ? 15 : 2)); }); }
  return { path: p, has: (r) => done.has(recKey(r)), flush,
    write(r) { const line = JSON.stringify(r, round) + '\n'; if (gz) { buf.push(line); if (buf.length >= 16) flush(); } else fs.appendFileSync(p, line); done.add(recKey(r)); } };
}
export const stringifyRounded = (o) => JSON.stringify(o, round);

// ---------------------------------------------------------------- closed loop (FlyAgent + MuJoCo + flyvis)
let _fly = null;
/** body, vision and MuJoCo assets for the closed-loop runners, loaded once */
export async function flyAssets() {
  if (_fly) return _fly;
  const { default: loadMujoco } = await import('@mujoco/mujoco');
  const { parseFlyVis } = await import('../../src/flyvis.js');
  const fb = fs.readFileSync('public/vision/flyvis.bin');
  const vision = { model: parseFlyVis(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength), JSON.parse(fs.readFileSync('public/vision/flyvis.json')), JSON.parse(fs.readFileSync('public/vision/flyvis_inputs.json'))),
    map: JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')) };
  return (_fly = { ...brainAssets(), gait: JSON.parse(fs.readFileSync('public/body/gait.json')), flyXML: fs.readFileSync('public/body/fly_physics.xml', 'utf8'),
    calib: JSON.parse(fs.readFileSync('public/data/brain_params.json')), vision, mj: await loadMujoco() });
}
/** one fly in descending mode on graph g, with wSyn scaled by gain. Same setup as nulls_threat_check.mjs. */
export async function makeFly(D, g, { seed, gain = 1, env, pos = [0, 0], yaw = 0, params = null }) {
  const A = await flyAssets();
  const { FlyAgent } = await import('../../src/sim/fly.js');
  const { allocBrainMemory, attachBrain, attachEyes } = await import('../../src/brainsetup.js');
  const calib = params ? JSON.parse(fs.readFileSync(params)) : A.calib;
  const opts = { ...calib, wSyn: calib.wSyn * gain };
  const data = { ...D, weights: g.weights, indices: g.indices, superclass: D.sc };
  const mem = allocBrainMemory(data, A.size, A.sign, opts, 1, A.vision);
  const brain = await attachBrain(A.wasm, mem, 0, data, seed);
  const fly = new FlyAgent({ mj: A.mj, flyXML: A.flyXML, env, data, size: A.size, sign: A.sign, bodymap: D.bodymap, gait: A.gait, pos, yaw, id: 0, mode: 'descending',
    brainOpts: opts, neuromod: loadNeuromod(), vision: true, brain, flyvis: { eyes: attachEyes(brain.instance, mem, 0), map: A.vision.map, gain: 150 } });
  return { fly, brain, data };
}
