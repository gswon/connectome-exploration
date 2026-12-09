// Verify the samples consumed by FlyVis against the saved eye geometry.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {retinalScreen, protocol} from './retinal_benchmarks.mjs';

const eyes = JSON.parse(fs.readFileSync('public/vision/flyvis_map.json')).eyes;
const directions = [...eyes.L.dirs, ...eyes.R.dirs];
const pixels = new Float32Array(directions.length);
const sample = (cue, ms) => {
  const f = retinalScreen(cue, directions, pixels, ms);
  return {...f, luminance_sha256: createHash('sha256').update(pixels).digest('hex')};
};
const end = protocol('expansion', 0).motionEnd;
for (let ms=2000; ms<end; ms+=20) {
  const expand = sample('expansion',ms);
  const contract = sample('contraction',end-(ms-2000));
  assert(Math.abs(expand.diameter-contract.diameter)<1e-9);
  assert.equal(expand.luminance_sha256,contract.luminance_sha256);
  sample('luminance',ms);
  assert(new Set(pixels).size<=2);
}
for (const cue of ['loomBlank','pursuitBlank']) {
  for(const t of [-2000,0,1000,2500,4000]) {
    sample(cue,t);
    assert(pixels.every(p=>p===.5));
  }
}
for (const path of process.argv.slice(2)) {
  const meta = JSON.parse(fs.readFileSync(path));
  for (const f of meta.retina ?? []) assert.deepEqual(sample(meta.cue,f.ms),f);
}
console.log('Verified head-centred eye samples, reversed angular trajectory and blank fields.');
