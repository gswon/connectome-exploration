// Optional body telemetry for the live experiment viewer.
import { appendFileSync } from 'node:fs';

const legs = ['T1', 'T2', 'T3'].flatMap(segment => ['left', 'right'].map(side =>
  ['coxa', 'femur', 'tibia', 'tarsus', 'tarsus3', 'claw'].map(joint => `${joint}_${segment}_${side}`)));
const parts = ['thorax_collision', 'head_collision', 'abdomen_collision',
  ...[2, 3, 4, 5, 6, 7].map(i => `abdomen_${i}_collision`),
  'wing_left_membrane_collision', 'wing_right_membrane_collision'];

export function captureFlyPoses(file, fly, context) {
  const { mjd, model } = fly;
  const legIds = legs.map(leg => leg.map(name => model.body(name).id));
  const partIds = parts.map(name => model.geom(name).id);
  const thoraxId = fly.bid.thorax;
  const flyBodies = Array.from({ length: model.nbody }, (_, id) => model.body(id).name)
    .map((name, id) => [name, id])
    .filter(([name]) => name !== 'world' && name !== 'threat' && !name.startsWith('proxy'));
  const vector = (array, offset, length) => Array.from(array.subarray(offset, offset + length),
    value => Math.round(value * 1e5) / 1e5);
  const sizes = partIds.map(id => vector(model.geom_size, 3 * id, 3));

  return (ms, target) => {
    const positions = mjd.xpos, geomPositions = mjd.geom_xpos, geomRotations = mjd.geom_xmat;
    const state = fly.state();
    const threat = fly.env.threat;
    const frame = {
      ...context, ms, behavior: fly.behavior(state),
      center: vector(positions, 3 * thoraxId, 3),
      bodies: Object.fromEntries(flyBodies.map(([name, id]) => [
        name, [...vector(positions, 3 * id, 3), ...vector(mjd.xquat, 4 * id, 4)],
      ])),
      legs: legIds.map(ids => ids.map(id => vector(positions, 3 * id, 3))),
      parts: partIds.map((id, i) => [
        vector(geomPositions, 3 * id, 3), vector(geomRotations, 9 * id, 9), sizes[i],
      ]),
      marker: threat ? [threat.x, threat.y, threat.z] :
        target && ['food', 'female'].includes(context.cue) ? [target.x, target.y, 0] : null,
    };
    appendFileSync(file, JSON.stringify(frame) + '\n');
  };
}
