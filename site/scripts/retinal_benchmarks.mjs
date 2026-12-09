// Retinal coordinates are the nominal azimuth/elevation of each FlyVis column.
export const loomCues = ['expansion', 'contraction', 'luminance', 'loomBlank'];
export const pursuitCues = ['moving', 'pursuitBlank'];
const rad = Math.PI / 180;
const remaining = diameter => 40 / Math.tan(diameter * rad / 2);
const travel = remaining(5) - remaining(90);
export function protocol(cue, ms) {
  const pursuit = pursuitCues.includes(cue);
  const motionStart = pursuit ? 0 : 2000;
  const motionEnd = motionStart + (pursuit ? 2000 : travel);
  const offset = pursuit ? motionEnd : motionEnd + 2000;
  const visible = ms >= 0 && ms < offset && !cue.endsWith('Blank');
  const elapsed = Math.min(travel, Math.max(0, ms - motionStart));
  const diameter = pursuit ? 28 : 2 / rad * Math.atan(40 /
    (remaining(5) - (cue === 'contraction' ? travel - elapsed : elapsed)));
  const phase = Math.min(2000, Math.max(0, ms));
  const bearing = pursuit ? -37.5 + 0.075 * Math.min(phase, 2000 - phase) : 0;
  return { ms, visible, diameter, bearing, speed: pursuit && visible ? (phase < 1000 ? 75 : -75) : 0,
    motionStart, motionEnd, offset, background: 0.5, foreground: cue === 'luminance' ?
      0.5 * (1 - Math.min(1, (diameter / 60) ** 2)) : 0 };
}

export function retinalScreen(cue, directions, luminance, ms) {
  const f = protocol(cue, ms);
  const x = Math.cos(f.bearing * rad), y = Math.sin(f.bearing * rad);
  const limit = Math.cos((cue === 'luminance' ? 60 : f.diameter) / 2 * rad);
  let darkColumns = 0;
  for (let i = 0; i < directions.length; i++) {
    const d = directions[i];
    const inside = f.visible && d[0] * x + d[1] * y >= limit;
    luminance[i] = inside ? f.foreground : f.background;
    if (inside) darkColumns++;
  }
  return { ...f, darkColumns };
}
