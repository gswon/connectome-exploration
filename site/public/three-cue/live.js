const view = document.getElementById('fly-view');
const el = id => view?.querySelector('#arena-' + id) || (view || document).querySelector('#' + id);
const cues = { blank: 'Blank control', loom: 'Looming threat', female: 'Female decoy', food: 'Food odour' };
const cueSelect = document.getElementById('cue');
const previewFiles = {
  loom: './live-preview.json',
  female: './live-preview-female.json',
  food: './live-preview-food.json',
};
const recordings = new Map();
let previewRequest = 0;
let preview = [];
let frame;
let index = 0;
let timer;
let watching = false;
let mode = 'Recorded preview';
let arena;

const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const radians = degrees => degrees * Math.PI / 180;

function trail(ctx, points, color, width) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.stroke();
}

function bodyShape(ctx, part, view, color, edge) {
  const [position, rotation, sizes] = part;
  const [x, y] = view.project(position);
  const axes = sizes.map((s, i) => [rotation[i] * s, rotation[i + 3] * s, rotation[i + 6] * s]);
  const u = axes.map(axis => dot(axis, view.right) * view.scale);
  const v = axes.map(axis => dot(axis, view.down) * view.scale);
  const xx = dot(u, u), xy = dot(u, v), yy = dot(v, v);
  const delta = Math.hypot(xx - yy, 2 * xy);
  const major = Math.sqrt(Math.max(0, (xx + yy + delta) / 2));
  const minor = Math.sqrt(Math.max(0, (xx + yy - delta) / 2));
  const turn = Math.atan2(2 * xy, xx - yy) / 2;
  const lighting = ctx.createRadialGradient(x - major * .22, y - major * .24, 0, x, y, major || 1);
  lighting.addColorStop(0, color);
  lighting.addColorStop(1, edge);
  ctx.beginPath();
  ctx.ellipse(x, y, major, minor, turn, 0, 2 * Math.PI);
  ctx.fillStyle = lighting;
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = .7;
  ctx.stroke();
}

function bodyRadii(i, sizes) {
  const [radius, halfLength] = sizes;
  // MuJoCo cylinders store radius and half-length, with length along local z.
  if (i >= 2 && i <= 7) return [radius, radius, halfLength];
  if (i === 8) return [radius, radius, radius];
  return sizes;
}

function draw() {
  if (!frame) return;
  const detailed = !!arena && !!frame.bodies;
  if (el('arena-canvas')) {
    el('arena-canvas').hidden = !detailed;
    el('fly').hidden = detailed;
    el('reset-camera').hidden = !detailed;
  }
  if (detailed) {
    arena.draw(frame);
    return;
  }
  const canvas = el('fly');
  const { width, height } = canvas.getBoundingClientRect();
  const density = window.devicePixelRatio || 1;
  canvas.width = width * density;
  canvas.height = height * density;
  const ctx = canvas.getContext('2d');
  ctx.scale(density, density);
  const xMid = width / 2, yMid = height * .43;
  const angle = radians(Number(el('angle').value));
  const tilt = radians(38);
  const right = [Math.cos(angle), Math.sin(angle), 0];
  const down = [-Math.sin(angle) * Math.sin(tilt), Math.cos(angle) * Math.sin(tilt), -Math.cos(tilt)];
  const towards = [Math.sin(angle) * Math.cos(tilt), -Math.cos(angle) * Math.cos(tilt), -Math.sin(tilt)];
  const scale = Math.min(width, height) * 1.62 * Number(el('zoom').value) / 100;
  const center = frame.center;
  const focus = [center[0], center[1], Math.max(.115, center[2])];
  const project = p => {
    const relative = p.map((value, i) => value - focus[i]);
    return [xMid + scale * dot(relative, right), yMid + scale * dot(relative, down)];
  };
  const view = { project, scale, right, down };
  const background = ctx.createRadialGradient(xMid, yMid, 6, xMid, yMid, Math.max(width, height) * .75);
  background.addColorStop(0, '#24393a');
  background.addColorStop(1, '#0e1719');
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);
  const [gridX, gridY] = center.slice(0, 2).map(p => Math.round(p * 10) / 10);
  for (let i = -15; i <= 15; i++) {
    const x = gridX + i * .1, y = gridY + i * .1;
    trail(ctx, [project([x, gridY - 1.5, 0]), project([x, gridY + 1.5, 0])], '#294245', 1);
    trail(ctx, [project([gridX - 1.5, y, 0]), project([gridX + 1.5, y, 0])], '#294245', 1);
  }
  const [sx, sy] = project([center[0], center[1], 0]);
  const shadow = ctx.createRadialGradient(sx, sy, 0, sx, sy, scale * .18);
  shadow.addColorStop(0, '#050809b8');
  shadow.addColorStop(1, '#05080900');
  ctx.fillStyle = shadow;
  ctx.fillRect(sx - scale * .18, sy - scale * .18, scale * .36, scale * .36);

  const visible = [];
  for (const leg of frame.legs) {
    const depth = dot(leg[2], towards);
    visible.push({ depth, paint() {
      const points = leg.map(project);
      trail(ctx, points, '#21150f', Math.max(2, scale * .008));
      trail(ctx, points, '#ad7741', Math.max(1, scale * .0032));
      for (const p of points.slice(1, 4)) {
        ctx.fillStyle = '#e8b97a';
        ctx.beginPath();
        ctx.arc(...p, Math.max(1.3, scale * .003), 0, 2 * Math.PI);
        ctx.fill();
      }
    } });
  }
  for (const [i, part] of frame.parts.entries()) {
    const colors = i >= 9 ? ['#b5dedbb0', '#45676a64'] :
      i === 1 ? ['#e6956e', '#762a1c'] : ['#dcae71', '#56341d'];
    const shape = [part[0], part[1], bodyRadii(i, part[2])];
    visible.push({ depth: dot(part[0], towards), paint: () => bodyShape(ctx, shape, view, ...colors) });
  }
  visible.sort((a, b) => a.depth - b.depth).forEach(item => item.paint());

  if (frame.marker) {
    const [x, y] = project(frame.marker);
    const nearX = Math.min(width - 22, Math.max(22, x));
    const nearY = Math.min(height - 26, Math.max(22, y));
    if (frame.cue === 'loom' && x === nearX && y === nearY) {
      const radius = scale * .35;
      const shading = ctx.createRadialGradient(x, y, 0, x, y, radius);
      shading.addColorStop(0, '#181519d9');
      shading.addColorStop(1, '#85563b38');
      ctx.beginPath();
      ctx.fillStyle = shading;
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.strokeStyle = '#ffce9a';
    ctx.strokeRect(nearX - 4, nearY - 4, 8, 8);
    ctx.fillStyle = '#ffce9a';
    ctx.font = '12px system-ui';
    ctx.textAlign = nearX > width / 2 ? 'right' : 'left';
    ctx.fillText(cues[frame.cue], nearX + (nearX > width / 2 ? -9 : 9), nearY - 9);
  }
  ctx.font = '12px system-ui';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#a4b8b6';
  ctx.fillText('0.1 cm', 15, height - 19);
  trail(ctx, [[15, height - 12], [15 + scale * .1, height - 12]], '#a4b8b6', 1.2);
}

function show(next) {
  frame = next;
  el('preview-status').hidden = true;
  el('source').textContent = mode + ' · MuJoCo ' + frame.mujoco;
  el('trial').textContent = cues[frame.cue] + ' · ' + frame.wiring + ' · ' + frame.lesion + ' · seed ' + frame.seed;
  el('clock').textContent = (frame.ms > 0 ? '+' : '') + frame.ms + ' ms';
  el('cue-title').textContent = cues[frame.cue];
  const phase = frame.ms < 0 ? 'Baseline' : frame.cue === 'blank' ? 'Blank window' : 'Cue window';
  el('state').textContent = phase + ' · ' + frame.behavior + ' · Thorax ' + frame.center[2].toFixed(3) + ' cm';
  const foodVisible = frame.cue === 'food' && !!frame.marker;
  el('food-map').hidden = !foodVisible;
  if (foodVisible) {
    for (const [id, [x, y]] of [['fly-point', frame.center], ['food-point', frame.marker]]) {
      el(id).setAttribute('cx', x);
      el(id).setAttribute('cy', -y);
    }
    const distance = Math.hypot(frame.center[0] - frame.marker[0], frame.center[1] - frame.marker[1]);
    el('food-range').textContent = distance.toFixed(2) + ' cm apart';
  }
  draw();
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  el('play').textContent = 'Play preview';
}

function seek(next) {
  index = next;
  el('time').value = index;
  if (preview[index]) show(preview[index]);
}

function clearFrame(message) {
  frame = undefined;
  el('food-map').hidden = true;
  el('arena-canvas').hidden = true;
  el('fly').hidden = true;
  el('reset-camera').hidden = true;
  el('preview-status').textContent = message;
  el('preview-status').hidden = false;
  el('clock').textContent = '';
  el('state').textContent = '';
}

async function loadPreview(cue) {
  const request = ++previewRequest;
  preview = [];
  el('source').textContent = 'Recorded preview';
  el('trial').textContent = cues[cue];
  clearFrame('Loading ' + cues[cue].toLowerCase() + ' recording…');
  el('play').disabled = el('time').disabled = true;
  try {
    let frames = recordings.get(cue);
    if (!frames) {
      const response = await fetch(previewFiles[cue]);
      if (!response.ok) throw new Error('Recording unavailable');
      frames = await response.json();
      if (!frames.length || frames.some(sample => sample.cue !== cue)) {
        throw new Error('Recording does not match the selected cue');
      }
      recordings.set(cue, frames);
    }
    if (request !== previewRequest) return;
    preview = frames;
    el('time').max = frames.length - 1;
    el('play').disabled = el('time').disabled = false;
    seek(Math.max(0, frames.findIndex(sample => sample.ms === -500)));
  } catch (error) {
    if (request !== previewRequest) return;
    clearFrame(cues[cue] + ' preview unavailable.');
    console.warn('Unable to load the arena recording', error);
  }
}

function watch(enabled) {
  pause();
  watching = enabled;
  mode = enabled ? 'Live simulation' : 'Recorded preview';
  el('preview-controls').hidden = enabled;
  el('preview').hidden = !enabled;
  if (!enabled) loadPreview(cueSelect.value);
  else {
    previewRequest++;
    el('source').textContent = 'Live simulation';
    el('trial').textContent = 'Waiting for the first frame';
    clearFrame('Connecting to the live trial…');
  }
}

el('play').onclick = () => {
  if (!preview.length) return;
  if (timer !== undefined) { pause(); return; }
  if (index === preview.length - 1) seek(0);
  el('play').textContent = 'Pause';
  timer = setInterval(() => { seek(index + 1); if (index === preview.length - 1) pause(); }, 25);
};
el('time').oninput = () => { pause(); seek(Number(el('time').value)); };
el('angle').oninput = el('zoom').oninput = draw;
el('watch').onclick = () => watch(true);
el('preview').onclick = () => watch(false);
cueSelect.addEventListener('change', () => watch(false));
window.addEventListener('watch-experiment', () => watch(true));
new ResizeObserver(draw).observe(el('fly'));
if (el('arena-canvas')) {
  import('./arena-renderer/arena.js').then(({ createArena }) => {
    // The public demo server mounts its page at the root. Vite serves this
    // same page one level below the site's asset base.
    const base = new URL(location.pathname.includes('/three-cue/') ? '../' : './', location.href).href;
    return createArena(el('arena-canvas'), base);
  }).then(renderer => {
    arena = renderer;
    el('geometry-note').textContent = 'Drag to orbit · Scroll to zoom';
    el('legacy-camera').hidden = true;
    el('reset-camera').onclick = () => arena.reset();
    draw();
  }).catch(error => {
    console.warn('Detailed fly view unavailable', error);
    el('geometry-note').textContent = 'Geometry preview · use angle and zoom';
    el('legacy-camera').hidden = false;
  });
}
loadPreview(cueSelect.value);

let local = false;
async function poll() {
  try {
    const response = await fetch('./api/live');
    if (!response.ok) throw new Error('Live connection unavailable');
    const { live, status } = await response.json();
    if (!live) return;
    local = live;
    el('live-controls').hidden = false;
    if (status) {
      el('watch').hidden = !status.frame;
      window.dispatchEvent(new CustomEvent('arena-run-state', { detail: status.state }));
      el('job').textContent = status.message + ' · ' + status.completed + '/' + status.total + ' trials';
      if (watching && status.frame) {
        mode = status.state === 'complete' ? 'Completed run' : 'Live simulation';
        show(status.frame);
      }
    }
    setTimeout(poll, 650);
  } catch (error) {
    if (local) {
      el('job').textContent = 'Reconnecting to the local runner…';
      setTimeout(poll, 1500);
    }
  }
}
poll();
