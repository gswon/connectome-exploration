const { steps, recordings } = window.threeCueReplay;
const el = id => document.getElementById(id);
const cueNames = { loom: 'Looming threat', female: 'Female decoy', food: 'Food odour', blank: 'Blank' };
const colors = ['#7ce9c3', '#c5c2fe', '#829a9b'];
let selected = 0;
let frame = 20;
let timer;

function canvas(id) {
  const node = el(id);
  const { width, height } = node.getBoundingClientRect();
  const density = window.devicePixelRatio || 1;
  node.width = width * density;
  node.height = height * density;
  const ctx = node.getContext('2d');
  ctx.scale(density, density);
  ctx.font = '11px system-ui';
  return { ctx, width, height };
}

function line(ctx, points, color, thickness = 1, dashed = false) {
  ctx.strokeStyle = color;
  ctx.lineWidth = thickness;
  ctx.setLineDash(dashed ? [4, 4] : []);
  ctx.beginPath();
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.stroke();
  ctx.setLineDash([]);
}

function dot(ctx, x, y, color, size = 4) {
  ctx.beginPath();
  ctx.arc(x, y, size, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

function bodyTrack(traces, step) {
  const { ctx, width, height } = canvas('track');
  const poses = traces.flatMap(trial => trial.poses);
  const hasTarget = ['female', 'food'].includes(step.cue);
  const xs = poses.map(p => p[1]);
  const ys = poses.map(p => p[2]);
  if (hasTarget) { xs.push(step.target.x); ys.push(step.target.y); }
  const midX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const midY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const scale = Math.min((width - 55) / Math.max(.5, Math.max(...xs) - Math.min(...xs)),
                         (height - 50) / Math.max(.5, Math.max(...ys) - Math.min(...ys)));
  const xy = (x, y) => [width / 2 + (x - midX) * scale, height / 2 - (y - midY) * scale];
  for (let x = width / 2 % 25; x < width; x += 25) line(ctx, [[x, 0], [x, height]], '#213336');
  for (let y = height / 2 % 25; y < height; y += 25) line(ctx, [[0, y], [width, y]], '#213336');
  if (hasTarget && frame >= 20) {
    const [x, y] = xy(step.target.x, step.target.y);
    dot(ctx, x, y, '#ffb470');
    ctx.fillStyle = '#ffb470';
    ctx.fillText('Target', Math.min(x + 8, width - 40), y - 7);
  }
  for (let i = traces.length - 1; i >= 0; i--) {
    const samples = traces[i].poses;
    const points = samples.map(p => xy(p[1], p[2]));
    line(ctx, points, '#3a4c50', 1, true);
    line(ctx, points.slice(0, frame + 1), colors[i], i === 0 ? 2.8 : 1.4, i === 2);
    const [x, y] = points[frame];
    if (i === 0) {
      const yaw = samples[frame][4];
      line(ctx, [[x, y], [x + 15 * Math.cos(yaw), y - 15 * Math.sin(yaw)]], colors[i], 2);
    }
    dot(ctx, x, y, colors[i], i === 0 ? 4.5 : 3);
  }
  const cm = scale > 100 ? 0.25 : 0.5;
  line(ctx, [[9, height - 15], [9 + cm * scale, height - 15]], '#a4b8b6');
  ctx.fillStyle = '#a4b8b6';
  ctx.fillText(cm + ' cm', 9, height - 20);
}

function neuralPlot(traces) {
  const { ctx, width, height } = canvas('series');
  const signal = el('signal').value;
  const rows = traces.map(trial => {
    if (signal === 'height') return trial.poses.map(pose => pose[3]);
    if (signal === 'spikes') return trial.spikes;
    return trial.factors.map(row => row[Number(signal)]);
  });
  const firstTime = signal === 'height' ? -1000 : -950;
  const minimum = Math.min(...rows.flat());
  const maximum = Math.max(...rows.flat());
  const margin = (maximum - minimum || .01) * .08;
  const min = minimum - margin;
  const max = maximum + margin;
  const x = ms => 53 + (ms + 1000) / 2000 * (width - 64);
  const y = v => height - 24 - (v - min) / (max - min || 1) * (height - 42);
  ctx.fillStyle = '#203432';
  ctx.fillRect(x(0), 8, x(1000) - x(0), height - 32);
  for (let i = 0; i < 4; i++) {
    const v = min + (max - min) * i / 3;
    line(ctx, [[x(-1000), y(v)], [x(1000), y(v)]], '#3a4c50');
    ctx.fillStyle = '#a4b8b6';
    ctx.fillText(signal === 'spikes' ? (v / 1000).toFixed(0) + 'k' : (signal === 'height' ? v.toFixed(3) : v.toFixed(0)), 4, y(v) + 4);
  }
  line(ctx, [[x(0), 8], [x(0), height - 24]], '#bacccd', 1, true);
  for (const [ms, label] of [[-1000, '−1 s'], [0, 'Onset'], [1000, '+1 s']]) {
    ctx.fillStyle = '#a4b8b6';
    ctx.fillText(label, x(ms) - (ms === 1000 ? 22 : 4), height - 6);
  }
  for (let i = rows.length - 1; i >= 0; i--) {
    line(ctx, rows[i].map((v, j) => [x(firstTime + 50 * j), y(v)]), colors[i], i === 0 ? 2 : 1.3, i === 2);
  }
  const marker = x(-1000 + frame * 50);
  line(ctx, [[marker, 8], [marker, height - 24]], colors[0], 1);
  const cursorBin = frame - (signal === 'height' ? 0 : 1);
  if (cursorBin >= 0) dot(ctx, marker, y(rows[0][cursorBin]), colors[0], 3.5);
}

function redraw() {
  const step = steps[selected];
  const traces = [recordings[step.trial], recordings[step.intact]];
  if (step.cue !== 'blank') traces.push(recordings[step.blank]);
  const pose = traces[0].poses[frame];
  el('time').value = pose[0];
  el('clock').textContent = (pose[0] > 0 ? '+' : '') + pose[0] + ' ms';
  el('state').textContent = pose[5] + ' · ' + pose[3].toFixed(3) + ' cm high';
  bodyTrack(traces, step);
  neuralPlot(traces);
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  el('play').textContent = 'Play';
}

function togglePlay() {
  if (timer !== undefined) { pause(); return; }
  if (frame === 40) frame = 0;
  el('play').textContent = 'Pause';
  redraw();
  timer = setInterval(() => {
    frame++;
    redraw();
    if (frame === 40) pause();
  }, 85);
}

const formatScore = score => score === null ? 'Blank reference' :
  (score > 0 ? '+' : '') + score.toFixed(4) + ' cm';

function selectTrial(index) {
  if (index < 0 || index >= steps.length) return;
  pause();
  selected = index;
  frame = 20;
  const step = steps[index];
  [...el('trials').querySelectorAll('button')].forEach((button, i) => {
    if (i === index) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  el('stage').textContent = 'Trial ' + (index + 1) + ' of ' + steps.length;
  el('trial-title').textContent = cueNames[step.cue] + ' · Lesion ' + step.arm;
  el('details').textContent = step.cells + ' neurons · ' + step.cutEdges.toLocaleString() +
    ' outgoing edges cut · Native wiring · Seed ' + step.seed + ' · MuJoCo ' + step.version;
  el('prev').disabled = index === 0;
  el('next').disabled = index === steps.length - 1;
  el('blank-key').hidden = step.cue === 'blank';
  el('endpoint').textContent = step.cue === 'blank' ? 'Behavior endpoint' :
    step.cue === 'loom' ? 'Peak rise above blank' : 'Approach above blank';
  el('score').textContent = formatScore(step.score);
  el('reference').textContent = formatScore(step.intactScore);
  el('caveat').textContent = step.cue === 'blank' ?
    'This trial supplies the intervention-matched blank. The lesion takes effect at 0 ms.' :
    'Cue and lesion begin at 0 ms. Scores describe one simulation seed.';
  redraw();
}

for (const [i, step] of steps.entries()) {
  const item = document.createElement('li');
  const button = document.createElement('button');
  const number = document.createElement('span');
  number.textContent = String(i + 1).padStart(2, '0');
  button.append(number, document.createTextNode(cueNames[step.cue] + ' · ' + step.arm));
  button.addEventListener('click', () => selectTrial(i));
  item.append(button);
  el('trials').append(item);
}
el('prev').onclick = () => selectTrial(selected - 1);
el('next').onclick = () => selectTrial(selected + 1);
el('play').onclick = togglePlay;
el('time').oninput = () => { pause(); frame = (Number(el('time').value) + 1000) / 50; redraw(); };
el('signal').onchange = () => {
  const value = el('signal').value;
  el('signal-title').textContent = el('signal').selectedOptions[0].textContent;
  const description = { spikes: 'All neurons · spikes per 50 ms bin', height: 'Recorded position above the arena floor (cm)' };
  el('signal-subtitle').textContent = description[value] ?? 'Projection onto the shared four-factor basis';
  redraw();
};
el('fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
window.addEventListener('keydown', event => {
  if (event.target.matches('button, input, select')) return;
  if (event.key === 'ArrowLeft') selectTrial(selected - 1);
  if (event.key === 'ArrowRight') selectTrial(selected + 1);
  if (event.code === 'Space') { event.preventDefault(); togglePlay(); }
});
new ResizeObserver(redraw).observe(el('track').parentElement);
selectTrial(0);
