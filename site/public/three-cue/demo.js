const el = id => document.getElementById(id);
const cueNames = { loom: 'Looming threat', female: 'Female decoy', food: 'Food odour' };
const conditionNames = { wiring: 'Global weight shuffle', A: 'Lesion A', B: 'Lesion B', AB: 'Combined lesion A+B' };
const descriptions = {
  wiring: 'The shuffle moves synaptic weights among effective edges and keeps the same partners.',
  A: 'Lesion A cuts outgoing transmission from six mushroom body output neurons.',
  B: 'Lesion B cuts outgoing transmission from 311 visual-pathway neurons.',
  AB: 'The combined lesion cuts outgoing transmission from both neuron groups.',
};
const cueColor = '#326449', blankColor = '#795a92', tickColor = '#55625b';
const stages = {
  record: ['Record cue and blank', 'The same seed sets the starting conditions for each cue–blank pair. The dashed line marks cue onset.'],
  subtract: ['Subtract the matched blank', 'Compare each 50 ms bin with the corresponding blank bin. Positive values mean extra spikes across the population.'],
  compare: ['Compare the two conditions', 'Each bar is a cue-minus-blank behavioral score for one seed. Each panel uses the same scale.'],
};
let selection;
let stage = 'compare';
let frame = 20;
let timer;
let polling;
let liveAvailable = false;

function surface(id) {
  const target = el(id);
  const { width, height } = target.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  target.width = width * scale;
  target.height = height * scale;
  const ctx = target.getContext('2d');
  ctx.scale(scale, scale);
  ctx.font = '12px system-ui';
  return { ctx, width, height };
}

function stroke(ctx, points, color, dashed = false) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.7;
  ctx.setLineDash(dashed ? [5, 4] : []);
  points.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.stroke();
  ctx.setLineDash([]);
}

function axes(plot, values, format) {
  const { ctx, width, height } = plot;
  const lo = Math.min(0, ...values), hi = Math.max(0, ...values);
  const margin = (hi - lo || 1) * .1;
  const y = v => height - 26 - (v - lo + margin) / (hi - lo + 2 * margin) * (height - 45);
  for (const v of [...new Set([lo, 0, hi])]) {
    stroke(ctx, [[57, y(v)], [width - 12, y(v)]], '#c5cec2');
    ctx.fillStyle = tickColor;
    ctx.fillText(format(v), 2, y(v) + 4);
  }
  return y;
}

function recordedEndpoint(arm, cue) {
  const distance = pose => Math.hypot(pose[1] - arm.target.x, pose[2] - arm.target.y);
  const read = cue === 'loom'
    ? poses => Math.max(...poses.slice(20).map(p => p[3]))
    : poses => distance(poses[20]) - distance(poses.at(-1));
  return [read(arm.trial), read(arm.blank)];
}

function recordedSignal(arm, cue) {
  return [arm.trial, arm.blank].map(poses => {
    const start = poses[20];
    if (cue === 'loom') return poses.map(p => p[3] - start[3]);
    const distance = p => Math.hypot(p[1] - arm.target.x, p[2] - arm.target.y);
    return poses.map(p => distance(start) - distance(p));
  });
}

function recordTrack(id, arm, cue, range) {
  const { ctx, width, height } = surface(id);
  const y = axes({ ctx, width, height }, range, v => v.toFixed(2));
  const x = index => 57 + index / 40 * (width - 69);
  stroke(ctx, [[x(20), 9], [x(20), height - 26]], tickColor, true);
  const series = recordedSignal(arm, cue);
  series.forEach((values, i) => stroke(ctx, values.map((v, j) => [x(j), y(v)]), i ? blankColor : cueColor, Boolean(i)));
  stroke(ctx, [[x(frame), 9], [x(frame), height - 26]], '#233a2c');
  ctx.fillStyle = tickColor;
  ctx.fillText('−1 s', x(0), height - 5);
  ctx.fillText('Onset', x(20) - 10, height - 5);
  ctx.fillText('+1 s', x(40) - 22, height - 5);
}

function subtractTrack(id, values, range) {
  const { ctx, width, height } = surface(id);
  const y = axes({ ctx, width, height }, range, v => Math.round(v).toLocaleString());
  const x = index => 57 + index / 40 * (width - 69);
  stroke(ctx, [[x(20), 9], [x(20), height - 26]], tickColor, true);
  stroke(ctx, values.map((v, i) => [x(i + 1), y(v)]), cueColor);
  stroke(ctx, [[x(frame), 9], [x(frame), height - 26]], '#233a2c');
  ctx.fillStyle = tickColor;
  ctx.fillText('−1 s', x(0), height - 5);
  ctx.fillText('Onset', x(20) - 10, height - 5);
  ctx.fillText('+1 s', x(40) - 22, height - 5);
}

function comparisonBars(id, index, data, range) {
  const { ctx, width, height } = surface(id);
  const precision = Math.max(...range.map(Math.abs)) < .01 ? 4 : 2;
  const y = axes({ ctx, width, height }, range, v => v.toFixed(precision));
  const slot = (width - 69) / data.length;
  for (const [i, row] of data.entries()) {
    const score = row.arms[index].score;
    const x = 57 + slot * (i + .5);
    const bar = Math.min(70, slot * .52);
    ctx.fillStyle = index ? blankColor : cueColor;
    ctx.fillRect(x - bar / 2, Math.min(y(0), y(score)), bar, Math.abs(y(score) - y(0)));
    ctx.fillStyle = tickColor;
    ctx.textAlign = 'center';
    ctx.fillText('Seed ' + row.seed, x, height - 5);
  }
}

const cm = n => (n > 0 ? '+' : '') + n.toFixed(4) + ' cm';
const mean = values => values.reduce((sum, x) => sum + x, 0) / values.length;
const clock = () => (frame > 20 ? '+' : '') + (frame * 50 - 1000) + ' ms';

function draw() {
  if (!selection?.data.length) return;
  const { cue, data } = selection;
  const current = data[Number(el('seed').value) || 0];
  const arms = current.arms;
  const metric = cue === 'loom' ? 'Peak thorax height' : 'Distance gained toward target';
  const deltas = arms.map(arm => arm.population.map((n, i) => n - arm.blankPopulation[i]));
  const range = stage === 'record' ? arms.flatMap(arm => recordedSignal(arm, cue)).flat() :
    stage === 'subtract' ? deltas.flat() : data.flatMap(row => row.arms.map(arm => arm.score));
  el('clock').textContent = clock();
  el('time').value = frame * 50 - 1000;
  for (const [i, [id, valueId]] of [['first', 'first-value'], ['second', 'second-value']].entries()) {
    const arm = arms[i];
    const output = el(valueId);
    if (stage === 'record') {
      recordTrack(id, arm, cue, range);
      output.textContent = metric + ' (cm) · At cursor, cue ' + arm.trial[frame][5] +
        ' / blank ' + arm.blank[frame][5];
    } else if (stage === 'subtract') {
      subtractTrack(id, deltas[i], range);
      const [withCue, blank] = recordedEndpoint(arm, cue);
      output.textContent = 'Behavior · ' + metric + ' · ' + withCue.toFixed(4) + ' − (' + blank.toFixed(4) + ') = ' + cm(arm.score);
    } else {
      comparisonBars(id, i, data, range);
      output.textContent = 'Mean blank-adjusted response ' + cm(mean(data.map(row => row.arms[i].score)));
    }
  }
  const difference = mean(data.map(row => row.arms[1].score - row.arms[0].score));
  el('headline-effect').textContent = cm(difference);
  el('headline-detail').textContent = (cue === 'loom' ? 'Peak rise' : 'Approach') +
    ' above blank · ' + data.length + (data.length === 1 ? ' paired seed' : ' paired seeds');
  el('takeaway').textContent = stage === 'compare' ?
    'Comparison minus reference ' + cm(difference) + ' across ' + data.length +
    (data.length === 1 ? ' paired seed. This is one example.' : ' paired seeds. These are descriptive examples.') :
    stage === 'subtract' ? 'The graph shows the spike-count difference. The calculation beneath it shows the separate behavioral endpoint.' :
    descriptions[selection.comparison];
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  el('play').textContent = 'Play';
}

function selectStage(next) {
  pause();
  stage = next;
  for (const button of el('workflow').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.stage === stage));
  }
  el('heading').textContent = stages[stage][0];
  el('explanation').textContent = stages[stage][1];
  el('timeline').hidden = stage === 'compare';
  el('plot-key').textContent = stage === 'record' ? 'Green = cue · Dashed purple = matched blank' :
    stage === 'subtract' ? 'Green = cue spikes minus blank spikes per bin' : 'Behavioral scores in cm · Higher values indicate more approach or rise above blank';
  draw();
}

function render(cue, comparison, data, live) {
  selection = { cue, comparison, data };
  frame = 20;
  el('results').hidden = false;
  el('highlight').hidden = false;
  el('source').textContent = (live ? 'Live results' : 'Recorded results') + ' · ' + cueNames[cue] +
    ' · MuJoCo ' + data[0].arms[0].version + ' · ' + data.length + (data.length === 1 ? ' paired seed' : ' paired seeds');
  el('first-arm').textContent = comparison === 'wiring' ? 'Native wiring' : 'Intact native';
  el('second-arm').textContent = conditionNames[comparison];
  el('seed').replaceChildren(...data.map((row, i) => new Option(row.seed, i)));
  el('seed-control').hidden = data.length < 2;
  selectStage(stage);
}

const fixedFood = window.threeCueDemo['fixed-food'];

function loadRecorded(event) {
  pause();
  const cue = el('cue').value, comparison = el('comparison').value;
  const hasFixedFood = cue === fixedFood.cue && comparison === fixedFood.comparison;
  el('dataset').options[0].disabled = !hasFixedFood;
  if (event?.target !== el('dataset')) el('dataset').value = hasFixedFood ? 'fixed' : 'pilot';
  const data = el('dataset').value === 'fixed' && hasFixedFood ? fixedFood.results :
    window.threeCueDemo[comparison + '/' + cue];
  if (!data) {
    selection = undefined;
    el('results').hidden = true;
    el('highlight').hidden = true;
    el('status').textContent = 'The archived combined lesion covers food. Select food to see its result.';
    return;
  }
  el('highlight').hidden = false;
  el('status').textContent = descriptions[comparison] + (cue === 'food' ?
    (el('dataset').value === 'fixed' ? ' Food is fixed at (2, 0) cm.' : ' This archive placed food relative to the fly at onset.') : '');
  render(cue, comparison, data, false);
}

function updateJob(job) {
  el('progress-row').hidden = false;
  el('progress').max = job.total;
  el('progress').value = job.completed;
  el('status').textContent = job.message + ' · ' + job.completed + '/' + job.total + ' trials';
  el('run').disabled = el('run-single').disabled = job.state === 'running';
  if (job.results.length && (job.state !== 'running' || !selection?.liveJob)) {
    render(job.cue, job.comparison, job.results, true);
    selection.liveJob = true;
  }
  if (job.state === 'running') polling = setTimeout(refresh, 2500);
}

async function refresh() {
  try {
    const result = await fetch('./api/demo');
    if (!result.ok) return;
    const { live, job } = await result.json();
    liveAvailable = live;
    el('run').hidden = !live;
    el('run-single').hidden = !live;
    el('repeat-control').hidden = !live;
    if (job) updateJob(job);
  } catch {
    if (liveAvailable) {
      el('status').textContent = 'Reconnecting to the local run…';
      polling = setTimeout(refresh, 2500);
    }
  }
}

for (const id of ['cue', 'comparison', 'dataset']) el(id).onchange = loadRecorded;
async function runExperiment(single) {
  clearTimeout(polling);
  el('run').disabled = el('run-single').disabled = true;
  try {
    const reply = await fetch('./api/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cue: el('cue').value, comparison: el('comparison').value, repeats: single ? 1 : Number(el('repeats').value), single }),
    });
    const job = await reply.json();
    if (!reply.ok) throw new Error(job.error);
    if (selection) selection.liveJob = false;
    if (!single) updateJob(job);
    else el('status').textContent = 'Trial started. Watch its progress in the arena.';
    window.dispatchEvent(new Event('watch-experiment'));
  } catch (error) {
    el('status').textContent = error.message;
    el('run').disabled = el('run-single').disabled = false;
  }
}
window.addEventListener('arena-run-state', event => {
  el('run').disabled = el('run-single').disabled = event.detail === 'running';
});
el('run').onclick = () => runExperiment(false);
el('run-single').onclick = () => runExperiment(true);
el('workflow').onclick = event => { if (event.target.dataset.stage) selectStage(event.target.dataset.stage); };
el('seed').onchange = draw;
el('time').oninput = () => { pause(); frame = (Number(el('time').value) + 1000) / 50; draw(); };
el('play').onclick = () => {
  if (timer !== undefined) { pause(); return; }
  if (frame === 40) frame = 0;
  el('play').textContent = 'Pause';
  draw();
  timer = setInterval(() => { frame++; draw(); if (frame === 40) pause(); }, 85);
};
window.addEventListener('resize', draw);
loadRecorded();
refresh();
