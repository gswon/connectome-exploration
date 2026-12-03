// E4, illustration only: one closed-loop run per brain and scene (closedloop.json, actions.json schema:
// runs["<scene>/<cond>"] = { timeline: [[t_ms, label, x, y, ...], ...], actions: { label: { ms } } }).
import { LABEL_COLORS } from '../nulls/charts.js';
import { T, CONFIRMATORY, DESCRIPTIVE, condInfo } from './text.js';
import { h, esc } from './ui.js';

const OTHER = '#5b6478', PALETTE = LABEL_COLORS.filter((c) => c !== '#94a3b8');   // the grey slot would read as "other"

export function closedLoopSection(sec, DIR) {
  sec.append(h('p', { class: 'hint' }, T.e4Intro));
  const body = h('div', { class: 'card cl' }, '<p class="note">Loading…</p>');
  sec.append(body);
  const init = async () => {
    let A;
    try {
      const r = await fetch(`${DIR}closedloop.json`);
      if (!r.ok) throw new Error(`${r.status}`);
      A = await r.json();
    } catch (e) { body.innerHTML = `<p class="note">${esc(`Closed-loop recordings are not available (closedloop.json: ${e.message}).`)}</p>`; return; }
    render(body, A);
  };
  if (typeof IntersectionObserver === 'undefined') { init(); return; }
  const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); init(); } }, { rootMargin: '600px 0px' });
  io.observe(sec);
}

function render(body, A) {
  const runs = A.runs || {};
  const scenes = [...new Set(Object.keys(runs).map((k) => k.split('/')[0]))];
  const condsAll = [...new Set(Object.keys(runs).map((k) => k.split('/')[1]))];
  const conds = ['native', ...CONFIRMATORY, ...DESCRIPTIVE].filter((c) => condsAll.includes(c)).concat(condsAll.filter((c) => c !== 'native' && !CONFIRMATORY.includes(c) && !DESCRIPTIVE.includes(c)));
  // behaviour colours follow the behaviour (fixed over scenes): ranked by total time in the whole file
  const total = new Map();
  for (const r of Object.values(runs)) for (const [, l] of r.timeline || []) total.set(l, (total.get(l) || 0) + 1);
  const labels = [...total.keys()].sort((a, b) => total.get(b) - total.get(a));
  const color = new Map(labels.map((l, i) => [l, i < PALETTE.length ? PALETTE[i] : OTHER]));
  let scene = scenes[0];
  const draw = () => {
    const secs = A.secs ?? 4;
    const pills = `<div class="pills small" role="group" aria-label="Scene">${scenes.map((s) => `<button class="pill" aria-pressed="${s === scene}" data-v="${esc(s)}">${esc(T.scenes[s] || s)}</button>`).join('')}</div>`;
    const rows = conds.filter((c) => runs[`${scene}/${c}`]).map((c) => {
      const r = runs[`${scene}/${c}`], tl = r.timeline || [], ci = condInfo(c);
      const seq = tl.map((x) => x[1]).filter((l, i, a) => l !== a[i - 1]);
      const name = c === 'native' ? 'Normal brain' : ci.label;
      return `<div class="tlrow"><div>${esc(name)}</div>
        <div class="timeline" role="img" aria-label="${esc(name)}: ${esc(seq.join(', then '))}">${tl.map((x) =>
          `<div title="${(x[0] / 1000).toFixed(2)} s: ${esc(x[1])}" style="flex:1;background:${color.get(x[1])}"></div>`).join('')}</div></div>`;
    }).join('');
    const own = labels.filter((l) => color.get(l) !== OTHER), rest = labels.filter((l) => color.get(l) === OTHER);
    const legend = `<div class="legend">${own.map((l) => `<span><i style="background:${color.get(l)}"></i>${esc(l)}</span>`).join('')}${rest.length
      ? `<span><i style="background:${OTHER}"></i>other (${esc(rest.join(', '))})</span>` : ''}</div>`;
    body.innerHTML = `${pills}<div style="margin-top:14px">${rows}</div>${legend}<p class="note">Time runs left to right (${secs} s). Each strip is a single run of a single brain.</p>`;
    body.querySelectorAll('.pill').forEach((b) => { b.onclick = () => { scene = b.dataset.v; draw(); }; });
  };
  draw();
}
