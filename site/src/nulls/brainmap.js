// Soma-position brain maps (front view: brain on top, nerve cord below), shared by neurons.html
// (src/nulls/neurons.js) and fullbrain.html (src/fullbrain/maps.js). Moved here from neurons.js
// unchanged: buildBackground and drawBrain draw exactly what they drew there.

/** faint dot per soma, cached per canvas size. soma: Float32Array(N*3), NaN where missing. */
export function buildBackground(soma, N) {
  const s = soma;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) if (Number.isFinite(s[i * 3])) { x0 = Math.min(x0, s[i * 3]); x1 = Math.max(x1, s[i * 3]); y0 = Math.min(y0, s[i * 3 + 1]); y1 = Math.max(y1, s[i * 3 + 1]); }
  return { canvas: document.createElement('canvas'), w: 0, h: 0,
    frame(W, H) { const k = 0.94 * Math.min(W / (x1 - x0), H / (y1 - y0)); return { k, x0: x0 - (W / k - (x1 - x0)) / 2, y0: y0 - (H / k - (y1 - y0)) / 2 }; },
    render(W, H) {
      this.canvas.width = W; this.canvas.height = H; this.w = W; this.h = H;
      const c = this.canvas.getContext('2d'), f = this.frame(W, H);
      c.fillStyle = '#05070c'; c.fillRect(0, 0, W, H); c.fillStyle = 'rgba(140,160,200,.14)';
      for (let i = 0; i < N; i++) if (Number.isFinite(s[i * 3])) c.fillRect((s[i * 3] - f.x0) * f.k, (s[i * 3 + 1] - f.y0) * f.k, 1, 1);
    } };
}

/** sizes the canvas to its CSS box, paints the background; returns what a caller needs to draw on it */
export function prepareCanvas(canvas, bg) {
  const dpr = Math.min(devicePixelRatio, 2), W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
  canvas.width = W; canvas.height = H;
  if (bg.w !== W || bg.h !== H) bg.render(W, H);
  const ctx = canvas.getContext('2d'), f = bg.frame(W, H);
  ctx.drawImage(bg.canvas, 0, 0);
  return { ctx, f, dpr, W, H };
}

/** neurons.html: the top neurons of one behaviour (act.top indices, act.topRate rates), warm = faster */
export function drawBrain(canvas, bg, soma, act, vmax) {
  const { ctx, f, dpr } = prepareCanvas(canvas, bg), s = soma;
  if (!act) return;
  ctx.globalCompositeOperation = 'lighter';
  for (let j = act.top.length - 1; j >= 0; j--) {
    const i = act.top[j];
    if (!Number.isFinite(s[i * 3])) continue;
    const v = Math.min(1, act.topRate[j] / vmax);
    ctx.fillStyle = `hsla(${40 - 40 * v}, 100%, ${50 + 25 * v}%, ${0.4 + 0.6 * v})`;
    ctx.beginPath(); ctx.arc((s[i * 3] - f.x0) * f.k, (s[i * 3 + 1] - f.y0) * f.k, (1.2 + 3.5 * Math.sqrt(v)) * dpr, 0, 6.283); ctx.fill();
  }
  ctx.globalCompositeOperation = 'source-over';
}

/** one signed value per neuron. order: neuron indices to draw, weakest first (later ones paint on top).
 *  color(v) -> css colour; size(v) -> radius in CSS px. ring: neuron indices drawn as open circles on top. */
export function drawValues(canvas, bg, soma, values, { order, color, size, ring = null, ringColor = '#ffffff' }) {
  const { ctx, f, dpr } = prepareCanvas(canvas, bg), s = soma;
  for (const i of order) {
    if (!Number.isFinite(s[i * 3])) continue;
    const v = values[i], r = size(v) * dpr;
    ctx.fillStyle = color(v);
    ctx.fillRect((s[i * 3] - f.x0) * f.k - r, (s[i * 3 + 1] - f.y0) * f.k - r, 2 * r, 2 * r);
  }
  if (!ring) return;
  ctx.strokeStyle = ringColor; ctx.lineWidth = 1.5 * dpr;
  for (const i of ring) {
    if (!Number.isFinite(s[i * 3])) continue;
    ctx.beginPath(); ctx.arc((s[i * 3] - f.x0) * f.k, (s[i * 3 + 1] - f.y0) * f.k, 4 * dpr, 0, 6.283); ctx.stroke();
  }
}
