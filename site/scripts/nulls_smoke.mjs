// Newer-approach: deployment smoke test for the three project pages (local preview or the VM).
// Usage: node scripts/nulls_smoke.mjs [baseURL=http://localhost:4173/] [--arena]
//   --arena also starts the fly on the Watch page and waits for live brain activity (slow, ~1-3 min).
// Exits non-zero if any check fails.
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const base = args.find((a) => !a.startsWith('--')) || 'http://localhost:4173/';
const withArena = args.includes('--arena');
let failed = 0;
const check = (name, pass, detail = '') => {
  if (!pass) failed++;
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};

const browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));

const pages = [
  ['index.html', 'Hub', async () => (await page.locator('.hub-card').count()) === 4],
  ['shuffle.html', '1 · See the shuffle', async () => (await page.locator('#stats table').count()) > 0],
  ['compare.html', '2 · Watch the fly', async () => (await page.locator('#env option').count()) > 0],
  ['neurons.html', '3 · Which neurons fire', async () => ((await page.textContent('#story')) || '').length > 0],
  ['online-rl.html', 'RL training dashboard', async () => (await page.locator('#run option').count()) > 0],
];
for (const [path, label, ready] of pages) {
  errors.length = 0;
  const res = await page.goto(new URL(path, base).href, { waitUntil: 'load' }).catch((e) => ({ error: e }));
  if (res?.error) { check(`${label}: reachable`, false, res.error.message); continue; }
  await page.waitForTimeout(6000);   // data decoding; coi-serviceworker may reload once on hosts without headers
  const hdr = res.headers();
  check(`${label}: HTTP ${res.status()}`, res.ok());
  check(`${label}: cross-origin isolated`, await page.evaluate(() => crossOriginIsolated),
    hdr['cross-origin-embedder-policy'] ? 'server sends COOP/COEP' : 'no COEP header: relying on service worker fallback');
  check(`${label}: content rendered`, await ready().catch(() => false));
  check(`${label}: no page errors`, errors.length === 0, errors.slice(0, 2).join(' | '));
}

const n = await page.evaluate(async (b) => {
  const r = await fetch(new URL('data/nulls/strength.u16', b));
  return r.ok ? (await r.arrayBuffer()).byteLength / 2 : -r.status;
}, base);
check('shuffled weights download', n === 10511038, `${n} connections`);

if (withArena) {
  await page.goto(new URL('compare.html', base).href, { waitUntil: 'load' });
  await page.waitForTimeout(3000);
  await page.click('#start');
  const t0 = Date.now();
  let status = '';
  while (Date.now() - t0 < 240000 && !/ready/i.test(status)) { await page.waitForTimeout(3000); status = await page.textContent('#status'); }
  check('Watch page: fly simulation ready', /ready/i.test(status), status);
  let live = '';
  while (Date.now() - t0 < 300000 && !/Most active/.test(live)) { await page.waitForTimeout(3000); live = await page.textContent('#liveNow'); }
  check('Watch page: live brain activity arriving', /Most active/.test(live), live.slice(0, 120));
}

await browser.close();
console.log(failed ? `\n${failed} check(s) failed` : '\nall checks passed');
process.exit(failed ? 1 : 0);
