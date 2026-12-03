// Shared site-wide navigation, injected into every page's `<div id="site-nav"></div>`. Same technique
// structures.js already uses to populate an empty <nav> dynamically, just site-wide instead of
// page-internal (site/src/structures.js's TOC-building pattern).
//
// Four non-linear pathways -- any page reachable from any other, no "step 1 of 4" sequence (that was
// the old index/compare/neurons/surrogates nav, hardcoded identically into 4 separate files):
//   Shuffle:     shuffle.html, compare.html, neurons.html, surrogates.html, methods.html, fullbrain.html
//   Connectome:  viewer.html, structures.html
//   Simulation:  arena.html
//   Train:       online-rl.html
// Call renderNav('<this page's filename>') once, near the top of the page's own module script.

const PATHWAYS = [
  { name: 'Shuffle', pages: [['shuffle.html', 'Shuffle'], ['compare.html', 'Watch'], ['neurons.html', 'Neurons'], ['surrogates.html', 'Surrogates'], ['methods.html', 'Methods'], ['fullbrain.html', 'Full brain']] },
  { name: 'Connectome', pages: [['viewer.html', 'Viewer'], ['structures.html', 'Structures']] },
  { name: 'Simulation', pages: [['arena.html', 'Arena']] },
  { name: 'Train', pages: [['online-rl.html', 'RL training']] },
];

// Self-contained: the nav bar's own CSS lives here, not duplicated into every page's stylesheet.
// `#panel`/`#brainpanel` (viewer/arena, position:fixed, top:12px) get pushed down to clear the bar;
// everything else is in-flow and `body { padding-top }` handles it. The bar simply overlays the top
// strip of full-bleed canvases (viewer/arena/fly), the same overlay pattern those pages already use
// for their own panels.
const STYLE = `
.site-nav { position:fixed; top:0; left:0; right:0; z-index:100; display:flex; align-items:center; gap:18px;
  padding:0 16px; height:44px; background:rgba(11,14,20,.96); border-bottom:1px solid var(--line,#2c3446);
  font:14px/1 var(--sans, ui-sans-serif, system-ui, sans-serif); overflow-x:auto; white-space:nowrap; }
.site-nav .brand { font-weight:700; color:var(--fg,#eef1f7); text-decoration:none; flex:none; }
.site-nav .group { display:flex; align-items:center; gap:4px; flex:none; }
.site-nav .group-label { color:var(--dim,#7d8597); font-size:11px; text-transform:uppercase; letter-spacing:.04em; margin-right:2px; }
.site-nav a.page { color:var(--dim,#7d8597); text-decoration:none; padding:6px 10px; border-radius:7px; font-weight:500; }
.site-nav a.page:hover { color:var(--fg,#eef1f7); background:var(--card,#1a2030); }
.site-nav a.page[aria-current="page"] { color:var(--acc-ink,#1a1200); background:var(--acc,#ffb347); }
body { padding-top:44px; }
#panel, #brainpanel, #hud { margin-top:44px; }
`;

export function renderNav(current) {
  const mount = document.getElementById('site-nav');
  if (!mount) return;
  const style = document.createElement('style');
  style.textContent = STYLE;
  document.head.appendChild(style);
  const groups = PATHWAYS.map(({ name, pages }) => `<div class="group"><span class="group-label">${name}</span>${
    pages.map(([href, label]) => `<a class="page" href="${href}"${href === current ? ' aria-current="page"' : ''}>${label}</a>`).join('')
  }</div>`).join('');
  mount.outerHTML = `<header class="site-nav" aria-label="Site"><a class="brand" href="index.html">Fly connectome</a>${groups}</header>`;
}
