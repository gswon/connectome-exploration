"""Adoption review E4: closed-loop behaviour pilot (reported, no pass/fail; .conn-agents/tasks/adoption-review-plan.md R0a).
3 models x 10 paired seeds x 6 scenarios from site/scripts/lesion/behavior_pilot.mjs. Exact (Clopper-Pearson) 95% intervals for
binary endpoints, medians for continuous ones, and seed-paired counts vs intact. Aborts unless all 180 (model, seed, scenario) runs exist once.

    /opt/anaconda3/bin/python scripts/48_adopt_E4_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

root = Path(sys.argv[1])
tasks = json.loads((root / "manifest/adopt_E4_tasks.json").read_text())
R = {}
for p in sorted((root / "runs").glob("E4_task_*.ndjson")):
    for l in open(p):
        if l.strip():
            r = json.loads(l); k = (r["model"], r["seed"], r["scenario"]); assert k not in R, f"duplicate {k}"; R[k] = r
exp = {(t["model"], t["seed"], t["scenario"]) for t in tasks}
assert set(R) == exp, f"{len(R)} runs, expected {len(exp)}; missing {sorted(exp - set(R))[:5]}"
MODELS = list(dict.fromkeys(t["model"] for t in tasks)); SEEDS = sorted({t["seed"] for t in tasks})


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k); return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def mcn(a, b):
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b)); return 1.0 if x + y == 0 else binomtest(x, x + y, 0.5).pvalue


med = lambda xs: "—" if not [x for x in xs if x is not None] else f"{np.median([x for x in xs if x is not None]):.0f}"
g = lambda m, sc, key: [R[(m, s, sc)].get(key) for s in SEEDS]
L = ["# Adoption review E4: closed-loop behaviour pilot (10 paired seeds; no pass/fail)", "",
     "| model | forage: reached food | t reach ms (median among successes) | forage feedMs | eaten | onfood feedMs | onfood t first feed | threat escape | sham escape | threat − sham (paired seeds) | t escape ms (median among successes; 0 = already flying/jumping at onset) | heat: exited | t exit ms (median among successes) | in-heat ms | heat health | bitter feedMs | bitter eaten |",
     "|---" * 17 + "|"]
for m in MODELS:
    th, sh = g(m, "threat", "escape"), g(m, "threat_sham", "escape")
    L.append(f"| {m} | {cp(sum(g(m, 'forage', 'reachedFood')), len(SEEDS))} | {med(g(m, 'forage', 'tReach_ms'))} | {med(g(m, 'forage', 'feedMs'))} | {med(g(m, 'forage', 'eaten'))} | "
             f"{med(g(m, 'onfood', 'feedMs'))} | {med(g(m, 'onfood', 'tFirstFeed_ms'))} | {cp(sum(th), len(SEEDS))} | {cp(sum(sh), len(SEEDS))} | "
             f"{sum(a and not b for a, b in zip(th, sh))} only-threat, {sum(b and not a for a, b in zip(th, sh))} only-sham (exact McNemar p {mcn(th, sh):.2f}) | {med(g(m, 'threat', 'tEscape_ms'))} | "
             f"{cp(sum(x is not None for x in g(m, 'heat', 'tExit_ms')), len(SEEDS))} | {med(g(m, 'heat', 'tExit_ms'))} | {med(g(m, 'heat', 'inHeatMs'))} | "
             f"{np.median(g(m, 'heat', 'health')):.2f} | {med(g(m, 'bitter', 'feedMs'))} | {med(g(m, 'bitter', 'eaten'))} |")
L += ["", "## Seed-paired comparison with intact (same starts and seeds): better / same / worse", "", "| model | forage feedMs | onfood feedMs | heat in-heat ms (less is better) | bitter feedMs (less is better) | threat escape |", "|---|---|---|---|---|---|"]
for m in MODELS[1:]:
    def bsw(sc, key, lower=False):
        a, b = g("intact", sc, key), g(m, sc, key); a = [0 if x is None else x for x in a]; b = [0 if x is None else x for x in b]
        better = sum((y < x) if lower else (y > x) for x, y in zip(a, b)); same = sum(x == y for x, y in zip(a, b)); return f"{better} / {same} / {len(a) - better - same}"
    L.append(f"| {m} | {bsw('forage', 'feedMs')} | {bsw('onfood', 'feedMs')} | {bsw('heat', 'inHeatMs', True)} | {bsw('bitter', 'feedMs', True)} | {bsw('threat', 'escape')} |")
L += ["", "Behaviour mix (pooled % of simulated time over all runs per model; not a fraction of flies):", ""]
for m in MODELS:
    tot = {}
    for (mm, s, sc), r in R.items():
        if mm == m:
            for k, ms in r["behaviourMs"].items():
                tot[k] = tot.get(k, 0) + ms
    T = sum(tot.values()); L.append(f"- {m}: " + ", ".join(f"{k} {100 * v / T:.0f}%" for k, v in sorted(tot.items(), key=lambda x: -x[1])[:8]))
rep = "\n".join(L) + "\n"; (root / "report_adopt_E4.md").write_text(rep); print(rep)
