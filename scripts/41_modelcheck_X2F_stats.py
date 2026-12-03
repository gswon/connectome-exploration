"""X2F: matched random lesions (R3, synapse count = L3) vs targeted L3, intact and final candidate, ORN 6 Hz. GF evoked = loom_both minus blank
(same group, seed). Each random lesion r runs one seed (1101 + r mod 10) and is compared with L0 and L3 at that seed (seed-matched tail fraction,
as X2 after the Codex fix). Clopper-Pearson 95% for the fraction as deep as L3.
    /opt/anaconda3/bin/python scripts/41_modelcheck_X2F_stats.py results/lesion/modelcheck
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta
root = Path(sys.argv[1]); man = json.loads((root / "manifest/mc_X2F.json").read_text())
by = defaultdict(dict)
for p in (root / "runs").glob("X2F_task_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])][r["seed"]] = r
ev = lambda g, s: by[(g, "loom_both")][s]["pools"]["DNp01"]["drive_spikes"] / 2 - by[(g, "blank")][s]["pools"]["DNp01"]["drive_spikes"] / 2
L = ["# X2F: matched random lesions vs L3 (ORN 6 Hz)", "", "| model | L3 GF change (mean of 10 seeds) | random R3 changes: median [5th, 95th pct] | min | R3 as deep as L3 (seed-matched) | 95% CI |", "|---|---|---|---|---|---|"]
for mid in sorted({g["meta"]["model"] for g in man["groups"]}, key=lambda m: m != "intact"):
    seeds = sorted(by[(f"{mid}|L0", "blank")]); l0 = {s: ev(f"{mid}|L0", s) for s in seeds}; l3 = {s: ev(f"{mid}|L3", s) - l0[s] for s in seeds}
    rs = [g for g in man["groups"] if g["meta"]["model"] == mid and g["meta"]["lesion"] == "R3"]
    d = []; deep = 0
    for g in rs:
        s = g["meta"]["seed"]
        if s not in by[(g["id"], "blank")]: continue
        x = ev(g["id"], s) - l0[s]; d.append(x); deep += x <= l3[s]
    n = len(d); lo = 0.0 if deep == 0 else beta.ppf(0.025, deep, n - deep + 1); hi = 1.0 if deep == n else beta.ppf(0.975, deep + 1, n - deep)
    L.append(f"| {mid} | {np.mean(list(l3.values())):.1f} Hz | {np.median(d):.1f} [{np.percentile(d, 5):.1f}, {np.percentile(d, 95):.1f}] | {min(d):.1f} | {deep}/{n} | [{lo:.3f}, {hi:.3f}] |")
rep = "\n".join(L) + "\n"; (root / "report_X2F.md").write_text(rep); print(rep)
