"""Held-out restart check (declared in explore-5h-record.md before results): v2 refits repeated 3x for N1 and for intact gains; each search's final
mean (mu) scored on seeds 2000-2011 (never used for selection) with objective v1 and v2 (scripts/lesion/calib_eval_v2.mjs). Paired by seed.
    /opt/anaconda3/bin/python scripts/43_heldout_stats.py results/lesion/modelcheck
"""
import json, sys, math
from pathlib import Path
import numpy as np
from scipy import stats
root = Path(sys.argv[1]) / "calib_ho"; seeds = range(2000, 2012)
names = sorted({p.name.rsplit("_s", 1)[0] for p in root.glob("*_s2000.json")})
R = {n: [json.JSONDecoder().raw_decode((root / f"{n}_s{s}.json").read_text())[0] for s in seeds] for n in names}
def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
f = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
v = lambda n, k: np.array([r[k] for r in R[n]])
L = ["# Held-out check: v2 refit restarts (final mu of each search), seeds 2000-2011", "", "| config | v1 | v2 | v2 Δ vs intact [CI] | noPersist | late cells food / bg | noMDN | noFalseAlarm | kcSparse | sugar | loom |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in names:
    m = lambda k: np.mean([r["terms"][k] for r in R[n]])
    L.append(f"| {n} | {v(n, 'score_v1').mean():.3f} | {v(n, 'score').mean():.3f} | {'—' if n == 'intact' else f(ci(v(n, 'score') - v('intact', 'score')))} | {m('noPersist'):.2f} | "
             f"{np.mean([r['persistFood'] for r in R[n]]):.0f} / {np.mean([r['persistBg'] for r in R[n]]):.0f} | {m('noMDN'):.2f} | {m('noFalseAlarm'):.2f} | {m('kcSparse'):.2f} | {m('sugar'):.2f} | {m('loom'):.2f} |")
N1 = [n for n in names if n.startswith("refitv2_N1")]; NO = [n for n in names if n.startswith("refitv2_none")]
if N1 and NO:
    for k in ("score", "score_v1"):
        a = np.mean([v(n, k) for n in N1], axis=0); b = np.mean([v(n, k) for n in NO], axis=0)
        L.append(f"\nMean over searches, N1 ({len(N1)}) minus intact-gain control ({len(NO)}), {'v2' if k == 'score' else 'v1'}: {f(ci(a - b))}; per-search means N1 {[round(v(n, k).mean(), 3) for n in N1]}, control {[round(v(n, k).mean(), 3) for n in NO]}")
rep = "\n".join(L) + "\n"; (root.parent / "report_heldout.md").write_text(rep); print(rep)
