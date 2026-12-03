"""Objective v1 and v2 (v1 + persistence term, scripts/lesion/calib_eval_v2.mjs) for all configs in results/lesion/modelcheck/calib_v2, 12 seeds, paired vs intact.
    /opt/anaconda3/bin/python scripts/39_calib_v2_stats.py results/lesion/modelcheck
"""
import json, sys, math
from pathlib import Path
import numpy as np
from scipy import stats
root = Path(sys.argv[1]) / "calib_v2"; seeds = range(1000, 1012)
names = sorted({p.name.rsplit("_s", 1)[0] for p in root.glob("*_s1000.json")}, key=lambda n: (n != "intact", n))
R = {n: [json.JSONDecoder().raw_decode((root / f"{n}_s{s}.json").read_text())[0] for s in seeds] for n in names if all((root / f"{n}_s{s}.json").exists() for s in seeds)}
def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
f = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
L = ["# Objective v1 vs v2 (v2 adds noPersist: brain-wide activity 400-1000 ms after a food-odour pulse / background switch-off), 12 seeds", "",
     "| model | v1 | v1 Δ vs intact | v2 | v2 Δ vs intact | late active cells (food / bg) | noPersist | noMDN | noFalseAlarm | kcSparse | kcSpecific | pnSpecific | sugar | basePN |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
I1 = np.array([r["score_v1"] for r in R["intact"]]); I2 = np.array([r["score"] for r in R["intact"]])
for n, rs in R.items():
    v1 = np.array([r["score_v1"] for r in rs]); v2 = np.array([r["score"] for r in rs]); m = lambda k: np.mean([r["terms"][k] for r in rs])
    L.append(f"| {n} | {v1.mean():.3f} | {'—' if n == 'intact' else f(ci(v1 - I1))} | {v2.mean():.3f} | {'—' if n == 'intact' else f(ci(v2 - I2))} | {np.mean([r['persistFood'] for r in rs]):.0f} / {np.mean([r['persistBg'] for r in rs]):.0f} | "
             f"{m('noPersist'):.2f} | {m('noMDN'):.2f} | {m('noFalseAlarm'):.2f} | {m('kcSparse'):.2f} | {m('kcSpecific'):.2f} | {m('pnSpecific'):.2f} | {m('sugar'):.2f} | {np.mean([r['basePN'] for r in rs]):.0f} |")
rep = "\n".join(L) + "\n"; (root.parent / "report_calib_v2.md").write_text(rep); print(rep)
