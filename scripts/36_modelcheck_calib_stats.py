"""Calibration objective (site/scripts/calib_eval.mjs) for intact vs candidates A, B, C, M with identical gains; seeds 1000-1011.
Paired by seed against intact: score difference with 95% t CI; per-term means. Parity: intact vs intact + empty gain file must be identical.
    /opt/anaconda3/bin/python scripts/36_modelcheck_calib_stats.py results/lesion/modelcheck
"""
import json, sys, math
from pathlib import Path
import numpy as np
from scipy import stats

root = Path(sys.argv[1]) / "calib"; names = ["intact", "intact_emptygain", "A", "B", "C", "M"] + [n for n in ("refitI_best", "refitI_mu", "refitM_best", "refitM_mu", "refitC_best", "refitC_mu", "candN1", "candN1o2", "candN2", "candN2o2") if (root / f"{n}_s1000.json").exists()]; seeds = range(1000, 1012)
R = {n: [json.JSONDecoder().raw_decode((root / f"{n}_s{s}.json").read_text())[0] for s in seeds] for n in names}   # CLI line = JSON + run time
par = all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) for a, b in zip(R["intact"], R["intact_emptygain"]))
def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
terms = list(R["intact"][0]["terms"].keys())
L = ["# Calibration objective: intact vs candidates (12 seeds, paired)", "", f"Parity intact vs intact + empty edge-gain file: {'identical' if par else 'DIFFERENT'}.", "",
     "| model | score mean | Δ vs intact [95% CI] | " + " | ".join(terms) + " |", "|---|---|---|" + "---|" * len(terms)]
for n in [x for x in names if x != "intact_emptygain"]:
    sc = np.array([r["score"] for r in R[n]]); d = ci(sc - np.array([r["score"] for r in R["intact"]])) if n != "intact" else None
    L.append(f"| {n} | {sc.mean():.3f} | {'—' if d is None else f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]'} | " + " | ".join(f"{np.mean([r['terms'][t] for r in R[n]]):.2f}" for t in terms) + " |")
keys = ["baseMN9", "basePN", "pnFracRaw", "kcFracRaw", "kcEff", "kcFrac", "kcJaccard", "dm1PN", "dm1PNRaw", "sugarMN9ev", "bitterMN9", "loomGF", "loomTO", "legActive", "legRhythm"]
L += ["", "| model | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
for n in [x for x in names if x != "intact_emptygain"]:
    L.append(f"| {n} | " + " | ".join(f"{np.mean([r[k] for r in R[n]]):.3g}" for k in keys) + " |")
rep = "\n".join(L) + "\n"; (root.parent / "report_calib.md").write_text(rep); print(rep)
