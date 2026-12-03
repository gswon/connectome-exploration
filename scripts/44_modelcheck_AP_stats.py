"""AP: APL feedback and KC sparseness (Lin et al. 2014). Per model x cut: KC responders (calib 3-sigma rule vs same-seed blank) and effective fraction for
food-like odour at 5-40 Hz per ORN; mean pairwise Jaccard of KC responder sets among 6 random 4-glomerulus odours (decorrelation); APL rate. 5 seeds.
    /opt/anaconda3/bin/python scripts/44_modelcheck_AP_stats.py results/lesion/modelcheck
"""
import json, sys, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]); man = json.loads((root / "manifest/mc_AP.json").read_text())
kc = man["readout"]["sparse_cells"]["KC"]; ix = {c: j for j, c in enumerate(kc)}
by = defaultdict(dict)
for p in (root / "runs").glob("AP_task_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])][r["seed"]] = r
def vec(r):
    v = np.zeros(len(kc)); s = r["sparse"]["KC"]
    for i, c in zip(s["i"], s["c"]): v[ix[i]] = c
    return v
L = ["# AP: APL feedback and KC sparseness (background 0 Hz, 5 seeds)", "", "| model | cut | KC responders food 5 / 10 / 15 / 25 / 40 Hz | eff frac food 15 / 40 | odour-pair KC Jaccard (6 odours, 15 Hz) | KC responders per odour | APL Hz (food 15) | late PN (food 40) |", "|---|---|---|---|---|---|---|---|"]
for g in man["groups"]:
    gid = g["id"]; bl = by[(gid, "blank")]; seeds = sorted(bl); B = {s: vec(bl[s]) for s in seeds}
    def resp(cid):
        out = {}
        for s in seeds:
            v = vec(by[(gid, cid)][s]); out[s] = ((v - B[s]) > 3 * np.sqrt(B[s] + 1), np.maximum(0, v - B[s]))
        return out
    fr = []; ef = {}
    for r in (5, 10, 15, 25, 40):
        R = resp(f"food+{r}"); fr.append(100 * np.mean([R[s][0].mean() for s in seeds]))
        if r in (15, 40): ef[r] = np.mean([(R[s][1].sum() ** 2 / (R[s][1] ** 2).sum() / len(kc)) if (R[s][1] ** 2).sum() else 0 for s in seeds])
    O = {k: resp(f"od{k}") for k in range(6)}
    js = [float((O[a][s][0] & O[b][s][0]).sum() / (O[a][s][0] | O[b][s][0]).sum()) for a, b in itertools.combinations(range(6), 2) for s in seeds if (O[a][s][0] | O[b][s][0]).sum()]
    nresp = np.mean([O[k][s][0].sum() for k in range(6) for s in seeds])
    apl = np.mean([by[(gid, "food+15")][s]["pools"]["APL"]["drive_spikes"] / by[(gid, "food+15")][s]["pools"]["APL"]["n"] for s in seeds])
    lpn = np.mean([by[(gid, "food+40")][s]["pools"]["PN_all"]["bins"][2] / 686 / 0.5 for s in seeds])
    L.append(f"| {g['meta']['model']} | {g['meta']['cut']} | {' / '.join(f'{x:.1f}%' for x in fr)} | {ef[15]:.3f} / {ef[40]:.3f} | {np.mean(js) if js else float('nan'):.2f} (n={len(js)}) | {nresp:.0f} | {apl:.0f} | {lpn:.1f} |")
rep = "\n".join(L) + "\n"; (root / "report_AP.md").write_text(rep); print(rep)
