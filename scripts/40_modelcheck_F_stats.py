"""Headline experiments under the final candidate vs intact (mc_F.json): X1 lesions at ORN 6 Hz, reward/threat recruitment at matched intensity,
hunger (AKHR 12 Hz vs fed). Paired by seed; 95% t CIs; 10 seeds.
    /opt/anaconda3/bin/python scripts/40_modelcheck_F_stats.py results/lesion/modelcheck [F]
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
root = Path(sys.argv[1]); st = sys.argv[2] if len(sys.argv) > 2 else "F"
man = json.loads((root / f"manifest/mc_{st}.json").read_text())
by = defaultdict(dict); n = 0
for p in (root / "runs").glob(f"{st}_task_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])][r["seed"]] = r; n += 1
exp = sum(len(g["conditions"]) for g in man["groups"]) * len(man["seeds"]); assert n == exp, f"{n} of {exp} records"
hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
f = lambda c: f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"
DNX = ("DNp02", "DNp04", "DNp11")
dnx = lambda r: sum(r["pools"][t]["drive_spikes"] for t in DNX) / sum(r["pools"][t]["n"] for t in DNX)
L = [f"# Headline experiments: intact vs {', '.join(man['models'][1:])} ({n} records)", "", "## X1 lesions (ORN 6 Hz)", "",
     "| model | lesion | stim | GF evoked L0 → lesion | GF change [CI] | % | DNp02/04/11 L0 → lesion | % | late PN (blank) | late LN-exc (blank) |", "|---|---|---|---|---|---|---|---|---|---|"]
for mid in man["models"]:
    g0 = f"{mid}|lesion|L0"; seeds = sorted(by[(g0, "blank")])
    ev = lambda g, s, stim, fn: fn(by[(g, stim)][s]) - fn(by[(g, "blank")][s])
    for les in ("L1", "L2", "L3", "L4", "L5"):
        g1 = f"{mid}|lesion|{les}"
        for stim in (("loom_lplc2", "loom_lc4", "loom_both") if les in ("L1", "L2") else ("loom_both",)):
            G = lambda g: np.array([ev(g, s, stim, lambda r: hz(r, "DNp01")) for s in seeds]); X = lambda g: np.array([ev(g, s, stim, dnx) for s in seeds])
            d = ci(G(g1) - G(g0)); b0 = G(g0).mean(); x0 = X(g0).mean()
            lp = np.mean([by[(g1, "blank")][s]["pools"]["PN_all"]["bins"][2] / 686 / 0.5 for s in seeds]); ll = np.mean([by[(g1, "blank")][s]["pools"]["LN_exc"]["bins"][2] / by[(g1, "blank")][s]["pools"]["LN_exc"]["n"] / 0.5 for s in seeds])
            L.append(f"| {mid} | {les} | {stim} | {b0:.0f} → {G(g1).mean():.0f} | {f(d)} | {100 * d[0] / b0:.0f}% | {x0:.0f} → {X(g1).mean():.0f} | {100 * (X(g1).mean() - x0) / x0:.0f}% | {lp:.1f} | {ll:.1f} |")
L += ["", "## Reward vs threat recruitment (fed; rises over own blank)", "", "| model | cue | PAM | PPL1 | MBON_all | MN9 | MDN | LH_all | KC |", "|---|---|---|---|---|---|---|---|---|"]
cues = [c["id"] for c in man["groups"][-1]["conditions"]][1:]
for mid in man["models"]:
    g = f"{mid}|valence|fed"; b = by[(g, "blank")]; seeds = sorted(b)
    for c in cues:
        d = lambda t: np.mean([hz(by[(g, c)][s], t) - hz(b[s], t) for s in seeds])
        L.append(f"| {mid} | {c} | {d('PAM_all'):.2f} | {d('PPL1_all'):.1f} | {d('MBON_all'):.1f} | {d('MN9'):.1f} | {d('MDN'):.1f} | {d('LH_all'):.1f} | {d('KC_all'):.2f} |")
L += ["", "## Matched-intensity odour contrast (+15 Hz): aversive (CO2, geosmin) minus appetitive (DM1, VA2, food), seed-paired", "", "| model | PPL1 | PAM | MBON_all |", "|---|---|---|---|"]
for mid in man["models"]:
    g = f"{mid}|valence|fed"; b = by[(g, "blank")]; seeds = sorted(b)
    r_ = lambda c, s, t: hz(by[(g, c)][s], t) - hz(b[s], t)
    con = lambda t: ci([np.mean([r_(c, s, t) for c in ("CO2+15", "GEOSMIN+15")]) - np.mean([r_(c, s, t) for c in ("DM1+15", "VA2+15", "food+15")]) for s in seeds])
    L.append(f"| {mid} | {f(con('PPL1_all'))} | {f(con('PAM_all'))} | {f(con('MBON_all'))} |")
L += ["", "## Hunger: AKHR 12 Hz minus fed (rise over own blank, same seed)", "", "| model | cue | MN9 | PAM | PPL1 | leg |", "|---|---|---|---|---|---|"]
for mid in man["models"]:
    gf, gs = f"{mid}|valence|fed", f"{mid}|valence|akhr12"; seeds = sorted(by[(gf, "blank")])
    for c in ("sugar25", "sugar100", "legsugar150", "food+15"):
        d = lambda t: ci([(hz(by[(gs, c)][s], t) - hz(by[(gs, "blank")][s], t)) - (hz(by[(gf, c)][s], t) - hz(by[(gf, "blank")][s], t)) for s in seeds])
        L.append(f"| {mid} | {c} | {f(d('MN9'))} | {f(d('PAM_all'))} | {f(d('PPL1_all'))} | {f(d('leg'))} |")
rep = "\n".join(L) + "\n"; (root / f"report_{st}.md").write_text(rep); print(rep)
