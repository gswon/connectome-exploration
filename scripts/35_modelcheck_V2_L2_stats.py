"""Model check V2 (intensity-matched valence, anatomical LH cut, model M) and L2 (GF backup-route causal test). Exploratory; paired blanks/seeds; 95% t CIs.
    /opt/anaconda3/bin/python scripts/35_modelcheck_V2_L2_stats.py results/lesion/modelcheck V2|L2
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h


f = lambda c: f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"


def load(root, st):
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{st}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs:
        k = (r["method"], r["stim"], r["seed"])
        by[(r["method"], r["stim"])][r["seed"]] = r
    return recs, by


def V2(root):
    man = json.loads((root / "manifest/mc_V2.json").read_text()); recs, by = load(root, "V2")
    assert len(recs) == len(man["groups"]) * len(man["groups"][0]["conditions"]) * len(man["seeds"]), f"incomplete: {len(recs)}"
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    APP, AV = ["DM1", "VA2", "DM1VA2", "food"], ["CO2", "GEOSMIN"]
    L = [f"# Model check V2: intensity-matched valence and pathway cuts (background 0 Hz, 10 seeds, {len(recs)} records)", "",
         "| group | cue | PPL1 rise | PAM rise | MBON_all | LH_all | top DAN |", "|---|---|---|---|---|---|---|"]
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank)
        for c in g["conditions"][1:]:
            d = lambda t: np.array([hz(by[(gid, c['id'])][s], t) - hz(blank[s], t) for s in seeds])
            dan = sorted(((t, d(t).mean()) for t in man["dan_types"]), key=lambda x: -x[1])[:3]
            L.append(f"| {gid} | {c['id']} | {f(ci(d('PPL1_all')))} | {d('PAM_all').mean():.2f} | {d('MBON_all').mean():.1f} | {d('LH_all').mean():.1f} | {', '.join(f'{t} {v:.0f}' for t, v in dan)} |")
    L += ["", "## Intensity-matched odour contrast: PPL1 rise, aversive (CO2, geosmin) minus appetitive (DM1, VA2, DM1+VA2, food-like), same rate, seed-paired", "",
          "| group | +10 Hz | +25 Hz | PAM contrast +25 (appetitive − aversive) |", "|---|---|---|---|"]
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank)
        rise = lambda cue, r, s, t="PPL1_all": hz(by[(gid, f"{cue}+{r}")][s], t) - hz(blank[s], t)
        row = [f(ci([np.mean([rise(c, r, s) for c in AV]) - np.mean([rise(c, r, s) for c in APP]) for s in seeds])) for r in (10, 25)]
        pam = f(ci([np.mean([rise(c, 25, s, "PAM_all") for c in APP]) - np.mean([rise(c, 25, s, "PAM_all") for c in AV]) for s in seeds]))
        L.append(f"| {gid} | {row[0]} | {row[1]} | {pam} |")
    rep = "\n".join(L) + "\n"; (root / "report_V2.md").write_text(rep); print(rep)


def L2(root):
    man = json.loads((root / "manifest/mc_L2.json").read_text()); recs, by = load(root, "L2")
    assert len(recs) == len(man["groups"]) * 3 * len(man["seeds"]), f"incomplete: {len(recs)}"
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    L = [f"# Model check L2: GF backup routes (ORN 6 Hz, 10 seeds, {len(recs)} records)", "", "| model | lesion | stim | GF evoked (L0 → lesion) | change Hz [CI] | change % | DNp70 / PVLP122 / PVLP151 evoked |", "|---|---|---|---|---|---|---|"]
    for mid in ("intact", "candM"):
        for les in man["lesions"]:
            if les == "L0": continue
            for stim in ("loom_both", "loom_lc4"):
                if stim == "loom_lc4" and not les.startswith(("L2", "b")): continue
                g0, g1 = f"{mid}|bg6|L0", f"{mid}|bg6|{les}"; seeds = sorted(by[(g0, "blank")])
                e = lambda g, t: np.array([hz(by[(g, stim)][s], t) - hz(by[(g, "blank")][s], t) for s in seeds])
                d = ci(e(g1, "DNp01") - e(g0, "DNp01")); base = e(g0, "DNp01").mean()
                L.append(f"| {mid} | {les} | {stim} | {base:.1f} → {e(g1, 'DNp01').mean():.1f} | {f(d)} | {100 * d[0] / base:.0f}% | {e(g1, 'DNp70').mean():.0f} / {e(g1, 'PVLP122').mean():.0f} / {e(g1, 'PVLP151').mean():.0f} |")
    rep = "\n".join(L) + "\n"; (root / "report_L2.md").write_text(rep); print(rep)


if __name__ == "__main__":
    {"V2": V2, "L2": L2}[sys.argv[2]](Path(sys.argv[1]))
