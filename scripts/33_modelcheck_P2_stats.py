"""Model check P2 (exploratory): reward vs punishment DAN recruitment after restoring weak (3-5 synapse) inputs. Paired blanks, 10 seeds, 95% t CIs.
Valence contrast per group: (PAM - PPL1 rise) mean over appetitive cues (sugar, DM1+VA2, food-like) minus mean over aversive cues (bitter, CO2, geosmin, loom).
    /opt/anaconda3/bin/python scripts/33_modelcheck_P2_stats.py results/lesion/modelcheck
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

APP = ["sugar100", "DM1VA2+15", "foodlike+15"]; AV = ["bitter100", "CO2+25", "GEOSMIN+25", "loom100"]


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h


def main(root):
    man = json.loads((root / "manifest/mc_P2.json").read_text())
    recs = [json.loads(l) for p in sorted((root / "runs").glob("P2_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    f = lambda c: f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"
    L = ["# Model check P2: DAN recruitment after restoring weak inputs (background 0 Hz, 10 seeds, paired blanks)", "",
         "| group | cue | PAM rise [CI] | PPL1 rise [CI] | top PAM types | MBON_all | MN9 | GF | blank PAM / PPL1 Hz | floor edges |", "|---|---|---|---|---|---|---|---|---|---|"]
    con = []
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank); nfl = blank[seeds[0]].get("n_floor_edges")
        bl = f"{np.mean([hz(blank[s], 'PAM_all') for s in seeds]):.2f} / {np.mean([hz(blank[s], 'PPL1_all') for s in seeds]):.1f}"
        for cue in APP + AV:
            d = lambda t: np.array([hz(by[(gid, cue)][s], t) - hz(blank[s], t) for s in seeds])
            pams = sorted(((t, d(t).mean()) for t in man["dan_types"] if t.startswith("PAM")), key=lambda x: -x[1])[:4]
            L.append(f"| {gid} | {cue} | {f(ci(d('PAM_all')))} | {f(ci(d('PPL1_all')))} | {', '.join(f'{t} {v:.0f}' for t, v in pams)} | {d('MBON_all').mean():.1f} | {d('MN9').mean():.1f} | {d('DNp01').mean():.0f} | {bl} | {nfl} |")
        ix = lambda cue, s: (hz(by[(gid, cue)][s], "PAM_all") - hz(blank[s], "PAM_all")) - (hz(by[(gid, cue)][s], "PPL1_all") - hz(blank[s], "PPL1_all"))
        con.append((gid, ci([np.mean([ix(c, s) for c in APP]) - np.mean([ix(c, s) for c in AV]) for s in seeds]),
                    ci([np.mean([hz(by[(gid, c)][s], "PAM_all") - hz(blank[s], "PAM_all") for c in APP]) - np.mean([hz(by[(gid, c)][s], "PAM_all") - hz(blank[s], "PAM_all") for c in AV]) for s in seeds])))
    L += ["", "## Valence contrast (appetitive minus aversive cues)", "", "| group | (PAM − PPL1) contrast [CI] | PAM-only contrast [CI] |", "|---|---|---|"]
    L += [f"| {g} | {f(a)} | {f(b)} |" for g, a, b in con]
    rep = "\n".join(L) + "\n"; (root / "report_P2.md").write_text(rep); print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
