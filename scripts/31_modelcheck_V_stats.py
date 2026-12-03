"""Model check V (exploratory): acute recruitment of dopaminergic (PAM = reward family, PPL1 = punishment family) and MBON types by appetitive
vs aversive cues, under the intact model and a candidate; pathway cuts (KC outputs; PN -> lateral-horn/non-KC targets) locate the route.
Paired per seed against the group's blank (same snapshot); 10 seeds; 95% t intervals. No plasticity: acute recruitment, not learning or valence.
    /opt/anaconda3/bin/python scripts/31_modelcheck_V_stats.py results/lesion/modelcheck
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

APP = ["DM1+15", "VA2+15", "DM1VA2+15", "sugar100"]; AV = ["CO2+25", "GEOSMIN+25", "bitter100", "loom100"]


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h


def main(root):
    man = json.loads((root / "manifest/mc_V.json").read_text())
    recs = [json.loads(l) for p in sorted((root / "runs").glob("V_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    out = {}; L = ["# Model check V: dopamine / MBON recruitment by appetitive vs aversive cues (background 0 Hz, 10 seeds, paired blanks)", ""]
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank); o = {}
        for cue in APP + AV:
            d = lambda t: np.array([hz(by[(gid, cue)][s], t) - hz(blank[s], t) for s in seeds])
            o[cue] = {"PAM": ci(d("PAM_all")), "PPL1": ci(d("PPL1_all")), "MBON": ci(d("MBON_all")), "KC": ci(d("KC_all")),
                      "idx": ci(d("PPL1_all") - d("PAM_all")),
                      "types": {t: float(d(t).mean()) for t in man["mbon_types"] + man["dan_types"] if t in blank[seeds[0]]["pools"]}}
        out[gid] = o
    L += ["| group | cue | PAM rise Hz [CI] | PPL1 rise Hz [CI] | PPL1 − PAM [CI] | MBON_all | KC | top DAN types | top MBON types |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda c: f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"
    for gid, o in out.items():
        for cue in APP + AV:
            q = o[cue]; dan = sorted(((t, v) for t, v in q["types"].items() if t.startswith(("PAM", "PPL1"))), key=lambda x: -x[1])[:3]
            mb = sorted(((t, v) for t, v in q["types"].items() if t.startswith("MBON")), key=lambda x: -x[1])[:3]
            L.append(f"| {gid} | {cue} | {f(q['PAM'])} | {f(q['PPL1'])} | {f(q['idx'])} | {q['MBON'][0]:.1f} | {q['KC'][0]:.2f} | {', '.join(f'{t} {v:.0f}' for t, v in dan)} | {', '.join(f'{t} {v:.0f}' for t, v in mb)} |")
    # appetitive vs aversive contrast of the PPL1-PAM index, per group (mean over cues of each class; seeds paired)
    L += ["", "## Valence contrast: mean PPL1 − PAM rise, aversive cues minus appetitive cues (odours only, and all cues)", "", "| group | odours: aversive − appetitive [CI] | all cues [CI] |", "|---|---|---|"]
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank)
        ix = lambda cue, s: (hz(by[(gid, cue)][s], "PPL1_all") - hz(blank[s], "PPL1_all")) - (hz(by[(gid, cue)][s], "PAM_all") - hz(blank[s], "PAM_all"))
        od = [np.mean([ix(c, s) for c in AV[:2]]) - np.mean([ix(c, s) for c in APP[:3]]) for s in seeds]
        al = [np.mean([ix(c, s) for c in AV]) - np.mean([ix(c, s) for c in APP]) for s in seeds]
        L.append(f"| {gid} | {f(ci(od))} | {f(ci(al))} |")
    (root / "summary_V.json").write_text(json.dumps(out, indent=1)); rep = "\n".join(L) + "\n"; (root / "report_V.md").write_text(rep); print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
