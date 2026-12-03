"""Model check C (long-window stability, 30 seeds, 5 s) and P (PAM reachability). Exploratory.
C: ignition = last-second (4-5 s) all-PN mean > 20 Hz; counts with Clopper-Pearson 95% intervals; 0/30 bounds the rate below 11.6% (two-sided upper).
P: paired blank-subtracted rises over 5 seeds; for each driven upstream type, PAM_all and the top PAM types; which upstream types sugar activates.
    /opt/anaconda3/bin/python scripts/32_modelcheck_C_P_stats.py results/lesion/modelcheck [C|P]
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def load(root, st):
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{st}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    return recs, by


def C(root):
    man = json.loads((root / "manifest/mc_C.json").read_text()); recs, by = load(root, "C")
    rate = lambda r, p, b, d: r["pools"][p]["bins"][b] / r["pools"][p]["n"] / d
    L = [f"# Model check C: long-window stability (5 s, last second scored, 30 seeds; {len(recs)} records)", "", "| candidate | bg | challenge | ignited / n [95% CI] | last-s PN Hz | 0.1-1 s PN Hz | last-s KC Hz | last-s PPL1 Hz |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for g in man["groups"]:
        for c in g["conditions"]:
            rs = list(by[(g["id"], c["id"])].values()); n = len(rs)
            if not n: continue
            last = [rate(r, "PN_all", 3, 1.0) for r in rs]; k = sum(x > 20 for x in last); lo, hi = cp(k, n)
            out[f"{g['id']}|{c['id']}"] = dict(k=k, n=n, ci=(lo, hi), last_pn=float(np.mean(last)))
            L.append(f"| {g['meta']['cand']} | {g['meta']['background_hz']} | {c['meta']['challenge']} | {k}/{n} [{lo:.2f}, {hi:.2f}] | {np.mean(last):.1f} | {np.mean([rate(r, 'PN_all', 1, 0.9) for r in rs]):.1f} | "
                     f"{np.mean([rate(r, 'KC_all', 3, 1.0) for r in rs]):.2f} | {np.mean([rate(r, 'PPL1_all', 3, 1.0) for r in rs]):.1f} |")
    (root / "summary_C.json").write_text(json.dumps(out, indent=1)); rep = "\n".join(L) + "\n"; (root / "report_C.md").write_text(rep); print(rep)


def P(root):
    man = json.loads((root / "manifest/mc_P.json").read_text()); recs, by = load(root, "P")
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    ups = [u[0] for u in man["upstream"]]
    L = ["# Model check P: what can recruit PAM? (100 Hz drive, background 0 Hz, 5 seeds, paired blanks)", "",
         "Upstream (non-KC) types of PAM by synapse count: " + ", ".join(f"{t} ({w} syn, {n} cells)" for t, w, n in man["upstream"]), "",
         "| group | drive | PAM_all rise Hz | top PAM types | PPL1 rise | KC rise | MBON rise |", "|---|---|---|---|---|---|---|"]
    for g in man["groups"]:
        gid = g["id"]; blank = by[(gid, "blank")]; seeds = sorted(blank)
        L.append(f"| {gid} | (blank PAM rate {np.mean([hz(blank[s], 'PAM_all') for s in seeds]):.2f} Hz) | | | | | |")
        for c in g["conditions"][1:]:
            d = lambda t: float(np.mean([hz(by[(gid, c['id'])][s], t) - hz(blank[s], t) for s in seeds]))
            pams = sorted(((t, d(t)) for t in man["dan_types"] if t.startswith("PAM")), key=lambda x: -x[1])[:4]
            L.append(f"| {gid} | {c['id']} | {d('PAM_all'):.2f} | {', '.join(f'{t} {v:.0f}' for t, v in pams)} | {d('PPL1_all'):.1f} | {d('KC_all'):.2f} | {d('MBON_all'):.1f} |")
        sug = {t: float(np.mean([hz(by[(gid, 'sugar100')][s], t) - hz(blank[s], t) for s in seeds])) for t in ups}
        L.append(f"| {gid} | sugar100 → upstream types | {', '.join(f'{t} {v:.0f}' for t, v in sorted(sug.items(), key=lambda x: -x[1])[:8])} | | | | |")
    rep = "\n".join(L) + "\n"; (root / "report_P.md").write_text(rep); print(rep)


if __name__ == "__main__":
    root = Path(sys.argv[1]); {"C": C, "P": P}[sys.argv[2]](root)
