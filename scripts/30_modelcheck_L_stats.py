"""Model check L (exploratory): X1 headline lesions (L0-L5) under the intact model and a candidate, at ORN 6 Hz (original X1 protocol) and 0 Hz.
Paired per seed: evoked = stimulus drive-window rate minus the same group's blank (same seed, same snapshot); lesion effect = lesion evoked
minus L0 evoked of the same model/background/seed (different groups, same seed). 95% t intervals over 10 seeds.
    /opt/anaconda3/bin/python scripts/30_modelcheck_L_stats.py results/lesion/modelcheck
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0
    return m, m - h, m + h


def main(root):
    man = json.loads((root / "manifest/mc_L.json").read_text())
    recs = [json.loads(l) for p in sorted((root / "runs").glob("L_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    DNX = ["DNp02", "DNp04", "DNp11"]
    dnx = lambda r: sum(r["pools"][t]["drive_spikes"] for t in DNX) / sum(r["pools"][t]["n"] for t in DNX)
    par = by[("intact|bg6|L0", "loom_both")][1101]["pools"]["DNp01"]["drive_spikes"]
    L = [f"# Model check L: X1 lesions under intact vs candidate ({recs[0]['method'] if recs else ''} ...)", "", f"Parity: intact, ORN 6 Hz, L0, loom_both, seed 1101 GF spikes = {par} (X1/fb_lesion: 419).", "",
         "| model | bg | lesion | stim | GF evoked Hz (L0 → lesion) | GF change Hz [95% CI] | GF % | DNp02/04/11 evoked (L0 → lesion) | DNX change % | late PN Hz (blank) |", "|---|---|---|---|---|---|---|---|---|---|"]
    models = sorted({g["meta"]["model"] for g in man["groups"]}, key=lambda m: m != "intact")
    out = {}
    for m in models:
        for bg in (6, 0):
            base = f"{m}|bg{bg}|L0"
            for les in ["L1", "L2", "L3", "L4", "L5"]:
                gid = f"{m}|bg{bg}|{les}"
                for stim in ["loom_lplc2", "loom_lc4", "loom_both"]:
                    s0 = by[(base, stim)]; s1 = by[(gid, stim)]; b0 = by[(base, "blank")]; b1 = by[(gid, "blank")]; seeds = sorted(s0)
                    g0 = [hz(s0[s], "DNp01") - hz(b0[s], "DNp01") for s in seeds]; g1 = [hz(s1[s], "DNp01") - hz(b1[s], "DNp01") for s in seeds]
                    d0 = [dnx(s0[s]) - dnx(b0[s]) for s in seeds]; d1 = [dnx(s1[s]) - dnx(b1[s]) for s in seeds]
                    dg = ci(np.array(g1) - np.array(g0)); pg = 100 * dg[0] / np.mean(g0) if abs(np.mean(g0)) >= 10 else float("nan")
                    pd = 100 * (np.mean(d1) - np.mean(d0)) / np.mean(d0) if abs(np.mean(d0)) >= 10 else float("nan")
                    lpn = np.mean([b1[s]["pools"]["PN_all"]["bins"][2] / b1[s]["pools"]["PN_all"]["n"] / 0.5 for s in seeds])
                    out[f"{gid}|{stim}"] = dict(gf0=float(np.mean(g0)), gf1=float(np.mean(g1)), dgf=dg, gf_pct=pg, dnx0=float(np.mean(d0)), dnx1=float(np.mean(d1)), dnx_pct=pd, late_pn=float(lpn))
                    if stim == "loom_both" or les in ("L1", "L2"):
                        L.append(f"| {m} | {bg} | {les} | {stim} | {np.mean(g0):.1f} → {np.mean(g1):.1f} | {dg[0]:.1f} [{dg[1]:.1f}, {dg[2]:.1f}] | {pg:.0f}% | {np.mean(d0):.1f} → {np.mean(d1):.1f} | {pd:.0f}% | {lpn:.1f} |")
    (root / "summary_L.json").write_text(json.dumps(out, indent=1)); rep = "\n".join(L) + "\n"; (root / "report_L.md").write_text(rep); print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
