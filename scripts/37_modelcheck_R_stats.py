"""Refit models vs intact: R1 stability (5 s, last second, 10 seeds; ignition = last-second all-PN mean > 20 Hz) and R2 battery (1 s, 10 seeds, paired blanks).
    /opt/anaconda3/bin/python scripts/37_modelcheck_R_stats.py results/lesion/modelcheck
"""
import json, sys, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta

root = Path(sys.argv[1]); S1, S2 = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("R1", "R2")
def load(st):
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{st}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    return recs, by
cp = lambda k, n: ((0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k)))
L = []
m1 = json.loads((root / f"manifest/mc_{S1}.json").read_text()); r1, b1 = load(S1)
ext = "LN_exc" in r1[0]["pools"]
L += [f"# Refit models: {S1} stability ({len(r1)} records) and {S2} battery", "", "| model | bg | challenge | PN ignited/n | last-s PN Hz | last-s KC Hz | last-s PPL1 Hz |" + (" LN-exc persistent/n | last-s LN-exc | last-s CX | last-s DLMn | last-s FR1 | last-s SLP314 |" if ext else ""), "|---|---|---|---|---|---|---|" + ("---|---|---|---|---|---|" if ext else "")]
rate = lambda r, p, b, d: r["pools"][p]["bins"][b] / r["pools"][p]["n"] / d
for g in m1["groups"]:
    for c in g["conditions"]:
        rs = list(b1[(g["id"], c["id"])].values()); n = len(rs); last = [rate(r, "PN_all", 3, 1.0) for r in rs]; k = sum(x > 20 for x in last)
        row = f"| {g['meta']['model']} | {g['meta']['background_hz']} | {c['meta']['challenge']} | {k}/{n} | {np.mean(last):.1f} | {np.mean([rate(r, 'KC_all', 3, 1.0) for r in rs]):.2f} | {np.mean([rate(r, 'PPL1_all', 3, 1.0) for r in rs]):.1f} |"
        if ext:
            ln = [rate(r, "LN_exc", 3, 1.0) for r in rs]
            row += f" {sum(x > 20 for x in ln)}/{n} | {np.mean(ln):.1f} | {np.mean([rate(r, 'CX', 3, 1.0) for r in rs]):.1f} | {np.mean([rate(r, 'DLMn', 3, 1.0) for r in rs]):.0f} | {np.mean([rate(r, 'FR1', 3, 1.0) for r in rs]):.0f} | {np.mean([rate(r, 'SLP314', 3, 1.0) for r in rs]):.0f} |"
        L.append(row)
m2 = json.loads((root / f"manifest/mc_{S2}.json").read_text()); r2, b2 = load(S2)
hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
kc = m2["readout"]["sparse_cells"]["KC"]; ix = {c: j for j, c in enumerate(kc)}
def vec(r):
    v = np.zeros(len(kc)); s = r["sparse"]["KC"]
    for i, c in zip(s["i"], s["c"]): v[ix[i]] = c
    return v
L += ["", f"## R2 battery ({len(r2)} records; rises over own blank, 10 seeds)", "",
      "| model | sugar→MN9 | sugar→MDN | leg sugar→MDN | bitter→MN9 | loom→GF | loom→DNp02/04/11 | DNg100→leg | MDN→T3−T1 | food: late PN / KC resp / KC eff | k16 KC resp | KC overlap k4,k16 | food MBON / PPL1 / PAM |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in m2["groups"]:
    gid = g["id"]; bl = b2[(gid, "blank")]; seeds = sorted(bl)
    d = lambda cue, t: float(np.mean([hz(b2[(gid, cue)][s], t) - hz(bl[s], t) for s in seeds]))
    dnx = lambda cue: float(np.mean([sum(b2[(gid, cue)][s]["pools"][t]["drive_spikes"] - bl[s]["pools"][t]["drive_spikes"] for t in ("DNp02", "DNp04", "DNp11")) / sum(bl[s]["pools"][t]["n"] for t in ("DNp02", "DNp04", "DNp11")) for s in seeds]))
    B = {s: vec(bl[s]) for s in seeds}
    def kcm(cue):
        fr, ef, sets = [], [], {}
        for s in seeds:
            v = vec(b2[(gid, cue)][s]); e = np.maximum(0, v - B[s]); rs = (v - B[s]) > 3 * np.sqrt(B[s] + 1); sets[s] = rs; fr.append(rs.mean())
            ef.append(e.sum() ** 2 / (e ** 2).sum() / len(kc) if (e ** 2).sum() else 0)
        return float(np.mean(fr)), float(np.mean(ef)), sets
    fF, fE, _ = kcm("foodlike+15"); latepn = np.mean([b2[(gid, "foodlike+15")][s]["pools"]["PN_all"]["bins"][2] / 686 / 0.5 for s in seeds])
    ov = {}; k16 = []
    for k in (4, 16):
        ids = [c["id"] for c in g["conditions"] if c["meta"].get("k") == k]; S = {i: kcm(i) for i in ids}
        if k == 16: k16 = [S[i][0] for i in ids]
        js = [float((S[a][2][s] & S[b][2][s]).sum() / (S[a][2][s] | S[b][2][s]).sum()) for a, b in itertools.combinations(ids, 2) for s in seeds if (S[a][2][s] | S[b][2][s]).sum()]
        ov[k] = np.mean(js) if js else float("nan")
    t3 = float(np.mean([(hz(b2[(gid, "mdn100")][s], "leg_T3") - hz(bl[s], "leg_T3")) - (hz(b2[(gid, "mdn100")][s], "leg_T1") - hz(bl[s], "leg_T1")) for s in seeds]))
    L.append(f"| {gid} | {d('labsugar100', 'MN9'):.1f} | {d('labsugar100', 'MDN'):.1f} | {d('legsugar150', 'MDN'):.1f} | {d('bitter100', 'MN9'):.1f} | {d('loom100', 'DNp01'):.0f} | {dnx('loom100'):.0f} | "
             f"{d('dng100', 'leg'):.1f} | {t3:.1f} | {latepn:.1f} / {100 * fF:.1f}% / {fE:.3f} | {100 * np.mean(k16):.1f}% | {ov[4]:.2f}, {ov[16]:.2f} | "
             f"{d('foodlike+15', 'MBON_all'):.1f} / {d('foodlike+15', 'PPL1_all'):.1f} / {d('foodlike+15', 'PAM_all'):.2f} |")
rep = "\n".join(L) + "\n"; (root / f"report_{S1}_{S2}.md").write_text(rep); print(rep)
