"""Model check K1 (exploratory, 5-hour autonomous block 2026-11-22): Kenyon-cell threshold sweep on the gE 0.1 AL, background 0 Hz.

Paired per seed against the same group's blank (all conditions branch from one snapshot). Per setting:
  KC evoked e_i = max(0, c_odour_i - c_blank_i); effective fraction (sum e)^2 / (sum e^2) / N_KC (calib_eval kcEff, target 0.08);
  responder set = cells with c_odour - c_blank > 3 sqrt(c_blank + 1) (calib_eval SIGMA rule); fraction and DM1+15 vs VA2+15 Jaccard;
  blank KC rate; MBON / PPL1 / PAM evoked; late (500-1000 ms) PN mean and any target type (ignition rule of S1); sugar->MN9, loom->GF.
Criteria declared before the results were read ("KC-good"): for DM1+15 and VA2+15 each, effective fraction in [0.04, 0.16] and
responder fraction >= 0.01; Jaccard(DM1+15, VA2+15) < 0.3; blank KC < 1 Hz; no ignition in any seed or odour/blank condition
(late all-PN mean <= 20 Hz; the S1 target-type clause is dropped because sustained cues drive their own target PNs); sugar->MN9 and loom->GF >= 0.5 x intact; MBON_all rise to DM1+15 > 0 with 95% CI > 0.

    /opt/anaconda3/bin/python scripts/28_modelcheck_K1_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

TARGETS = ["DM1_lPN", "VA2_adPN", "V_ilPN", "V_l2PN", "DA2_lPN"]


def hz(r, p):
    q = r["pools"][p]
    return q["drive_spikes"] / q["n"]


def late(r, p):
    q = r["pools"][p]
    return q["bins"][2] / q["n"] / 0.5


def vec(r, n_index):
    v = np.zeros(len(n_index))
    s = r["sparse"]["KC"]
    for i, c in zip(s["i"], s["c"]):
        v[n_index[i]] = c
    return v


def ci_lo(x):
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float(x.mean())
    return float(x.mean() - stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def main(root: Path, stage="K1"):
    man = json.loads((root / f"manifest/mc_{stage}.json").read_text())
    kc = man["readout"]["sparse_cells"]["KC"]; idx = {c: k for k, c in enumerate(kc)}
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{stage}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs:
        by[(r["method"], r["stim"])][r["seed"]] = r
    settings = [g["id"] for g in man["groups"]]; meta = {g["id"]: g["meta"] for g in man["groups"]}
    odours = [c["id"] for c in man["groups"][0]["conditions"] if c["meta"]["kind"] == "odour"]
    out = {"records": len(recs), "settings": {}}
    for st in settings:
        blank = by[(st, "blank")]; seeds = sorted(blank)
        B = {s: vec(blank[s], idx) for s in seeds}
        o = {"meta": meta[st], "blank_KC_hz": float(np.mean([hz(blank[s], "KC_all") for s in seeds])), "odour": {}, "types": {}}
        resp = {}
        for cid in odours:
            eff, frac, mb, ppl, pam, kch, sets = [], [], [], [], [], [], []
            for s in seeds:
                r = by[(st, cid)][s]; v = vec(r, idx); e = np.maximum(0, v - B[s])
                eff.append(float(e.sum() ** 2 / (e ** 2).sum() / len(kc)) if (e ** 2).sum() > 0 else 0.0)
                rs = (v - B[s]) > 3 * np.sqrt(B[s] + 1); sets.append(rs); frac.append(float(rs.mean()))
                mb.append(hz(r, "MBON_all") - hz(blank[s], "MBON_all")); ppl.append(hz(r, "PPL1_all") - hz(blank[s], "PPL1_all"))
                pam.append(hz(r, "PAM_all") - hz(blank[s], "PAM_all")); kch.append(hz(r, "KC_all") - hz(blank[s], "KC_all"))
            resp[cid] = sets
            o["odour"][cid] = {"kc_eff": float(np.mean(eff)), "kc_frac": float(np.mean(frac)), "kc_rise_hz": float(np.mean(kch)), "mbon": float(np.mean(mb)),
                               "mbon_lo": ci_lo(mb), "ppl1": float(np.mean(ppl)), "pam": float(np.mean(pam))}
        jac = lambda a, b: [float((x & y).sum() / max(1, (x | y).sum())) for x, y in zip(resp[a], resp[b])]
        o["jaccard_DM1_VA2_15"] = float(np.mean(jac("DM1+15", "VA2+15"))); o["jaccard_DM1_VA2_25"] = float(np.mean(jac("DM1+25", "VA2+25")))
        o["jaccard_DM1_15_25"] = float(np.mean(jac("DM1+15", "DM1+25")))
        # per-type MBON / DAN rises (Hz) for each odour
        for cid in odours:
            o["types"][cid] = {t: float(np.mean([hz(by[(st, cid)][s], t) - hz(blank[s], t) for s in seeds])) for t in man["mbon_types"] + man["dan_types"] if t in blank[seeds[0]]["pools"]}
        ign = []
        for cid in ["blank"] + odours:
            for s in seeds:
                r = by[(st, cid)][s]
                if late(r, "PN_all") > 20:   # sustained cues drive their own target PNs, so only the all-PN mean counts (fix 2026-11-22)
                    ign.append(f"{cid}/{s}")
        o["ignitions"] = ign
        o["sugar_MN9"] = float(np.mean([hz(by[(st, "sugar100")][s], "MN9") - hz(blank[s], "MN9") for s in seeds]))
        o["loom_GF"] = float(np.mean([hz(by[(st, "loom100")][s], "DNp01") - hz(blank[s], "DNp01") for s in seeds]))
        o["late_PN_DM1_25"] = float(np.mean([late(by[(st, "DM1+25")][s], "PN_all") for s in seeds]))
        out["settings"][st] = o
    ref = out["settings"]["intact"]
    for st, o in out["settings"].items():
        od = o["odour"]
        c = {"eff_DM1": 0.04 <= od["DM1+15"]["kc_eff"] <= 0.16, "eff_VA2": 0.04 <= od["VA2+15"]["kc_eff"] <= 0.16,
             "frac": od["DM1+15"]["kc_frac"] >= 0.01 and od["VA2+15"]["kc_frac"] >= 0.01, "jaccard": o["jaccard_DM1_VA2_15"] < 0.3,
             "blank_KC": o["blank_KC_hz"] < 1, "no_ignition": not o["ignitions"], "sugar": o["sugar_MN9"] >= 0.5 * ref["sugar_MN9"],
             "loom": o["loom_GF"] >= 0.5 * ref["loom_GF"], "mbon": od["DM1+15"]["mbon_lo"] > 0}
        o["checks"] = c; o["kc_good"] = all(c.values())
    (root / f"summary_{stage}.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda v, nd=2: f"{v:.{nd}f}"
    L = [f"# Model check {stage}: Kenyon-cell threshold sweep (background 0 Hz, 5 seeds, paired blanks)", "",
         "| setting | blank KC Hz | KC eff DM1+15 / VA2+15 | KC responders DM1+15 / VA2+15 | Jaccard DM1·VA2 (15) | KC rise Hz DM1+15 | MBON / PPL1 / PAM rise DM1+15 | MBON CO2+25 | ignitions | sugar→MN9 | loom→GF | KC-good |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, o in out["settings"].items():
        od = o["odour"]; fails = [k for k, v in o["checks"].items() if not v]
        L.append(f"| {st} | {f(o['blank_KC_hz'])} | {f(od['DM1+15']['kc_eff'], 3)} / {f(od['VA2+15']['kc_eff'], 3)} | {100 * od['DM1+15']['kc_frac']:.1f}% / {100 * od['VA2+15']['kc_frac']:.1f}% | "
                 f"{f(o['jaccard_DM1_VA2_15'])} | {f(od['DM1+15']['kc_rise_hz'])} | {f(od['DM1+15']['mbon'], 1)} / {f(od['DM1+15']['ppl1'], 1)} / {f(od['DM1+15']['pam'], 1)} | {f(od['CO2+25']['mbon'], 1)} | "
                 f"{len(o['ignitions'])} | {f(o['sugar_MN9'], 1)} | {f(o['loom_GF'], 0)} | {'**yes**' if o['kc_good'] else 'no (' + ', '.join(fails) + ')'} |")
    rep = "\n".join(L) + "\n"
    (root / f"report_{stage}.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(sys.argv[2:3]))
