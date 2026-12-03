"""Model check S2 statistics (.conn-agents/tasks/model-check-S-plan.md v2), background 0 Hz, seeds 1161-1165.

Selectivity: the A2b gate exactly as in scripts/24_a2b_stats.py (own targets each >= 10 Hz mean rise over paired blank;
95% CI of the per-seed mean over own targets > 0; max rise of all other PN types < 20% of the smallest own rise; < 10% of
other PN types rise > 5 Hz; brain-wide extra over the fixed mask < 50,000). A cue passes if any dose passes.
Preservation vs the intact model (same seeds, drives, windows): paired blank-subtracted responses
  sugar->MN9 >= max(10, 0.5 x intact); loom->GF >= max(20, 0.5 x intact); DNg100->leg >= max(5, 0.5 x intact);
  MDN->T3 >= max(5, 0.5 x intact) and (T3 - T1) >= 0.5 x intact contrast;
  KC_all and MBON_all rise to DM1+15 within x0.5-x2 of intact (deviation from plan: KC mean rate, not fraction of cells active).
Candidate = >= 1 appetitive (DM1, VA2, DM1VA2) and >= 1 aversive (CO2, GEOSMIN) selective cue, and all preservation tests.

    /opt/anaconda3/bin/python scripts/27_modelcheck_S2_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

APP, AV = ("DM1", "VA2", "DM1VA2"), ("CO2", "GEOSMIN")


def hz(r, p):
    q = r["pools"][p]
    return q["drive_spikes"] / q["n"]


def f(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def main(root: Path):
    man = json.loads((root / "manifest/mc_S2.json").read_text())
    PN, TG = man["pn_types"], man["targets"]
    recs = [json.loads(l) for p in sorted((root / "runs").glob("S2_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs:
        by[(r["method"], r["stim"])][r["seed"]] = r
    settings = [g["id"] for g in man["groups"]]
    out = {"records": len(recs), "settings": {}}
    pres_ref = {}
    for st in settings:
        blank = by[(st, "blank")]; seeds = sorted(blank)
        d = lambda cid, k: np.array([hz(by[(st, cid)][s], k) - hz(blank[s], k) for s in seeds])
        # ---- selectivity
        gate, best = [], {}
        for cue, tg in TG.items():
            for inc in (1, 2, 3, 4, 6, 8, 11, 15, 19, 25):
                cid = f"{cue}+{inc}"
                own_each = {k: float(d(cid, k).mean()) for k in tg}
                own = np.mean([d(cid, k) for k in tg], axis=0)
                lo = own.mean() - stats.t.ppf(0.975, len(own) - 1) * own.std(ddof=1) / np.sqrt(len(own))
                others = {k: float(d(cid, k).mean()) for k in PN if k not in tg}
                mx = max(max(others.values()), 0.0); frac = float(np.mean([v > 5 for v in others.values()]))
                g = float(np.mean([by[(st, cid)][s]["global_fixed"]["drive_spikes"] - blank[s]["global_fixed"]["drive_spikes"] for s in seeds]))
                ok = all(v >= 10 for v in own_each.values()) and lo > 0 and mx < 0.2 * min(own_each.values()) and frac < 0.10 and g < 50000
                gate.append({"cue": cue, "inc": inc, "own": own_each, "max_other": mx, "top_other": max(others, key=others.get), "frac_other": frac, "global": g, "pass": bool(ok)})
                if ok:
                    best.setdefault(cue, []).append(inc)
        sel_app = [c for c in APP if c in best]; sel_av = [c for c in AV if c in best]
        # ---- preservation readouts (paired blank-subtracted)
        pr = {"sugar_MN9": float(d("sugar100", "MN9").mean()), "loom_GF": float(d("loom100", "DNp01").mean()),
              "DNg100_leg": float(d("dng100", "leg").mean()), "MDN_T3": float(d("mdn100", "leg_T3").mean()),
              "MDN_T3_minus_T1": float((d("mdn100", "leg_T3") - d("mdn100", "leg_T1")).mean()),
              "KC_DM1_15": float(d("DM1+15", "KC_all").mean()), "MBON_DM1_15": float(d("DM1+15", "MBON_all").mean()),
              "PPL1_DM1_15": float(d("DM1+15", "PPL1_all").mean()), "blank_PN": float(np.mean([hz(blank[s], "PN_all") for s in seeds])),
              "blank_MN9": float(np.mean([hz(blank[s], "MN9") for s in seeds]))}
        if st == "intact":
            pres_ref = pr
        out["settings"][st] = {"gate": gate, "selective_doses": best, "selective_app": sel_app, "selective_av": sel_av, "pres": pr}
    for st, o in out["settings"].items():
        p, ref = o["pres"], pres_ref
        within = lambda v, r: r != 0 and 0.5 <= v / r <= 2.0
        checks = {"sugar_MN9": p["sugar_MN9"] >= max(10, 0.5 * ref["sugar_MN9"]), "loom_GF": p["loom_GF"] >= max(20, 0.5 * ref["loom_GF"]),
                  "DNg100_leg": p["DNg100_leg"] >= max(5, 0.5 * ref["DNg100_leg"]),
                  "MDN": p["MDN_T3"] >= max(5, 0.5 * ref["MDN_T3"]) and p["MDN_T3_minus_T1"] >= 0.5 * ref["MDN_T3_minus_T1"],
                  "KC": within(p["KC_DM1_15"], ref["KC_DM1_15"]), "MBON": within(p["MBON_DM1_15"], ref["MBON_DM1_15"])}
        o["pres_checks"] = checks
        o["preserved"] = all(checks.values())
        o["candidate"] = bool(o["selective_app"]) and bool(o["selective_av"]) and o["preserved"]
    (root / "summary_S2.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# Model check S2 (background 0 Hz, 5 seeds; intact = calibrated model under the same protocol)", "",
         "| setting | selective appetitive (doses) | selective aversive (doses) | sugar→MN9 | loom→GF | DNg100→leg | MDN T3 (T3−T1) | KC / MBON / PPL1 to DM1+15 | blank PN / MN9 | preserved | candidate |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, o in out["settings"].items():
        p, c = o["pres"], o["pres_checks"]
        mark = lambda k: "" if c[k] else "✗"
        sd = lambda cs: "; ".join(f"{x} {o['selective_doses'][x]}" for x in cs) or "none"
        L.append(f"| {st} | {sd(o['selective_app'])} | {sd(o['selective_av'])} | {f(p['sugar_MN9'])}{mark('sugar_MN9')} | {f(p['loom_GF'])}{mark('loom_GF')} | "
                 f"{f(p['DNg100_leg'])}{mark('DNg100_leg')} | {f(p['MDN_T3'])} ({f(p['MDN_T3_minus_T1'])}){mark('MDN')} | {f(p['KC_DM1_15'])}{mark('KC')} / {f(p['MBON_DM1_15'])}{mark('MBON')} / {f(p['PPL1_DM1_15'])} | "
                 f"{f(p['blank_PN'])} / {f(p['blank_MN9'])} | {'yes' if o['preserved'] else 'no'} | {'**yes**' if o['candidate'] else 'no'} |")
    L += ["", "## Why cues fail the gate (best dose per cue: own rise, largest other PN type and its rise)", "", "| setting | cue | dose | own rise | largest other PN (rise) | share of others > 5 Hz | brain-wide extra |", "|---|---|---|---|---|---|---|"]
    for st, o in out["settings"].items():
        for cue in ("DM1", "VA2", "CO2", "GEOSMIN"):
            rows = [g for g in o["gate"] if g["cue"] == cue]
            g = max(rows, key=lambda g: (g["pass"], min(g["own"].values()) - 5 * g["max_other"]))
            L.append(f"| {st} | {cue} | +{g['inc']} | {', '.join(f'{k} {v:.0f}' for k, v in g['own'].items())} | {g['top_other']} ({g['max_other']:.0f}) | {100 * g['frac_other']:.0f}% | {g['global']:.0f} |")
    rep = "\n".join(L) + "\n"
    (root / "report_S2.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
