"""Model check S1 statistics (.conn-agents/tasks/model-check-S-plan.md v2): ignition incidence per setting and challenge.

Ignition in a trial (frozen): late (500-1000 ms) mean PN > 20 Hz, or any target PN type late > 40 Hz.
Stable at B0: 0 ignitions in all seeds of the three B0 challenges. Advance: stable at B0 and DM1 pulse raises DM1_lPN >= 10 Hz
in the first 100 ms (seed mean); cap 8, closest to calibrated first (|log gE| + |log gO|, gE 0 counted as 3; ties by smaller gO).

    /opt/anaconda3/bin/python scripts/26_modelcheck_S1_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import beta

TARGETS = ["DM1_lPN", "VA2_adPN", "V_ilPN", "V_l2PN", "DA2_lPN"]
CHALLENGES = ["B0_blank", "B0_DM1_pulse", "B0_VA2_pulse", "B1_blank", "B1_off", "B6_blank", "B6_off"]


def rate(r, pool, b, dur):
    q = r["pools"][pool]
    return q["bins"][b] / q["n"] / dur


def ignited(r):
    late = rate(r, "PN_all", 2, 0.5)
    return late > 20 or any(rate(r, t, 2, 0.5) > 40 for t in TARGETS)


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def main(root: Path):
    recs = [json.loads(l) for p in sorted((root / "runs").glob("S1_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    meta = {}
    for r in recs:
        st = r["group_meta"]["setting"]; meta[st] = r["group_meta"]
        by[(st, r["cond_meta"]["challenge"])].append(r)
    rows = []
    for st, m in meta.items():
        row = {"setting": st, "gE": m["gE"], "gO": m["gO"], "edge": m["edge"], "model": m.get("model")}
        for ch in CHALLENGES:
            rs = by.get((st, ch), [])
            k = sum(ignited(r) for r in rs); n = len(rs)
            row[ch] = {"ignited": k, "n": n, "ci": cp(k, n) if n else None,
                       "late_PN_mean": sum(rate(r, "PN_all", 2, 0.5) for r in rs) / n if n else None}
        pulse = by.get((st, "B0_DM1_pulse"), [])
        row["dm1_early"] = sum(rate(r, "DM1_lPN", 0, 0.1) for r in pulse) / len(pulse) if pulse else None
        va2 = by.get((st, "B0_VA2_pulse"), [])
        row["va2_early"] = sum(rate(r, "VA2_adPN", 0, 0.1) for r in va2) / len(va2) if va2 else None
        row["stable_B0"] = all(row[c]["n"] and row[c]["ignited"] == 0 for c in CHALLENGES[:3])
        row["stable_B1"] = all(row[c]["n"] and row[c]["ignited"] == 0 for c in ("B1_blank", "B1_off"))
        row["stable_B6"] = all(row[c]["n"] and row[c]["ignited"] == 0 for c in ("B6_blank", "B6_off"))
        row["responds"] = row["dm1_early"] is not None and row["dm1_early"] >= 10
        rows.append(row)
    dist = lambda r: (abs(math.log(r["gE"])) if r["gE"] > 0 else 3.0) + abs(math.log(r["gO"]))
    adv = sorted([r for r in rows if r["stable_B0"] and r["responds"] and not r["setting"].startswith("alt_")], key=lambda r: (dist(r), r["gO"]))
    adv += sorted([r for r in rows if r["stable_B0"] and r["responds"] and r["setting"].startswith("alt_")], key=lambda r: (dist(r), r["gO"]))
    adv = adv[:8]
    out = {"records": len(recs), "rows": rows, "advance": [r["setting"] for r in adv]}
    (root / "summary_S1.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda v, nd=0: "—" if v is None else f"{v:.{nd}f}"
    L = ["# Model check S1: ignition incidence (ignited seeds / 10)", "",
         f"{len(recs)} records. Ignition = late PN > 20 Hz or a target PN type > 40 Hz. Stable at B0 = 0/10 in all three B0 challenges.", "",
         "| setting | gE | gO | B0 blank | B0 DM1 pulse | B0 VA2 pulse | B1 blank | B1 off | B6 blank | B6 off | DM1 PN early Hz | VA2 PN early Hz | stable B0 / B1 / B6 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["setting"].startswith("alt_"), -r["gE"], r["gO"])):
        cell = lambda c: f"{r[c]['ignited']}/{r[c]['n']}"
        L.append(f"| {r['setting']} | {r['gE']} | {r['gO']} | " + " | ".join(cell(c) for c in CHALLENGES) +
                 f" | {f(r['dm1_early'])} | {f(r['va2_early'])} | {'✓' if r['stable_B0'] else '✗'} / {'✓' if r['stable_B1'] else '✗'} / {'✓' if r['stable_B6'] else '✗'} |")
    L += ["", f"Advance to S2 (frozen rule, cap 8): {', '.join(out['advance']) or 'none'}.",
          "0/10 ignitions bounds the per-trial ignition probability below 30.8% (one-sided 95%); S3 uses 30 seeds."]
    rep = "\n".join(L) + "\n"
    (root / "report_S1.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
