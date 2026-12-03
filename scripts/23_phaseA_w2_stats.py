"""Phase A wave 2 statistics (.conn-agents/tasks/phaseA-plan.md v2): A1 pair interactions and the A2 dopamine screen.

    /opt/anaconda3/bin/python scripts/23_phaseA_w2_stats.py results/lesion/phaseA
Writes report_phaseA_w2.md and summary_phaseA_w2.json.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def f(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(root, exp):
    out = []
    for p in sorted((root / "runs").glob("w2_*.ndjson")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["exp"] == exp:
                    out.append(r)
    return out


def gf(r):
    return r["pools"]["DNp01"]["evoked_hz_per_cell"]


def a1pairs(recs):
    by = defaultdict(dict)
    for r in recs:
        by[(r["method"], r["stim"])][r["seed"]] = r
    types = sorted({c for r in recs for c in (r["group_meta"] or {}).get("cut", []) if len(r["group_meta"]["cut"]) == 1})
    res = {}
    for ctx in ("L0", "L3"):
        for stim in ("lplc2", "lc4", "both"):
            base = by[(ctx, stim)]
            seeds = sorted(base)
            single = {t: np.array([gf(by[(f"{ctx}+{t}", stim)][s]) - gf(base[s]) for s in seeds]) for t in types}
            rows = []
            for i, a in enumerate(types):
                for b in types[i + 1:]:
                    k = (f"{ctx}+{a}&{b}", stim) if (f"{ctx}+{a}&{b}", stim) in by else (f"{ctx}+{b}&{a}", stim)
                    ab = np.array([gf(by[k][s]) - gf(base[s]) for s in seeds])
                    inter = ab - single[a] - single[b]
                    t_ = stats.ttest_1samp(inter, 0.0) if inter.std(ddof=1) > 0 else None
                    rows.append({"a": a, "b": b, "drop_a": float(single[a].mean()), "drop_b": float(single[b].mean()), "drop_ab": float(ab.mean()),
                                 "interaction": float(inter.mean()), "interaction_sd": float(inter.std(ddof=1)), "p": float(t_.pvalue) if t_ is not None else (0.0 if abs(inter.mean()) > 0 else 1.0)})
            ph = holm([r["p"] for r in rows])
            for r, q in zip(rows, ph):
                r["p_holm"] = float(q)
            res[f"{ctx}|{stim}"] = {"base_gf": float(np.mean([gf(base[s]) for s in seeds])), "singles": {t: float(v.mean()) for t, v in single.items()},
                                    "pairs": sorted(rows, key=lambda r: r["interaction"])}
    return res


def a2main(recs):
    by = defaultdict(dict)
    for r in recs:
        by[r["stim"]][r["seed"]] = r
    pools = list(recs[0]["pools"].keys())
    def m(c, p):
        v = [r["pools"][p]["evoked_hz_per_cell"] for r in by.get(c, {}).values()]
        return float(np.mean(v)) if v else np.nan
    cues = sorted({c.split("|")[0] for c in by})
    ivs = sorted({c.split("|")[1] for c in by})
    # recruitment by each cue (no intervention)
    rec = {c: {p: m(f"{c}|none", p) - m("blank|none", p) for p in pools} for c in cues if c != "blank"}
    # modulation (difference in differences) for every intervention
    key = ["MN9", "DNp01", "MBON_all", "KC_all", "PAM_all", "PPL1_all", "DNp04", "DNp02", "DNp11", "leg", "MM"]
    did = {}
    for iv in ivs:
        if iv == "none":
            continue
        for c in cues:
            if c == "blank":
                continue
            did[f"{c}|{iv}"] = {p: (m(f"{c}|{iv}", p) - m(f"blank|{iv}", p)) - (m(f"{c}|none", p) - m("blank|none", p)) for p in key}
    alone = {iv: {p: m(f"blank|{iv}", p) - m("blank|none", p) for p in key} for iv in ivs if iv != "none"}
    return {"pools": pools, "cues": cues, "interventions": ivs, "recruitment": rec, "did": did, "intervention_alone": alone}


def report(o):
    L = ["# Phase A wave 2", "", "## A1 pairwise cuts of GF inputs (fresh seeds 1111–1115; ΔGF Hz/cell vs the context baseline)", ""]
    for k in ("L3|both", "L0|both", "L3|lplc2", "L3|lc4"):
        x = o["a1"][k]
        L += [f"### {k} (baseline GF {f(x['base_gf'])} Hz)", "", "| pair | drop A | drop B | drop A+B | interaction | Holm p |", "|---|---|---|---|---|---|"]
        rows = x["pairs"]
        for r in rows[:8] + rows[-4:]:
            L.append(f"| {r['a']} + {r['b']} | {f(r['drop_a'])} | {f(r['drop_b'])} | {f(r['drop_ab'])} | {f(r['interaction'])} | {f(r['p_holm'], 3)} |")
        L.append("")
    y = o["a2"]
    L += ["## A2 cue recruitment (no intervention; Δ evoked Hz/cell vs blank; background none)", "",
          "| cue | PAM_all | PPL1_all | MBON_all | KC_all | MN9 | GF | DNp04 | top PAM types | top PPL1 types | top MBON types |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    pam = [p for p in y["pools"] if p.startswith("PAM") and p[3:5].isdigit()]
    ppl = [p for p in y["pools"] if p.startswith("PPL1") and p != "PPL1_all"]
    mb = [p for p in y["pools"] if p.startswith("MBON") and p != "MBON_all"]
    for c, r in y["recruitment"].items():
        top = lambda ps: ", ".join(f"{p} {r[p]:.0f}" for p in sorted(ps, key=lambda p: -r[p])[:3] if r[p] > 1) or "—"
        L.append(f"| {c} | {f(r['PAM_all'])} | {f(r['PPL1_all'])} | {f(r['MBON_all'])} | {f(r['KC_all'])} | {f(r['MN9'])} | {f(r['DNp01'])} | {f(r['DNp04'])} | {top(pam)} | {top(ppl)} | {top(mb)} |")
    L += ["", "## A2 interventions alone (blank; Δ Hz/cell)", "", "| intervention | " + " | ".join(["MN9", "DNp01", "MBON_all", "KC_all", "PAM_all", "PPL1_all", "MM"]) + " |", "|---" * 8 + "|"]
    for iv, r in y["intervention_alone"].items():
        L.append(f"| {iv} | " + " | ".join(f(r[p]) for p in ["MN9", "DNp01", "MBON_all", "KC_all", "PAM_all", "PPL1_all", "MM"]) + " |")
    L += ["", "## A2 cue modulation by interventions (difference in differences, Hz/cell): sugar → MN9, loom → GF, odour → MBON_all", "",
          "| intervention | sugar25 MN9 | sugar100 MN9 | sugar160 MN9 | loom50 GF | loom100 GF | odor100 MBON | co2_100 MBON | geosmin100 MBON |", "|---|---|---|---|---|---|---|---|---|"]
    for iv in y["interventions"]:
        if iv == "none":
            continue
        g = lambda c, p: y["did"].get(f"{c}|{iv}", {}).get(p)
        L.append(f"| {iv} | {f(g('sugar25', 'MN9'))} | {f(g('sugar100', 'MN9'))} | {f(g('sugar160', 'MN9'))} | {f(g('loom50', 'DNp01'))} | {f(g('loom100', 'DNp01'))} | "
                 f"{f(g('odor100', 'MBON_all'))} | {f(g('co2100', 'MBON_all'))} | {f(g('geosmin100', 'MBON_all'))} |")
    return "\n".join(L) + "\n"


def main(root: Path):
    o = clean({"a1": a1pairs(load(root, "A1pairs")), "a2": a2main(load(root, "A2main"))})
    (root / "summary_phaseA_w2.json").write_text(json.dumps(o, indent=1, allow_nan=False) + "\n")
    rep = report(o)
    (root / "report_phaseA_w2.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
