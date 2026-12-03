"""Stage 1 statistics for the lesion controls (.conn-agents/tasks/lesion-controls-plan.md v2).

Inputs: runner records (results/lesion/stage1/runs/*.ndjson: task 0 = L0/L3/L4 baselines, C1 and C2 lesions) and the
manifests (results/lesion/stage1/manifest/c1.json, c2.json). Every lesion's value is the mean over its seeds of the paired
change (lesioned minus intact L0, same seed) in evoked rate, Hz/cell. Percents only when intact >= 10 Hz/cell.

    /opt/anaconda3/bin/python scripts/21_lesion_controls_stats.py results/lesion/stage1
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_MIN_HZ = 10.0
rng = np.random.default_rng(20261121)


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


def boot_median_diff(a, b, n=10000):
    a, b = np.asarray(a), np.asarray(b)
    da = rng.choice(a, (n, len(a))); db = rng.choice(b, (n, len(b)))
    d = np.median(da, 1) - np.median(db, 1)
    return float(np.median(a) - np.median(b)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main(root: Path):
    recs = [json.loads(l) for p in sorted((root / "runs").glob("*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    c1m = json.loads((root / "manifest/c1.json").read_text())
    c2m = json.loads((root / "manifest/c2.json").read_text())
    base = {r["seed"]: r for r in recs if r["lesion"] == "L0" and r["stim"] == "loom_both"}
    tgt = defaultdict(dict)
    for r in recs:
        if r["lesion"] in ("L3", "L4"):
            tgt[r["lesion"]][r["seed"]] = r
    by = defaultdict(dict)
    for r in recs:
        if r.get("family") in ("C1", "C2"):
            by[r["lesion"]][r["seed"]] = r
    ev = lambda r, k: r[k]["evoked_hz_per_cell"]
    tev = lambda r, t: r["types"][t]["evoked_hz_per_cell"]
    out = {"n_records": len(recs), "baseline_seeds": sorted(base)}

    # ---------------------------------------------------------------- C1
    gf_intact = float(np.mean([ev(base[s], "gf") for s in base]))
    l3 = tgt.get("L3", {})
    l3_delta = float(np.mean([ev(l3[s], "gf") - ev(base[s], "gf") for s in l3])) if l3 else None
    lesions, missing = [], []
    for L in c1m["lesions"]:
        if L.get("infeasible"):
            continue
        runs = by.get(L["id"], {})
        seeds = [s for s in c1m["seeds"] if s in runs and s in base]
        if len(seeds) != len(c1m["seeds"]):
            missing.append(L["id"]); continue
        d = np.array([ev(runs[s], "gf") - ev(base[s], "gf") for s in seeds])
        cut = np.mean([runs[s]["cut_sources"]["drive_hz"] for s in seeds])
        dn = np.mean([ev(runs[s], "dnx") - ev(base[s], "dnx") for s in seeds])
        m = L["meta"]
        lesions.append({"id": L["id"], "arm": m["arm"], "dose": m["dose"], "delta_gf": float(d.mean()), "seed_sd": float(d.std(ddof=1)) if len(d) > 1 else None,
                        "achieved": m["achieved_total"], "n_edges": m["n_edges"], "n_sources": m["n_sources"], "largest_edge_share": m["largest_edge_share"],
                        "cut_sources_drive_hz_lesioned": float(cut), "delta_dnx": float(dn), "per_seed": d.tolist()})
    c1 = {"gf_intact_hz": gf_intact, "L3_full_delta_gf": l3_delta, "L3_full_input": sum(c1m["l3_input_per_cell"]), "missing": missing, "by_dose": {}}
    for dose in c1m["doses"]:
        A = [l for l in lesions if l["arm"] == "A" and l["dose"] == dose]
        B = [l for l in lesions if l["arm"] == "B" and l["dose"] == dose]
        row = {}
        for name, arm in (("A", A), ("B", B)):
            v = np.array([l["delta_gf"] for l in arm])
            row[name] = {"n": len(v), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                         "min": float(v.min()), "max": float(v.max()), "pct_median": 100 * float(np.median(v)) / gf_intact,
                         "edges_median": float(np.median([l["n_edges"] for l in arm])), "largest_edge_share_median": float(np.median([l["largest_edge_share"] for l in arm])),
                         "delta_dnx_median": float(np.median([l["delta_dnx"] for l in arm])),
                         "cut_sources_drive_hz_median": float(np.median([l["cut_sources_drive_hz_lesioned"] for l in arm]))}
        if A and B:
            diff, ci = boot_median_diff([l["delta_gf"] for l in A], [l["delta_gf"] for l in B])
            # seed-panel sensitivity: resample seed columns jointly for both arms
            S = len(c1m["seeds"]); pa = np.array([l["per_seed"] for l in A]); pb = np.array([l["per_seed"] for l in B])
            ds = []
            for _ in range(5000):
                cols = rng.integers(0, S, S)
                ds.append(np.median(pa[:, cols].mean(1)) - np.median(pb[:, cols].mean(1)))
            row["A_minus_B_median"] = diff
            row["A_minus_B_ci95_lesions"] = ci
            row["A_minus_B_ci95_seed_columns"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
        c1["by_dose"][str(dose)] = row
    sds = [l["seed_sd"] for l in lesions if l["seed_sd"] is not None]
    c1["seed_sd_pooled_hz"] = float(np.sqrt(np.mean(np.square(sds)))) if sds else None
    c1["between_lesion_sd_hz"] = {f"{a}.{d}": float(np.std([l["delta_gf"] for l in lesions if l["arm"] == a and l["dose"] == d], ddof=1))
                                  for a in ("A", "B") for d in c1m["doses"]}
    out["c1"] = c1
    out["c1_lesions"] = lesions

    # ---------------------------------------------------------------- C2
    c2 = []
    types = c2m["types"]
    bseeds = sorted(base)
    for L in c2m["lesions"]:
        t, runs = L["meta"]["type"], by.get(L["id"], {})
        seeds = [s for s in c2m["seeds"] if s in runs and s in base]
        if not seeds:
            continue
        intact = float(np.mean([tev(base[s], t) for s in seeds]))
        own = np.array([tev(runs[s], t) - tev(base[s], t) for s in seeds])
        gf = np.array([ev(runs[s], "gf") - ev(base[s], "gf") for s in seeds])
        others = {u: float(np.mean([tev(runs[s], u) - tev(base[s], u) for s in seeds])) for u in types if u != t}
        worst = min(others.items(), key=lambda kv: kv[1])
        se = own.std(ddof=1) / np.sqrt(len(own)) if len(own) > 1 else float("nan")
        c2.append({"type": t, "eligible_both_criteria": L["meta"]["eligible_both_criteria"], "cells": L["meta"]["cells"], "seeds": len(seeds),
                   "synapses_cut": L["meta"]["synapses"], "loom_input_share_of_exc": L["meta"]["loom_input_share_of_exc"],
                   "intact_hz": intact, "own_delta_hz": float(own.mean()), "own_delta_ci95": [float(own.mean() - 1.96 * se), float(own.mean() + 1.96 * se)],
                   "own_pct": 100 * float(own.mean()) / intact if intact >= BASE_MIN_HZ else None,
                   "gf_delta_hz": float(gf.mean()), "largest_other_type_change": {"type": worst[0], "delta_hz": worst[1]}})
    out["c2"] = c2
    out = clean(out)
    (root / "summary_stage1.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    rep = report(out, c1m)
    (root / "report_stage1.md").write_text(rep)
    print(rep)


def report(o, c1m):
    c1 = o["c1"]
    L = ["# Lesion controls, Stage 1", "", f"{o['n_records']} records. Baseline seeds {o['baseline_seeds'][0]}–{o['baseline_seeds'][-1]}. Δ = lesioned − intact, same seed, Hz/cell.", "",
         "## C1 input-matched partial GF afferent lesions (loom_both; 30 lesions per arm and dose; 3 seeds each)", "",
         f"Intact GF {f(c1['gf_intact_hz'])} Hz/cell. Full L3 (all loom input, {f(c1['L3_full_input'], 0)} syn·Hz delivered): ΔGF {f(c1['L3_full_delta_gf'])} Hz.", "",
         "| dose (syn·Hz) | % of L3 input | arm A loom: ΔGF median (IQR) | arm B other active: ΔGF median (IQR) | A − B median [95% CI lesions; seed columns] | edges A / B | largest-edge share A / B | cut sources firing A / B (Hz) | ΔDN A / B |",
         "|---|---|---|---|---|---|---|---|---|"]
    for d, r in c1["by_dose"].items():
        a, b = r["A"], r["B"]
        L.append(f"| {int(float(d)):,} | {100 * float(d) / c1['L3_full_input']:.0f}% | {f(a['median'])} ({f(a['q25'])} to {f(a['q75'])}) | {f(b['median'])} ({f(b['q25'])} to {f(b['q75'])}) | "
                 f"{f(r.get('A_minus_B_median'))} [{f(r['A_minus_B_ci95_lesions'][0])}, {f(r['A_minus_B_ci95_lesions'][1])}; {f(r['A_minus_B_ci95_seed_columns'][0])}, {f(r['A_minus_B_ci95_seed_columns'][1])}] | "
                 f"{f(a['edges_median'], 0)} / {f(b['edges_median'], 0)} | {f(a['largest_edge_share_median'], 2)} / {f(b['largest_edge_share_median'], 2)} | "
                 f"{f(a['cut_sources_drive_hz_median'])} / {f(b['cut_sources_drive_hz_median'])} | {f(a['delta_dnx_median'])} / {f(b['delta_dnx_median'])} |")
    L += ["", f"Seed-to-seed SD within a lesion (pooled): {f(c1['seed_sd_pooled_hz'], 2)} Hz. Between-lesion SD: " +
          ", ".join(f"{k} {f(v, 1)}" for k, v in c1["between_lesion_sd_hz"].items()) + " Hz.", ""]
    if c1["missing"]:
        L += [f"Lesions with missing seeds (left out): {len(c1['missing'])}", ""]
    L += ["## C2 single-type loom-input lesions (loom_both; 10 seeds)", "",
          "| type | both criteria | synapses cut | loom share of excitatory input | intact Hz | own Δ Hz (95% CI) | own % | ΔGF Hz | largest change in another type |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(o["c2"], key=lambda r: -(r["loom_input_share_of_exc"] or 0)):
        w = r["largest_other_type_change"]
        L.append(f"| {r['type']} | {'yes' if r['eligible_both_criteria'] else 'no'} | {r['synapses_cut']:,} | {f(100 * (r['loom_input_share_of_exc'] or 0), 0)}% | {f(r['intact_hz'])} | "
                 f"{f(r['own_delta_hz'])} ({f(r['own_delta_ci95'][0])} to {f(r['own_delta_ci95'][1])}) | {f(r['own_pct'])} | {f(r['gf_delta_hz'])} | {w['type']} {f(w['delta_hz'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(Path(sys.argv[1]))
