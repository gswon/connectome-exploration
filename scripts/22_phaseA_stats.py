"""Phase A statistics (.conn-agents/tasks/phaseA-plan.md v2). Reads fb_screen.mjs records under ROOT/runs and the
manifests under ROOT/manifest; writes report_phaseA.md, summary_phaseA.json and, for wave 2, the frozen selections
selection_w2.json (A1 pair candidates by the frozen rule; A2 intervention dose by the frozen rule).

    /opt/anaconda3/bin/python scripts/22_phaseA_stats.py results/lesion/phaseA
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HIT_HZ = 2.0          # A1 hit threshold (|mean GF change|, Hz/cell), frozen in the plan
rng = np.random.default_rng(7)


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


def load(root):
    recs = defaultdict(list)
    for p in sorted((root / "runs").glob("*.ndjson")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                recs[r["exp"]].append(r)
    return recs


def gf(r):
    return r["pools"]["DNp01"]["evoked_hz_per_cell"]


# ---------------------------------------------------------------- A1
def a1(recs, man):
    by = defaultdict(dict)
    for r in recs:
        by[(r["method"], r["stim"])][r["seed"]] = r
    meta = {g["id"]: g.get("meta", {}) for g in man["groups"]}
    stims = ["lplc2", "lc4", "both"]
    base = {(ctx, s): by.get((ctx, s), {}) for ctx in ("L0", "L3") for s in stims}
    rows = []
    for gid, m in meta.items():
        if not m.get("cut_type") or not gid.startswith("L0+"):
            continue
        t = m["cut_type"]
        row = {"type": t, "sign": m["sign"], "cells": m["cells"], "synapses": m["synapses"], "predicted_input": m["predicted_input"]}
        for s in stims:
            for ctx in ("L0", "L3"):
                cur, b0 = by.get((f"{ctx}+{t}", s), {}), base[(ctx, s)]
                seeds = sorted(set(cur) & set(b0))
                d = np.array([gf(cur[k]) - gf(b0[k]) for k in seeds])
                row[f"{ctx}_{s}"] = float(d.mean()) if len(d) else None
                if s == "both" and len(d):
                    row[f"{ctx}_both_sd"] = float(d.std(ddof=1)) if len(d) > 1 else None
                    e = np.array([[c["bins"][0] for c in cur[k]["cells"]["gf"]] for k in seeds]).sum(1) - np.array([[c["bins"][0] for c in b0[k]["cells"]["gf"]] for k in seeds]).sum(1)
                    row[f"{ctx}_both_early_spikes"] = float(e.mean())
                    row[f"{ctx}_both_dnp04"] = float(np.mean([cur[k]["pools"]["DNp04"]["evoked_hz_per_cell"] - b0[k]["pools"]["DNp04"]["evoked_hz_per_cell"] for k in seeds]))
        if row.get("L3_both") is not None and row.get("L0_both") is not None:
            row["enhancement"] = row["L3_both"] - row["L0_both"]
        rows.append(row)
    hits = [r for r in rows if r.get("L3_both") is not None and abs(r["L3_both"]) >= HIT_HZ]
    # frozen pair rule: 8 largest single drops; 2 highest predicted-input types with |drop| < 2 Hz; 2 inhibitory hits
    drops = sorted([r for r in hits if r["L3_both"] < 0], key=lambda r: r["L3_both"])[:8]
    chosen = {r["type"] for r in drops}
    weak = [r for r in sorted(rows, key=lambda r: -r["predicted_input"]) if r["type"] not in chosen and r.get("L3_both") is not None and abs(r["L3_both"]) < HIT_HZ][:2]
    chosen |= {r["type"] for r in weak}
    inh = [r for r in sorted(hits, key=lambda r: -abs(r["L3_both"])) if r["sign"] == "-" and r["type"] not in chosen][:2]
    selection = [{"type": r["type"], "slot": slot} for slot, grp in (("drop", drops), ("weak_high_input", weak), ("inhibitory", inh)) for r in grp]
    # operating-region map
    mp = []
    for gid, m in meta.items():
        if "map_sign" in m:
            cur, b0 = by.get((gid, "both"), {}), base[(m["context"], "both")]
            seeds = sorted(set(cur) & set(b0))
            mp.append({"context": m["context"], "sign": m["map_sign"], "scale": m["scale"], "gf_hz": float(np.mean([gf(cur[k]) for k in seeds])) if seeds else None})
    ctxbase = {f"{ctx}|{s}": float(np.mean([gf(r) for r in base[(ctx, s)].values()])) if base[(ctx, s)] else None for ctx in ("L0", "L3") for s in stims}
    return {"baseline_gf_hz": ctxbase, "n_types": len(rows), "hits": len(hits), "rows": rows, "pair_selection": selection, "map": sorted(mp, key=lambda x: (x["context"], x["sign"], x["scale"]))}


# ---------------------------------------------------------------- A2 pilot
def a2(recs):
    by = defaultdict(dict)
    for r in recs:
        by[r["stim"]][r["seed"]] = r
    def m(cond, pool):
        v = [r["pools"][pool]["evoked_hz_per_cell"] for r in by.get(cond, {}).values()]
        return float(np.mean(v)) if v else None
    rows = []
    for cue in ("blank", "sugar25", "odor100"):
        n = {p: m(f"{cue}|none", p) for p in ("MBON_all", "PAM_all", "PPL1_all", "KC_all", "MN9")}
        for iv in ("PAM", "PPL1", "PAM16", "nPAM0", "nPPL1_0"):
            for dose in (5, 20, 50):
                c = f"{cue}|{iv}|{dose}"
                if c not in by:
                    continue
                g = [r["global_nondriven_drive_spikes"] for r in by[c].values()]
                g0 = [r["global_nondriven_drive_spikes"] for r in by[f"{cue}|none"].values()]
                rows.append({"cue": cue, "iv": iv, "dose": dose, "source_hz": float(np.mean([r["sources"]["drive_hz"] for r in by[c].values()])),
                             **{f"d_{p}": (m(c, p) - n[p]) if n[p] is not None and m(c, p) is not None else None for p in n},
                             "d_global_spikes": float(np.mean(g) - np.mean(g0))})
    # frozen rule: lowest dose at which PAM drive changes MBON_all by >= 2 Hz on blank; else 50
    pam_blank = {r["dose"]: r["d_MBON_all"] for r in rows if r["cue"] == "blank" and r["iv"] == "PAM"}
    dose = next((d for d in (5, 20, 50) if pam_blank.get(d) is not None and abs(pam_blank[d]) >= 2.0), 50)
    return {"rows": rows, "chosen_dose": dose, "pam_blank_dMBON": pam_blank}


# ---------------------------------------------------------------- A3
def ridge_cv(X, y, groups, lambdas=(0.1, 1, 10, 100, 1000), k=5):
    """outer k-fold grouped by subset; inner 4-fold picks lambda; returns held-out MSE per fold"""
    ug = np.unique(groups); rng.shuffle(ug); folds = np.array_split(ug, k); err = []
    for f_ in folds:
        te = np.isin(groups, f_); tr = ~te
        Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
        ig = np.unique(gtr); rng.shuffle(ig); inner = np.array_split(ig, 4); best = (None, np.inf)
        for lam in lambdas:
            e = []
            for g_ in inner:
                v = np.isin(gtr, g_); w = fit(Xtr[~v], ytr[~v], lam); e.append(np.mean((Xtr[v] @ w[1:] + w[0] - ytr[v]) ** 2))
            if np.mean(e) < best[1]: best = (lam, np.mean(e))
        w = fit(Xtr, ytr, best[0]); err.append(float(np.mean((X[te] @ w[1:] + w[0] - y[te]) ** 2)))
    return np.array(err)


def fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    wr = w / sd
    return np.concatenate([[y.mean() - mu @ wr], wr])


def a3(recs, man, pairs_recs):
    conds = {c["id"]: c for c in man["groups"][0]["conditions"]}
    by = defaultdict(list)
    for r in recs:
        by[r["stim"]].append(r)
    def summ(rs):
        return {"gf": float(np.mean([gf(r) for r in rs])), "gf_sd_seed": float(np.std([gf(r) for r in rs], ddof=1)) if len(rs) > 1 else None,
                "in_gf": float(np.mean([sum(r["input"]["gf"]["exc"]) for r in rs])) if rs[0].get("input") else 0.0,
                "dnp04": float(np.mean([r["pools"]["DNp04"]["evoked_hz_per_cell"] for r in rs]))}
    out = {}
    for tn in ("LPLC2", "LC4"):
        fr_rows = {}
        X_id, X_in, y, grp = [], [], [], []
        pool = sorted({c for cid, c_ in conds.items() if c_["meta"].get("type") == tn and c_["meta"].get("fraction") == 1 for c in c_["drives"][0]["cells"]})
        pidx = {c: j for j, c in enumerate(pool)}
        for fr in (0.05, 0.1, 0.25, 0.5, 0.75):
            S = [summ(by[cid]) | {"id": cid, "meta": c["meta"]} for cid, c in conds.items() if c["meta"].get("type") == tn and c["meta"].get("fraction") == fr and "pair" not in c["meta"] and by.get(cid)]
            if not S:
                continue
            g = np.array([s["gf"] for s in S]); sd_seed = np.sqrt(np.mean([s["gf_sd_seed"] ** 2 for s in S if s["gf_sd_seed"] is not None]))
            inp = np.array([s["in_gf"] for s in S])
            r_in = float(np.corrcoef(inp, g)[0, 1]) if g.std() > 0 and inp.std() > 0 else None
            fr_rows[str(fr)] = {"n_subsets": len(S), "gf_mean": float(g.mean()), "gf_between_sd": float(g.std(ddof=1)), "gf_seed_sd": float(sd_seed),
                                "frac_firing": float(np.mean(g > 1)), "r_gf_vs_measured_input": r_in, "input_mean": float(inp.mean())}
            for s in S:
                cells = conds[s["id"]]["drives"][0]["cells"]; v = np.zeros(len(pool)); v[[pidx[c] for c in cells]] = 1
                X_id.append(v); X_in.append([s["in_gf"], s["in_gf"] ** 2, fr, s["meta"]["left"]]); y.append(s["gf"]); grp.append(len(grp))
        X_in, X_id, y, grp = np.array(X_in), np.array(X_id), np.array(y), np.array(grp)
        e_in = ridge_cv(X_in, y, grp); e_full = ridge_cv(np.hstack([X_in, X_id]), y, grp)
        imp = e_in - e_full
        # matched pairs: same direct predicted input & side split, different cells
        def pairdiff(rows_by):
            d = []
            for pid in sorted({c["meta"]["pair"] for c in conds.values() if c["meta"].get("type") == tn and "pair" in c["meta"]}):
                a, b = rows_by.get(f"{pid}.a"), rows_by.get(f"{pid}.b")
                if a and b:
                    d.append(np.mean([gf(r) for r in a]) - np.mean([gf(r) for r in b]))
            return np.array(d)
        pb = defaultdict(list)
        for r in pairs_recs:
            pb[r["stim"]].append(r)
        d1, d2 = pairdiff(by), pairdiff(pb)
        out[tn] = {"by_fraction": fr_rows, "cv_mse_input_only": float(e_in.mean()), "cv_mse_input_plus_identity": float(e_full.mean()),
                   "cv_improvement": float(imp.mean()), "cv_improvement_sd": float(imp.std(ddof=1)), "var_y": float(y.var()),
                   "pairs": {"n": len(d1), "abs_diff_mean_discovery": float(np.abs(d1).mean()) if len(d1) else None,
                             "abs_diff_mean_fresh": float(np.abs(d2).mean()) if len(d2) else None,
                             "sign_agreement": float(np.mean(np.sign(d1) == np.sign(d2))) if len(d1) and len(d1) == len(d2) else None,
                             "corr_discovery_fresh": float(np.corrcoef(d1, d2)[0, 1]) if len(d1) > 2 and len(d1) == len(d2) and d1.std() > 0 and d2.std() > 0 else None}}
    return out


def report(o):
    L = ["# Phase A wave 1", ""]
    x = o["a1"]
    L += ["## A1 GF final-afferent screen", "", "Baseline GF (Hz/cell): " + ", ".join(f"{k} {f(v)}" for k, v in x["baseline_gf_hz"].items()), "",
          f"{x['n_types']} non-loom input types screened; {x['hits']} hits (|ΔGF| ≥ {HIT_HZ} Hz in the L3 context, loom_both).", "",
          "| type | sign | cells | synapses | ΔGF L0 | ΔGF L3 | enhancement (L3 − L0) | ΔGF L3 lplc2 / lc4 | ΔDNp04 L3 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(x["rows"], key=lambda r: (r.get("L3_both") or 0))[:15] + sorted(x["rows"], key=lambda r: -(r.get("L3_both") or 0))[:5]:
        L.append(f"| {r['type']} | {r['sign']} | {r['cells']} | {r['synapses']} | {f(r.get('L0_both'))} | {f(r.get('L3_both'))} | {f(r.get('enhancement'))} | {f(r.get('L3_lplc2'))} / {f(r.get('L3_lc4'))} | {f(r.get('L3_both_dnp04'))} |")
    L += ["", "Pair selection (frozen rule): " + ", ".join(f"{s['type']} ({s['slot']})" for s in x["pair_selection"]), "", "Operating-region map (GF Hz, loom_both):", ""]
    for ctx in ("L0", "L3"):
        for sg in ("exc", "inh"):
            L.append(f"- {ctx} {sg}: " + ", ".join(f"×{m['scale']} → {f(m['gf_hz'])}" for m in x["map"] if m["context"] == ctx and m["sign"] == sg))
    y = o["a2"]
    L += ["", "## A2 dopamine dose pilot (background none)", "", f"Chosen dose (frozen rule: lowest dose where PAM drive moves MBON_all ≥ 2 Hz on blank): **{y['chosen_dose']} Hz**", "",
          "| cue | intervention | dose | source Hz | ΔMBON_all | ΔPAM_all | ΔPPL1_all | ΔKC_all | ΔMN9 | Δ non-driven spikes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in y["rows"]:
        L.append(f"| {r['cue']} | {r['iv']} | {r['dose']} | {f(r['source_hz'])} | {f(r['d_MBON_all'], 2)} | {f(r['d_PAM_all'], 2)} | {f(r['d_PPL1_all'], 2)} | {f(r['d_KC_all'], 2)} | {f(r['d_MN9'], 2)} | {f(r['d_global_spikes'], 0)} |")
    L += ["", "## A3 sparse loom patterns (native)", ""]
    for tn, z in o["a3"].items():
        L += [f"### {tn}", "", "| fraction | subsets | GF Hz mean | between-subset SD | seed SD | share firing | r(GF, measured input) |", "|---|---|---|---|---|---|---|"]
        for fr, r in z["by_fraction"].items():
            L.append(f"| {fr} | {r['n_subsets']} | {f(r['gf_mean'])} | {f(r['gf_between_sd'], 2)} | {f(r['gf_seed_sd'], 2)} | {f(100 * r['frac_firing'], 0)}% | {f(r['r_gf_vs_measured_input'], 3)} |")
        p = z["pairs"]
        L += ["", f"Held-out MSE: input-only {f(z['cv_mse_input_only'], 2)}, input + cell identity {f(z['cv_mse_input_plus_identity'], 2)} "
              f"(improvement {f(z['cv_improvement'], 2)} ± {f(z['cv_improvement_sd'], 2)} over folds; variance of GF across subsets {f(z['var_y'], 1)}).",
              f"Matched pairs ({p['n']}): mean |ΔGF| discovery {f(p['abs_diff_mean_discovery'], 2)} Hz, fresh seeds {f(p['abs_diff_mean_fresh'], 2)} Hz; "
              f"sign agreement {f(p['sign_agreement'], 2)}, correlation {f(p['corr_discovery_fresh'], 2)}.", ""]
    return "\n".join(L) + "\n"


def main(root: Path):
    recs = load(root)
    man = {n: json.loads((root / "manifest" / f).read_text()) for n, f in (("A1", "a1.json"), ("A3", "a3.json"))}
    o = {"a1": a1(recs["A1"], man["A1"]), "a2": a2(recs["A2pilot"]), "a3": a3(recs["A3"], man["A3"], recs["A3pairs"]),
         "records": {k: len(v) for k, v in recs.items()}}
    o = clean(o)
    (root / "summary_phaseA.json").write_text(json.dumps(o, indent=1, allow_nan=False) + "\n")
    (root / "selection_w2.json").write_text(json.dumps({"a1_pairs": o["a1"]["pair_selection"], "a2_dose": o["a2"]["chosen_dose"]}, indent=1) + "\n")
    rep = report(o)
    (root / "report_phaseA.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
