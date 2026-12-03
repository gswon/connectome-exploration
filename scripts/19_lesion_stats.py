"""Lesion statistics (.conn-agents/tasks/lesion-pilot-plan.md, lesion-hpc-plan.md).

Reads every NDJSON record of site/scripts/lesion/fb_lesion.mjs under the given files or folders and writes
summary.json + report.md into --outdir. Revised after the independent review in
.conn-agents/reports/conn-codex-lesion.md (findings 2-8):

- Primary effect = paired change in evoked rate (Hz/cell, drive minus rest), lesioned minus intact, same graph,
  stimulus and seed. Percent change and residual fraction only when the intact mean is at least BASE_MIN_HZ
  (fixed here, before looking at the HPC results); otherwise null.
- Duplicates (sharded L0 baselines) collapse only when their payloads agree; a conflict is an error.
- X1 latency: per cell, paired only over cells that spike in both runs; responder counts reported separately.
- X2: native graph 0 and one stimulus (loom_both) only. Each random lesion's change is compared with the
  targeted lesion's change AT THE SAME SEED (seed-matched contrast). The tail fraction is an empirical
  reference-distribution quantity, not an exact permutation p-value (random and targeted lesions are not
  exchangeable: different candidate pools).
- X3: fixed common seed panel X3_SEEDS for every graph (native included); absolute changes, graph-relative
  percents (when valid) and native-referenced percents; ranks over valid draws only, with their count.

    /opt/anaconda3/bin/python scripts/19_lesion_stats.py results/lesion/hpc --outdir results/lesion/hpc
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

TARGETED = ["L0", "L1", "L2", "L3", "L4", "L5"]
METHOD_ORDER = ["native", "variability", "strength6", "motif", "typepair", "strength", "histogram", "global", "rewire2", "rewirerecip2"]
BASE_MIN_HZ = 10.0           # percent/residual reported only when the intact evoked rate is at least this (Hz/cell)
X3_SEEDS = (1101, 1102, 1103)
X2_STIM = "loom_both"
DN_TYPES = ("DNp02", "DNp04", "DNp11")


def clean(x):
    """JSON-safe: NaN/inf -> None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def mean_ci(x):
    x = np.asarray(x, float)
    n_all = len(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "n_undefined": n_all, "mean": None, "sd": None, "ci95": None}
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    h = float(stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x))) if len(x) > 1 else None
    return {"n": int(len(x)), "n_undefined": n_all - int(len(x)), "mean": m, "sd": sd, "ci95": [m - h, m + h] if h is not None else None}


def ev(r, key):
    return r[key]["evoked_hz_per_cell"]


def rel(delta, base):
    """percent change only for a valid positive baseline"""
    return 100.0 * delta / base if base is not None and base >= BASE_MIN_HZ else None


FP_KEYS = ("n_edges", "n_synapses", "panel_sha", "graph_src")
OBS_KEYS = ("gf", "dnx", "ttm_dlm")


def load(paths):
    recs, seen, conflicts, files = [], {}, [], []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.ndjson")) if p.is_dir() else [p]
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r.setdefault("method", "native")
            r.setdefault("graph_index", 0)
            r["_file"] = str(f)
            key = (r["method"], r["graph_index"], r["lesion"], r["stim"], r["seed"])
            if key in seen:
                a = seen[key]
                same = all(a.get(k) == r.get(k) for k in FP_KEYS if k in a and k in r) and all(a[k]["drive_spikes"] == r[k]["drive_spikes"] and a[k]["rest_spikes"] == r[k]["rest_spikes"] for k in OBS_KEYS)
                if not same:
                    conflicts.append({"key": list(key), "files": [a["_file"], r["_file"]]})
                continue
            seen[key] = r
            recs.append(r)
    if conflicts:
        raise SystemExit(f"conflicting duplicate records (protocol or graph differs): {conflicts[:5]} ... {len(conflicts)} total")
    return recs, [str(f) for f in files]


def index(recs):
    by = defaultdict(dict)  # (method, gi, lesion, stim) -> seed -> rec
    for r in recs:
        by[(r["method"], r["graph_index"], r["lesion"], r["stim"])][r["seed"]] = r
    return by


def latency_pairs(a, b, key):
    """per-cell first-spike latency, paired over cells that spike in both runs; plus responder counts"""
    la, lb = a["latency_ms"][key], b["latency_ms"][key]
    pairs = [(x, y) for x, y in zip(la, lb) if x is not None and y is not None]
    return {"shift": float(np.mean([y - x for x, y in pairs])) if pairs else np.nan,
            "intact_ms": float(np.mean([x for x, _ in pairs])) if pairs else np.nan,
            "responders_intact": sum(x is not None for x in la), "responders_lesioned": sum(y is not None for y in lb), "cells": len(la)}


# ---------------------------------------------------------------- X1
def x1(by, stims):
    out = {}
    for les in TARGETED:
        for stim in stims:
            nat, cur = by.get(("native", 0, "L0", stim), {}), by.get(("native", 0, les, stim), {})
            seeds = sorted(set(nat) & set(cur))
            if not seeds:
                continue
            first = cur[seeds[0]]
            row = {"seeds": len(seeds), "seed_list": seeds, "n_synapses": first["n_synapses"], "n_edges": first["n_edges"], "what": first["what"]}
            readouts = {"gf": lambda r: ev(r, "gf"), "dnx": lambda r: ev(r, "dnx"), "ttm_dlm": lambda r: ev(r, "ttm_dlm")}
            readouts.update({t: (lambda r, t=t: r["dnx_by_type"][t]["evoked_hz_per_cell"]) for t in DN_TYPES})
            for k, fn in readouts.items():
                a = np.array([fn(nat[s]) for s in seeds], float)
                b = np.array([fn(cur[s]) for s in seeds], float)
                d = b - a
                base = float(a.mean())
                row[k] = {"intact_hz": mean_ci(a), "lesioned_hz": mean_ci(b), "delta_hz": mean_ci(d),
                          "paired_dz": float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else None,
                          "pct_change": rel(float(d.mean()), base),
                          "residual_fraction": float(b.mean() / base) if base >= BASE_MIN_HZ else None,
                          "drive_rest_spikes": {"intact": [float(np.mean([nat[s][k]["rest_spikes"] for s in seeds])), float(np.mean([nat[s][k]["drive_spikes"] for s in seeds]))],
                                                "lesioned": [float(np.mean([cur[s][k]["rest_spikes"] for s in seeds])), float(np.mean([cur[s][k]["drive_spikes"] for s in seeds]))]}
                          if k in OBS_KEYS else None}
            for k in ("gf", "dnx"):
                lp = [latency_pairs(nat[s], cur[s], k) for s in seeds]
                row[f"latency_{k}"] = {"intact_ms": mean_ci([p["intact_ms"] for p in lp]), "shift_ms": mean_ci([p["shift"] for p in lp]),
                                       "responders_intact": float(np.mean([p["responders_intact"] for p in lp])),
                                       "responders_lesioned": float(np.mean([p["responders_lesioned"] for p in lp])), "cells": lp[0]["cells"]}
            row["spread_moved"] = mean_ci([cur[s]["spread"]["moved"] for s in seeds])
            out[f"{les}|{stim}"] = row
    return out


# ---------------------------------------------------------------- X2
def x2(recs, by):
    out = {}
    base = by.get(("native", 0, "L0", X2_STIM), {})
    for fam, targ, key, other in (("R3", "L3", "gf", "dnx"), ("R4", "L4", "dnx", "gf")):
        rand = [r for r in recs if r["method"] == "native" and r["graph_index"] == 0 and r.get("family") == fam]
        bad = [r for r in rand if r["stim"] != X2_STIM]
        if bad:
            raise SystemExit(f"{fam}: random records with stimulus other than {X2_STIM}: {len(bad)}")
        if not rand:
            continue
        tgt = by.get(("native", 0, targ, X2_STIM), {})
        d_rand, d_targ_same_seed, d_other, syn, edges, skipped = [], [], [], [], [], 0
        for r in rand:
            s = r["seed"]
            if s not in base or s not in tgt:
                skipped += 1
                continue
            b0 = base[s]
            d_rand.append(ev(r, key) - ev(b0, key))
            d_targ_same_seed.append(ev(tgt[s], key) - ev(b0, key))
            d_other.append(ev(r, other) - ev(b0, other))
            syn.append(r["n_synapses"]); edges.append(r["n_edges"])
        d_rand, d_t, d_other = map(np.array, (d_rand, d_targ_same_seed, d_other))
        B = len(d_rand)
        as_deep = int((d_rand <= d_t).sum())           # random lesion removed at least as much as the targeted one, same seed
        nat_mean = float(np.mean([ev(base[s], key) for s in base]))
        q = np.percentile(d_rand, [0, 0.1, 1, 5, 50, 95, 99, 99.9, 100]) if B else [np.nan] * 9
        tsyn = next(iter(tgt.values()))["n_synapses"] if tgt else None
        out[fam] = {"matched_to": targ, "readout": key, "stim": X2_STIM, "B": B, "skipped_no_baseline_or_target_seed": skipped,
                    "intact_mean_hz": nat_mean,
                    "targeted_delta_hz_same_seeds": mean_ci(d_t), "targeted_pct": rel(float(d_t.mean()), nat_mean),
                    "random_delta_hz": mean_ci(d_rand), "random_pct_median": rel(float(np.median(d_rand)), nat_mean),
                    "random_quantiles_hz": dict(zip(["min", "q0.1", "q1", "q5", "median", "q95", "q99", "q99.9", "max"], map(float, q))),
                    "as_deep_or_deeper": as_deep, "tail_fraction": (1 + as_deep) / (B + 1),
                    "tail_note": "empirical reference-distribution tail, seed-matched; not an exact permutation p (pools differ from the targeted set)",
                    "random_effect_on_other_pathway_hz": mean_ci(d_other),
                    "cut": {"target_synapses": tsyn, "synapses_min": int(min(syn)), "synapses_max": int(max(syn)),
                            "overshoot_pct_max": 100 * (max(syn) - tsyn) / tsyn if tsyn else None,
                            "edges_min": int(min(edges)), "edges_max": int(max(edges)),
                            "targeted_edges": next(iter(tgt.values()))["n_edges"] if tgt else None},
                    "hist_hz": np.histogram(d_rand, bins=40)[0].tolist(), "hist_edges_hz": np.histogram(d_rand, bins=40)[1].round(3).tolist()}
    return out


# ---------------------------------------------------------------- X3
def x3(by, stims):
    graphs = sorted({(m, gi) for (m, gi, les, _s) in by if les == "L3"}, key=lambda g: (METHOD_ORDER.index(g[0]) if g[0] in METHOD_ORDER else 99, g[1]))
    per, incomplete = {}, []
    nat_ref = {}
    for stim in stims:
        l0 = by.get(("native", 0, "L0", stim), {})
        if all(s in l0 for s in X3_SEEDS):
            nat_ref[stim] = {k: float(np.mean([ev(l0[s], k) for s in X3_SEEDS])) for k in ("gf", "dnx")}
    for m, gi in graphs:
        row = {}
        for stim in stims:
            l0, l3, l4 = (by.get((m, gi, L, stim), {}) for L in ("L0", "L3", "L4"))
            if not all(s in d for s in X3_SEEDS for d in (l0, l3, l4)):
                incomplete.append(f"{m}.{gi}|{stim}")
                continue
            mean = lambda d, k: float(np.mean([ev(d[s], k) for s in X3_SEEDS]))
            g0, d0 = mean(l0, "gf"), mean(l0, "dnx")
            dG3, dD3, dG4, dD4 = mean(l3, "gf") - g0, mean(l3, "dnx") - d0, mean(l4, "gf") - g0, mean(l4, "dnx") - d0
            valid = g0 >= BASE_MIN_HZ and d0 >= BASE_MIN_HZ
            p = lambda dlt, b: rel(dlt, b) if valid else None
            g3, dd3, g4, d4 = p(dG3, g0), p(dD3, d0), p(dG4, g0), p(dD4, d0)
            ref = nat_ref.get(stim)
            row[stim] = {"gf_intact_hz": g0, "dnx_intact_hz": d0, "valid_baseline": valid,
                         "dGF_L3_hz": dG3, "dDN_L3_hz": dD3, "dGF_L4_hz": dG4, "dDN_L4_hz": dD4,
                         "L3_gf_pct": g3, "L3_dnx_pct": dd3, "L4_gf_pct": g4, "L4_dnx_pct": d4,
                         "interaction_rel": ((g3 - dd3) - (g4 - d4)) if valid else None,
                         "interaction_nativeref": (100 * (dG3 - dG4) / ref["gf"] - 100 * (dD3 - dD4) / ref["dnx"]) if ref else None,
                         "crossover": bool(g3 < dd3 and d4 < g4) if valid else None,
                         "L3_synapses": l3[X3_SEEDS[0]]["n_synapses"], "L4_synapses": l4[X3_SEEDS[0]]["n_synapses"],
                         "L3_edges": l3[X3_SEEDS[0]]["n_edges"], "L4_edges": l4[X3_SEEDS[0]]["n_edges"]}
        per[f"{m}.{gi}"] = row
    summary = {}
    for stim in stims:
        nat = per.get("native.0", {}).get(stim)
        for m in METHOD_ORDER[1:]:
            rows = [v[stim] for k, v in per.items() if k.rsplit(".", 1)[0] == m and stim in v]
            if not rows:
                continue
            valid = [r for r in rows if r["valid_baseline"]]
            s = {"draws": len(rows), "valid_draws": len(valid), "crossover_kept": int(sum(bool(r["crossover"]) for r in valid))}
            for k in ("gf_intact_hz", "dnx_intact_hz", "dGF_L3_hz", "dDN_L3_hz", "dGF_L4_hz", "dDN_L4_hz", "L3_gf_pct", "L4_dnx_pct", "L3_dnx_pct", "L4_gf_pct",
                      "interaction_rel", "interaction_nativeref", "L3_synapses", "L4_synapses"):
                v = np.array([r[k] for r in rows if r[k] is not None], float)
                s[k] = {"median": float(np.median(v)) if len(v) else None, "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None,
                        "native": nat[k] if nat else None, "n": int(len(v))}
            for k in ("interaction_rel", "interaction_nativeref"):   # stronger dissociation = more negative; rank over valid draws only
                v = np.array([r[k] for r in rows if r[k] is not None], float)
                if nat and nat[k] is not None and len(v):
                    s[f"rank_{k}"] = {"n_valid": int(len(v)), "draws_as_strong": int((v <= nat[k]).sum()), "tail": (1 + int((v <= nat[k]).sum())) / (len(v) + 1)}
            summary[f"{m}|{stim}"] = s
    return {"seeds": list(X3_SEEDS), "native_reference_hz": nat_ref, "incomplete": incomplete, "per_graph": per, "by_method": summary}


# ---------------------------------------------------------------- report
def f(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def report(o):
    L = ["# Lesion study: statistics", "", f"{o['n_records']} records from {len(o['files'])} files. Effects are paired changes in evoked rate (Hz/cell, drive minus rest); "
         f"percents only when the intact rate is ≥ {BASE_MIN_HZ:g} Hz/cell.", ""]
    if o["x1"]:
        L += ["## X1 targeted lesions on native", ""]
        for stim in o["stims"]:
            L += [f"### {stim}", "",
                  "| lesion | synapses cut | GF Δ Hz (95% CI) | GF % | GF latency shift ms (cells) | DN Δ Hz (95% CI) | DN % | DNp02 / DNp04 / DNp11 Δ Hz | DN latency shift ms (responders) | TTM/DLM Δ Hz | neurons moved >5 Hz |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for k, r in o["x1"].items():
                les, s = k.split("|")
                if s != stim:
                    continue
                g, d, t = r["gf"], r["dnx"], r["ttm_dlm"]
                ci = lambda x: f"{f(x['delta_hz']['mean'])} ({f(x['delta_hz']['ci95'][0]) if x['delta_hz']['ci95'] else '—'} to {f(x['delta_hz']['ci95'][1]) if x['delta_hz']['ci95'] else '—'})"
                lg, ld = r["latency_gf"], r["latency_dnx"]
                L.append(f"| {les} | {r['n_synapses']} | {ci(g)} | {f(g['pct_change'])} | {f(lg['shift_ms']['mean'])} ({f(lg['responders_lesioned'],1)}/{lg['cells']}) | {ci(d)} | {f(d['pct_change'])} | "
                         f"{f(r['DNp02']['delta_hz']['mean'])} / {f(r['DNp04']['delta_hz']['mean'])} / {f(r['DNp11']['delta_hz']['mean'])} | "
                         f"{f(ld['shift_ms']['mean'])} ({f(ld['responders_intact'],1)}→{f(ld['responders_lesioned'],1)}/{ld['cells']}) | {f(t['delta_hz']['mean'])} | {f(r['spread_moved']['mean'], 0)} |")
            L += ["", "Intact rates (Hz/cell): " + ", ".join(f"{k} {f(o['x1'][f'L0|{stim}'][k]['intact_hz']['mean'])}" for k in ("gf", "dnx", "DNp02", "DNp04", "DNp11", "ttm_dlm")) if f"L0|{stim}" in o["x1"] else "", ""]
    if o["x2"]:
        L += ["## X2 targeted vs random matched lesions (native, loom_both, seed-matched)", "",
              "| family | readout | targeted Δ Hz (%) | random Δ Hz median (1st–99th pct) | random min Δ | random as deep or deeper | tail fraction | random effect on other pathway Δ Hz | cut: synapses (edges) target vs random |",
              "|---|---|---|---|---|---|---|---|---|"]
        for fam, r in o["x2"].items():
            q, c = r["random_quantiles_hz"], r["cut"]
            L.append(f"| {fam} (B = {r['B']}, matched to {r['matched_to']}) | {r['readout']} | {f(r['targeted_delta_hz_same_seeds']['mean'])} ({f(r['targeted_pct'])}%) | "
                     f"{f(q['median'])} ({f(q['q1'])} to {f(q['q99'])}) | {f(q['min'])} | {r['as_deep_or_deeper']} of {r['B']} | {f(r['tail_fraction'], 5)} | "
                     f"{f(r['random_effect_on_other_pathway_hz']['mean'])} | {c['target_synapses']} ({c['targeted_edges']}) vs {c['synapses_min']}–{c['synapses_max']} ({c['edges_min']}–{c['edges_max']}) |")
        L += ["", "Tail fraction = (1 + random lesions with a change at least as negative as the targeted lesion's at the same seed) / (B + 1). "
              "It is an empirical tail of a reference distribution, not an exact permutation p-value: the random pools exclude the targeted edges by construction.", ""]
    x = o["x3"]
    if x and x["by_method"]:
        L += [f"## X3 randomization: the L3/L4 double dissociation on shuffled brains (19 draws per method, seeds {', '.join(map(str, x['seeds']))})", ""]
        if x["incomplete"]:
            L += [f"Incomplete graph×stimulus cells (left out): {len(x['incomplete'])}", ""]
        for stim in o["stims"]:
            nat = x["per_graph"].get("native.0", {}).get(stim)
            if not nat:
                continue
            L += [f"### {stim}", "",
                  f"Native: GF {f(nat['gf_intact_hz'])} Hz, DN {f(nat['dnx_intact_hz'])} Hz; L3 → GF {f(nat['dGF_L3_hz'])} Hz ({f(nat['L3_gf_pct'])}%), DN {f(nat['dDN_L3_hz'])} Hz; "
                  f"L4 → DN {f(nat['dDN_L4_hz'])} Hz ({f(nat['L4_dnx_pct'])}%), GF {f(nat['dGF_L4_hz'])} Hz; crossover {nat['crossover']}.", "",
                  "| method | valid draws | crossover kept | GF intact Hz median (min–max) | DN intact Hz median (min–max) | L3: ΔGF Hz median | L3: GF % median (min–max) | L4: ΔDN Hz median | L4: DN % median (min–max) | interaction (native-ref) median; native rank tail |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for k, s in x["by_method"].items():
                m, st = k.split("|")
                if st != stim:
                    continue
                rk = s.get("rank_interaction_nativeref")
                L.append(f"| {m} | {s['valid_draws']} of {s['draws']} | {s['crossover_kept']} | {f(s['gf_intact_hz']['median'])} ({f(s['gf_intact_hz']['min'])}–{f(s['gf_intact_hz']['max'])}) | "
                         f"{f(s['dnx_intact_hz']['median'])} ({f(s['dnx_intact_hz']['min'])}–{f(s['dnx_intact_hz']['max'])}) | {f(s['dGF_L3_hz']['median'])} | "
                         f"{f(s['L3_gf_pct']['median'])} ({f(s['L3_gf_pct']['min'])}–{f(s['L3_gf_pct']['max'])}) | {f(s['dDN_L4_hz']['median'])} | "
                         f"{f(s['L4_dnx_pct']['median'])} ({f(s['L4_dnx_pct']['min'])}–{f(s['L4_dnx_pct']['max'])}) | {f(s['interaction_nativeref']['median'])}; "
                         f"{(str(rk['draws_as_strong']) + ' of ' + str(rk['n_valid']) + ', ' + f(rk['tail'], 2)) if rk else '—'} |")
            L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    recs, files = load(a.paths)
    by = index(recs)
    stims = sorted({r["stim"] for r in recs})
    o = {"files": files, "n_records": len(recs), "stims": stims, "base_min_hz": BASE_MIN_HZ}
    o["x1"] = x1(by, stims)
    o["x2"] = x2(recs, by)
    o["x3"] = x3(by, stims)
    o = clean(o)
    od = Path(a.outdir) if a.outdir else Path(a.paths[0]) if Path(a.paths[0]).is_dir() else Path(a.paths[0]).parent
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(o, indent=1, allow_nan=False) + "\n")
    (od / "report.md").write_text(report(o))
    print(report(o))


if __name__ == "__main__":
    main()
