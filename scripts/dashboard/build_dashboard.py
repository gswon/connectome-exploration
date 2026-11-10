#!/usr/bin/env python3
"""Build a static performance dashboard for the connectome null-ladder experiments.

Reads
  results/autoresearch/runs.jsonl      (any schema: records are flattened, fields auto-detected)
  results/E13_equiv/runs.csv           (run_id,null_type,graph_id,seed,circuit,scenario,metric,region,value,...)
  results/E13_equiv/graphs.csv         (graph_id,null_type,circuit,jaccard_to_native,eff_edges,E_mass,I_mass,
                                        spectral_radius,sweeps,plateau_flag)
  analysis/delta.json                  (optional equivalence margins, see --delta)
and writes one self-contained dashboard/index.html (inline CSS/JS, no server, no build step).

The page always carries the E01-E11 results transcribed from the Nov 10 progress report ("report"
panels). Live data from runs.jsonl and the E13 CSVs is analysed here and rendered in the "live"
panels; anything without data is drawn as a labelled placeholder, never with invented numbers.

E13 statistics (per circuit x scenario x metric x region x null_type), following the E13 test plan:
  graph means  g_j = mean over seeds of graph j;  native mean y0 over native seeds
  Delta = mean(g) - y0,  SE = sqrt(s_G^2/m + s_0^2/n0),  Welch-Satterthwaite df
  superiority: two-sided Welch t;  TOST: p = max(P(T > t_L), P(T < t_U)), t_L=(D+d)/SE, t_U=(D-d)/SE
  equivalent  <=> 90% CI inside (-d, +d);  non-inferiority (native-referenced metrics) <=> lower 90% bound > -d
  delta*  = max(|L90|, |U90|) (smallest margin that would declare equivalence)
  Crawford-Howell t = (y0 - mean(g)) / (s_G sqrt((m+1)/m)), df = m-1
  Monte Carlo rank p = min(1, 2 min(#{g<=y0}+1, #{g>=y0}+1)/(m+1))
  pilot SDs: between-graph SD of graph means, pooled within-graph (seed) SD, ICC
  residual-similarity check: Pearson r(graph mean, jaccard_to_native)

Usage
  python scripts/dashboard/build_dashboard.py                      # from repo root
  python scripts/dashboard/build_dashboard.py --delta analysis/delta.json --out dashboard/index.html
  python scripts/dashboard/build_dashboard.py --fragment --out preview.html   # no <html> wrapper

Only the standard library is required; pandas is not needed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import statistics as st
import subprocess
import sys
from collections import defaultdict

# ---------------------------------------------------------------------------
# Report baseline: numbers transcribed verbatim from the Nov 10 progress report (E01-E10)
# and the E11 summary. Edit here if a number is corrected upstream; never fill gaps.
# ---------------------------------------------------------------------------
REPORT = {
    "source": "Fly connectome autoresearch progress report, 10 Nov 2026 (E01-E10) and E11 summary",
    "ceiling": {"motor": 0.964, "MB": 0.989},
    "e01": {
        "regions": ["motor", "MB", "KC", "DN", "all internal"],
        "rows": [
            {"cond": "real", "vals": [0.964, 0.989, 0.989, 0.935, 0.964], "kc_frac": 0.328},
            {"cond": "gentle", "vals": [0.846, 0.750, 0.753, 0.772, 0.868], "kc_frac": 0.091},
            {"cond": "strength_matched", "vals": [0.841, 0.803, 0.802, 0.717, 0.846], "kc_frac": 0.486},
            {"cond": "strength6", "vals": [0.878, 0.928, 0.924, 0.853, 0.926], "kc_frac": 0.304},
        ],
    },
    "e02": {
        "regions": ["motor", "MB", "DAN", "DN", "CX", "all internal"],
        "rows": [
            {"cond": "a", "vals": [0.697, 0.565, 0.501, 0.564, 0.599, 0.497], "moved": 99.96, "frac_active": 0.699},
            {"cond": "b", "vals": [0.689, 0.677, 0.705, 0.615, 0.598, 0.712], "moved": 99.9, "frac_active": 0.285},
            {"cond": "c", "vals": [0.910, 0.842, 0.855, 0.873, 0.906, 0.897], "moved": 71, "frac_active": 0.314},
            {"cond": "d", "vals": [0.931, 0.870, 0.937, 0.901, 0.945, 0.935], "moved": 24, "frac_active": 0.318},
            {"cond": "real", "vals": [0.964, 0.989, 0.993, 0.935, 0.969, 0.964], "moved": 0, "frac_active": 0.331},
        ],
    },
    # accuracy vs % edges moved; (b)@71/24 and (c)@24 from E04/E05, (b)@99.9 (c)@71 (d)@24 (a) from E02
    "dose": {
        "regions": ["motor", "MB", "DN", "CX", "all internal"],
        "series": {
            "b": [[24, [0.791, 0.756, 0.722, 0.712, 0.839]], [71, [0.731, 0.672, 0.640, 0.615, 0.750]],
                  [99.9, [0.689, 0.677, 0.615, 0.598, 0.712]]],
            "c": [[24, [0.941, 0.924, 0.918, 0.941, 0.937]], [71, [0.910, 0.842, 0.873, 0.906, 0.897]]],
            "d": [[24, [0.931, 0.870, 0.901, 0.945, 0.935]]],
            "a": [[99.96, [0.697, 0.565, 0.564, 0.599, 0.497]]],
        },
        "real": [0.964, 0.989, 0.935, 0.969, 0.964],
    },
    "e03": [  # MB neuron-level acc (E01/E02/E04), MB type_acc, identity loss, per-type r, motor type_acc
        {"cond": "real", "acc": 0.989, "type_acc": 0.996, "id_loss": 0.007, "r": 0.998, "motor_type": 0.969},
        {"cond": "gentle", "acc": 0.750, "type_acc": 0.763, "id_loss": 0.013, "r": 0.788, "motor_type": 0.877},
        {"cond": "strength_matched", "acc": 0.803, "type_acc": 0.842, "id_loss": 0.039, "r": 0.774, "motor_type": 0.870},
        {"cond": "b", "acc": 0.677, "type_acc": 0.742, "id_loss": 0.065, "r": 0.153, "motor_type": 0.728},
        {"cond": "c", "acc": 0.842, "type_acc": 0.983, "id_loss": 0.142, "r": 0.983, "motor_type": 0.932},
        {"cond": "d", "acc": 0.870, "type_acc": 0.988, "id_loss": 0.117, "r": 0.991, "motor_type": 0.937},
    ],
    "e06": {  # threat scene vs odour scene, same conditions
        "regions": ["motor", "MB", "DN", "CX", "all internal"],
        "threat": {
            "real": [0.968, 0.989, 0.942, 0.966, 0.965],
            "gentle": [0.853, 0.748, 0.767, 0.817, 0.866],
            "strength_matched": [0.840, 0.803, 0.719, 0.795, 0.844],
            "b": [0.803, 0.755, 0.720, 0.710, 0.837],
            "c": [0.940, 0.925, 0.916, 0.939, 0.937],
        },
        "odour": {  # None = not reported for that region in the odour runs
            "real": [0.964, 0.989, 0.935, 0.969, 0.964],
            "gentle": [0.846, 0.750, 0.772, None, 0.868],
            "strength_matched": [0.841, 0.803, 0.717, None, 0.846],
            "b": [0.791, 0.756, 0.722, 0.712, 0.839],
            "c": [0.941, 0.924, 0.918, 0.941, 0.937],
        },
        "behaviour": {
            "real": "walk, turn, PER mix", "gentle": "no PER, more backward walking",
            "strength_matched": "stuck turning right or standing",
            "b": "degenerate (backward walking on 2 of 3 seeds)", "c": "real-like, including PER",
        },
        "labels": {"b": "(b) 24%", "c": "(c) 24%"},
    },
    "e08": {
        "regions": ["VPN", "DN", "motor", "CX", "all internal"],
        "real_mean": [0.089, -0.035, -0.059, -0.352, -0.055],
        "real_sd": [0.272, 0.298, 0.146, 0.245, 0.270],
        "gentle": [-0.052, -0.053, -0.036, 0.034, -0.065],
        "c": [0.098, 0.027, 0.185, -0.063, 0.096],
        "c_sd": [None, None, 0.123, None, None],
    },
    "e09": {
        "sweeps": [1, 4, 16, 64],
        "b": [0.076, 0.0020, None, None],
        "c": [0.372, 0.234, 0.218, None],
        "d": [0.915, 0.789, 0.641, 0.543],
        "notes": {"b": "plateau by 4 sweeps (mixed)", "c": "plateau about 0.218 (4 sweeps slightly under-mixed)",
                  "d": "no plateau at 64 sweeps (never mixes)"},
        "subcircuit": "MB_R (c) plateaus at Jaccard 0.33, spectrum unchanged (SW2 = 0.025 of circular-law radius); "
                      "walk_T1R (b) drops spectral radius to 0.78-0.92 of real.",
    },
    "e10": {
        "circuit": "walk_T1R (1,728 neurons, 17,558 effective edges, 1,020 types)",
        "models": [
            {"model": "ER", "k": 1, "ll": -107677, "aic": 215356, "bic": 215369, "dbic": 11261},
            {"model": "DCM (a)", "k": 2918, "ll": -80302, "aic": 166440, "bic": 204108, "dbic": 0},
            {"model": "RBCM", "k": 3457, "ll": -78359, "aic": 163632, "bic": 208258, "dbic": 4150},
            {"model": "BDCM (c)", "k": 14588, "ll": -11077, "aic": 51330, "bic": 239645, "dbic": 35537},
            {"model": "DDCM", "k": 2919, "ll": -80021, "aic": 165881, "bic": 203562, "dbic": -546},
            {"model": "BDDCM (d)", "k": 14589, "ll": -11074, "aic": 51326, "bic": 239653, "dbic": 35545},
        ],
        "weights": [{"model": "WG (geometric)", "bic": 129871}, {"model": "WCM (in/out strength)", "bic": 142747},
                    {"model": "BWCM (+ block strength)", "bic": 223974}],
        "motifs": ["201", "120U", "120C", "030T", "300"],
        "motif_names": {"030T": "feed-forward loop", "300": "fully reciprocal"},
        "zmodels": ["DCM (a)", "RBCM", "BDCM (c)", "BDDCM (d)"],
        "z": [[30.6, -3.3, 0.8, 0.8], [28.1, 20.3, 3.0, 3.0], [22.6, 20.6, 0.4, 0.4],
              [10.1, 19.6, -0.1, -0.1], [44.9, 7.7, 1.2, 1.2]],
        "mb_r": "MB_R max-entropy numbers not yet in the report",
    },
    "e11": {
        "rows": [  # [point, lo, hi] ; lo/hi None when the CI was not reported
            {"region": "onfood, all types", "native": [0.998, 0.993, 0.999], "gentle": [0.739, 0.729, 0.746],
             "strength_matched": [0.636, 0.509, 0.662]},
            {"region": "onfood, motor + DN", "native": [1.000, None, None], "gentle": [0.851, None, None],
             "strength_matched": [0.681, None, None]},
            {"region": "onfood, MB", "native": [0.967, None, None], "gentle": [0.172, None, None],
             "strength_matched": [0.418, None, None]},
            {"region": "onfood, CX", "native": [0.987, None, None], "gentle": [-0.018, None, None],
             "strength_matched": [-0.196, None, None]},
            {"region": "nearodor, all types", "native": [0.886, 0.162, 0.922], "gentle": [-0.053, None, None],
             "strength_matched": [0.178, None, None]},
        ],
        "decoding": {"chance": 1 / 3, "transfer": {"native": 0.800, "gentle": 0.333, "strength_matched": 0.400},
                     "own_loo": {"native": 0.600, "gentle": 0.733, "strength_matched": 0.733}},
        "note": "nearodor unreliable at 5 seeds (native CI reaches 0.16).",
    },
}

NONINF_HINTS = ("acc", "type_acc", "neuron_acc", "accuracy", "profile_r", "similar")
NULL_ORDER = ["native", "real", "bdcm", "c", "type_block", "typeblock", "n7", "spectral", "b", "strength",
              "strength_matched", "gentle", "a", "degree"]


# ---------------------------------------------------------------------------
# Student t distribution (stdlib only): regularized incomplete beta by Lentz continued fraction
# ---------------------------------------------------------------------------
def _betacf(a, b, x, itmax=300, eps=3e-14):
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c; c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c; c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(lbt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    if df is None or not math.isfinite(df) or df > 1e6:
        return 0.5 * math.erfc(-t / math.sqrt(2))
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1 - tail if t > 0 else tail


def t_ppf(p, df):
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _flatten(obj, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                _flatten(v, f"{prefix}{k}.", out)
            else:
                out[f"{prefix}{k}"] = _scalar(v)
    else:
        out[prefix.rstrip(".") or "value"] = _scalar(obj)
    return out


def _scalar(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    if isinstance(v, list) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
        return ", ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in v)
    s = json.dumps(v, default=str)
    return s if len(s) <= 160 else s[:157] + "..."


def load_runs(path, max_rows):
    if not os.path.exists(path):
        return {"path": path, "found": False}
    rows, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            rows.append(_flatten(rec) if isinstance(rec, dict) else {"value": _scalar(rec)})
    n = len(rows)
    rows = rows[-max_rows:]
    cols, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); cols.append(k)
    numeric = [c for c in cols if sum(isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool)
                                      for r in rows) >= max(1, 0.5 * sum(c in r for r in rows))]
    categorical = [c for c in cols if c not in numeric
                   and 1 < len({str(r.get(c)) for r in rows if c in r}) <= 40]
    exp_col = next((c for c in cols if c.lower() in ("exp", "experiment", "experiment_id", "exp_id", "eid")), None)
    ts_col = next((c for c in cols if "time" in c.lower() or c.lower() in ("ts", "date", "created")), None)
    exps = sorted({str(r[exp_col]) for r in rows if exp_col and r.get(exp_col) is not None}) if exp_col else []
    last_ts = max((str(r[ts_col]) for r in rows if ts_col and r.get(ts_col)), default=None) if ts_col else None
    return {"path": path, "found": True, "n_total": n, "n_embedded": len(rows), "bad_lines": bad,
            "columns": cols, "numeric": numeric, "categorical": categorical, "exp_col": exp_col,
            "ts_col": ts_col, "experiments": exps, "last_ts": last_ts, "rows": rows}


def _read_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_delta(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        d = json.load(f)
    return {str(k): float(v) for k, v in d.items() if _num(v) is not None}


def lookup_delta(deltas, circuit, scenario, metric, region):
    for key in (f"{circuit}|{scenario}|{metric}|{region}", f"{circuit}|{metric}|{region}", f"{metric}|{region}",
                f"{circuit}|{metric}", metric):
        if key in deltas:
            return deltas[key], key
    return None, None


def _sd(xs):
    return st.stdev(xs) if len(xs) > 1 else None


def _pearson(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 3:
        return None
    mx = sum(p[0] for p in pts) / len(pts); my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts); syy = sum((p[1] - my) ** 2 for p in pts)
    if sxx == 0 or syy == 0:
        return None
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / math.sqrt(sxx * syy)


def analyse_e13(e13_dir, deltas, noninf_metrics, alpha):
    runs = _read_csv(os.path.join(e13_dir, "runs.csv"))
    graphs = _read_csv(os.path.join(e13_dir, "graphs.csv"))
    if not runs:
        return {"found": False, "dir": e13_dir, "graphs_found": bool(graphs)}
    jac = {}
    for g in graphs or []:
        jac[(g.get("null_type"), g.get("graph_id"))] = _num(g.get("jaccard_to_native"))
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # key -> null -> graph -> [values]
    for r in runs:
        v = _num(r.get("value"))
        if v is None:
            continue
        key = (r.get("circuit") or "?", r.get("scenario") or "?", r.get("metric") or "?", r.get("region") or "all")
        null = (r.get("null_type") or "?").strip()
        gid = r.get("graph_id") or ("native" if null in ("native", "real") else r.get("run_id"))
        cells[key][null][gid].append(v)
        if (null, gid) not in jac and _num(r.get("jaccard_to_native")) is not None:
            jac[(null, gid)] = _num(r.get("jaccard_to_native"))

    tests, pilot = [], []
    q = 1 - alpha  # one-sided level for the (1-2a) two-sided interval
    for key, by_null in sorted(cells.items()):
        circuit, scenario, metric, region = key
        native_key = "native" if "native" in by_null else ("real" if "real" in by_null else None)
        native_vals = [v for vs in by_null.get(native_key, {}).values() for v in vs] if native_key else []
        n0 = len(native_vals)
        y0 = sum(native_vals) / n0 if n0 else None
        s0 = _sd(native_vals)
        delta, delta_key = lookup_delta(deltas, circuit, scenario, metric, region)
        noninf = metric in noninf_metrics if noninf_metrics else any(h in metric.lower() for h in NONINF_HINTS) \
            and "decod" not in metric.lower()
        if native_key:
            pilot.append({"circuit": circuit, "scenario": scenario, "metric": metric, "region": region,
                          "null": native_key, "m": 1, "seeds": n0, "mean": y0, "sd_between": None,
                          "sd_within": s0, "icc": None})
        for null, by_graph in by_null.items():
            if null == native_key:
                continue
            gmeans, gids, within_ss, within_df = [], [], 0.0, 0
            for gid, vs in by_graph.items():
                gm = sum(vs) / len(vs)
                gmeans.append(gm); gids.append(gid)
                within_ss += sum((v - gm) ** 2 for v in vs); within_df += len(vs) - 1
            m = len(gmeans)
            mg = sum(gmeans) / m
            sG = _sd(gmeans)
            sw = math.sqrt(within_ss / within_df) if within_df > 0 else None
            nbar = sum(len(v) for v in by_graph.values()) / m
            icc = None
            if sG is not None and sw is not None:
                var_b = max(sG ** 2 - sw ** 2 / nbar, 0.0)
                icc = var_b / (var_b + sw ** 2) if (var_b + sw ** 2) > 0 else None
            pilot.append({"circuit": circuit, "scenario": scenario, "metric": metric, "region": region,
                          "null": null, "m": m, "seeds": int(round(nbar * m)), "mean": mg, "sd_between": sG,
                          "sd_within": sw, "icc": icc})
            t = {"circuit": circuit, "scenario": scenario, "metric": metric, "region": region, "null": null,
                 "m": m, "n0": n0, "null_mean": mg, "native_mean": y0, "sd_G": sG, "sd_0": s0,
                 "graph_means": [round(g, 6) for g in gmeans], "delta": delta, "delta_key": delta_key,
                 "noninf": noninf, "jaccard_r": _pearson(gmeans, [jac.get((null, g)) for g in gids])}
            if y0 is not None and sG is not None and n0 >= 2 and s0 is not None:
                D = mg - y0
                vg, v0 = sG ** 2 / m, s0 ** 2 / n0
                se = math.sqrt(vg + v0)
                df = (vg + v0) ** 2 / ((vg ** 2 / (m - 1) if m > 1 else 0) + (v0 ** 2 / (n0 - 1)) or 1e-300)
                t.update({"diff": D, "se": se, "df": df})
                if se > 0:
                    tc90, tc95 = t_ppf(q, df), t_ppf(0.975, df)
                    t["ci90"] = [D - tc90 * se, D + tc90 * se]
                    t["ci95"] = [D - tc95 * se, D + tc95 * se]
                    t["p_sup"] = 2 * (1 - t_cdf(abs(D) / se, df))
                    t["delta_star"] = max(abs(t["ci90"][0]), abs(t["ci90"][1]))
                    t["delta_star_noninf"] = max(-t["ci90"][0], 0.0)
                    if delta is not None:
                        tL, tU = (D + delta) / se, (D - delta) / se
                        pL, pU = 1 - t_cdf(tL, df), t_cdf(tU, df)
                        t["p_tost"] = pL if noninf else max(pL, pU)
                        equiv = (t["ci90"][0] > -delta) if noninf else (t["ci90"][0] > -delta and t["ci90"][1] < delta)
                        diff = t["p_sup"] < alpha
                        t["equivalent"] = equiv
                        t["reading"] = ("equivalent within delta" if equiv and not diff else
                                        "different but trivially (inside delta)" if equiv and diff else
                                        "practically different" if diff else "inconclusive")
                # Crawford-Howell single-case test and Monte Carlo rank test (native vs null ensemble)
                if m >= 2 and sG > 0:
                    tch = (y0 - mg) / (sG * math.sqrt((m + 1) / m))
                    t["ch_t"] = tch
                    t["ch_p"] = 2 * (1 - t_cdf(abs(tch), m - 1))
                le = sum(g <= y0 for g in gmeans); ge = sum(g >= y0 for g in gmeans)
                t["rank"] = sum(g < y0 for g in gmeans) + 1
                t["p_rank"] = min(1.0, 2 * min(le + 1, ge + 1) / (m + 1))
                t["p_rank_min"] = 2 / (m + 1)
            tests.append(t)

    def order(n):
        n = n.lower()
        return NULL_ORDER.index(n) if n in NULL_ORDER else len(NULL_ORDER)
    tests.sort(key=lambda t: (t["circuit"], t["scenario"], t["metric"], t["region"], order(t["null"]), t["null"]))

    ens = defaultdict(list)
    for g in graphs or []:
        ens[(g.get("null_type"), g.get("circuit"))].append(g)
    diagnostics = []
    for (null, circuit), gs in sorted(ens.items(), key=lambda kv: (str(kv[0][1]), order(str(kv[0][0])))):
        def col(c):
            return [x for x in (_num(g.get(c)) for g in gs) if x is not None]
        j, sr = col("jaccard_to_native"), col("spectral_radius")
        pf = [str(g.get("plateau_flag", "")).lower() in ("1", "true", "yes") for g in gs]
        diagnostics.append({"null": null, "circuit": circuit, "graphs": len(gs),
                            "jaccard_mean": st.mean(j) if j else None, "jaccard_max": max(j) if j else None,
                            "spectral_radius_mean": st.mean(sr) if sr else None,
                            "eff_edges_mean": st.mean(col("eff_edges")) if col("eff_edges") else None,
                            "E_mass_mean": st.mean(col("E_mass")) if col("E_mass") else None,
                            "I_mass_mean": st.mean(col("I_mass")) if col("I_mass") else None,
                            "plateau_frac": sum(pf) / len(pf) if pf else None})
    shas = sorted({r.get("git_sha") for r in runs if r.get("git_sha")})
    stamps = sorted(r.get("timestamp") for r in runs if r.get("timestamp"))
    return {"found": True, "dir": e13_dir, "n_rows": len(runs), "graphs_found": bool(graphs), "tests": tests,
            "pilot": pilot, "diagnostics": diagnostics, "alpha": alpha, "git_shas": shas[-5:],
            "first_ts": stamps[0] if stamps else None, "last_ts": stamps[-1] if stamps else None,
            "deltas_loaded": len(deltas)}


def git_info(repo):
    try:
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True,
                               timeout=5).stdout.strip() != ""
        return {"sha": sha or None, "dirty": dirty}
    except Exception:
        return {"sha": None, "dirty": None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=".", help="repo root (default: cwd)")
    ap.add_argument("--runs", default="results/autoresearch/runs.jsonl")
    ap.add_argument("--e13-dir", default="results/E13_equiv")
    ap.add_argument("--delta", default="analysis/delta.json",
                    help='JSON of margins: {"metric": d} or {"metric|region": d} or {"circuit|scenario|metric|region": d}')
    ap.add_argument("--noninf-metrics", default="",
                    help="comma list of native-referenced metrics tested one-sided (default: names containing acc/profile_r)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--max-rows", type=int, default=4000, help="cap on runs.jsonl rows embedded (latest kept)")
    ap.add_argument("--out", default="dashboard/index.html")
    ap.add_argument("--fragment", action="store_true", help="omit the <!doctype>/<html>/<head>/<body> wrapper")
    a = ap.parse_args(argv)

    def rp(p):
        return p if os.path.isabs(p) else os.path.join(a.repo, p)

    deltas = load_delta(rp(a.delta))
    noninf = [s.strip() for s in a.noninf_metrics.split(",") if s.strip()]
    data = {
        "generated": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git": git_info(a.repo),
        "report": REPORT,
        "runs": load_runs(rp(a.runs), a.max_rows),
        "e13": analyse_e13(rp(a.e13_dir), deltas, noninf, a.alpha),
        "deltas": deltas,
    }
    payload = json.dumps(data, separators=(",", ":"), default=lambda o: None, allow_nan=False) \
        .replace("</", "<\\/")
    body = TEMPLATE.replace("/*__DATA__*/null", payload)
    if not a.fragment:
        body = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
                "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
                + body.replace("<!--BODY-->", "</head>\n<body>") + "\n</body>\n</html>\n")
    else:
        body = body.replace("<!--BODY-->", "")
    out = rp(a.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(body)
    r, e = data["runs"], data["e13"]
    print(f"wrote {out} ({len(body)/1024:.0f} KB)")
    print(f"  runs.jsonl: {'%d rows (%d embedded)' % (r['n_total'], r['n_embedded']) if r['found'] else 'not found'}")
    print(f"  E13: {'%d rows, %d tests, %d margins' % (e['n_rows'], len(e['tests']), len(deltas)) if e['found'] else 'no runs.csv yet'}")
    return 0


TEMPLATE = r"""<title>Connectome Null Ladder</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column of instrument panels; summary strip first, then experiments in the order they were run. */
:root{
  --bg:#f4f5f3; --panel:#fcfcfb; --ink:#111312; --ink2:#4d524f; --muted:#858a86; --grid:#e3e5e0; --axis:#c4c8c2;
  --line:rgba(17,19,18,.10); --chip:#eaece8; --accent:#22594f;
  --s-real:#111312; --s-a:#9a9d98; --s-b:#2a78d6; --s-c:#eb6834; --s-d:#1baf7a;
  --s-gentle:#6250d6; --s-sm:#e87ba4; --s-s6:#eda100;
  --div-neg:#2a78d6; --div-pos:#e34948; --div-mid:#f0efec;
  --good:#0ca30c; --warn:#fab219; --crit:#d03b3b; --good-ink:#006300;
  --f-text:"Instrument Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --f-mono:"JetBrains Mono",ui-monospace,"SFMono-Regular",Menlo,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#0f1110; --panel:#181a19; --ink:#eef0ec; --ink2:#c0c5bf; --muted:#8a8f8a; --grid:#2a2d2b; --axis:#3a3e3b;
  --line:rgba(255,255,255,.10); --chip:#232624; --accent:#7cc4b4;
  --s-real:#eef0ec; --s-a:#7b7f7a; --s-b:#3987e5; --s-c:#d95926; --s-d:#199e70;
  --s-gentle:#9085e9; --s-sm:#d55181; --s-s6:#c98500;
  --div-neg:#3987e5; --div-pos:#e66767; --div-mid:#383835; --good-ink:#0ca30c; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f1110; --panel:#181a19; --ink:#eef0ec; --ink2:#c0c5bf; --muted:#8a8f8a; --grid:#2a2d2b; --axis:#3a3e3b;
  --line:rgba(255,255,255,.10); --chip:#232624; --accent:#7cc4b4;
  --s-real:#eef0ec; --s-a:#7b7f7a; --s-b:#3987e5; --s-c:#d95926; --s-d:#199e70;
  --s-gentle:#9085e9; --s-sm:#d55181; --s-s6:#c98500;
  --div-neg:#3987e5; --div-pos:#e66767; --div-mid:#383835; --good-ink:#0ca30c; color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font-family:var(--f-text);font-size:15px;line-height:1.5;margin:0}
.wrap{max-width:1180px;margin:0 auto;padding-block:28px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:22px}
header.top{display:grid;gap:10px}
h1{font-size:clamp(26px,4vw,36px);line-height:1.1;margin:0;font-weight:650;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:19px;margin:0;font-weight:620;text-wrap:balance}
h3{font-size:13px;margin:0;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2)}
.lede{color:var(--ink2);max-width:72ch;margin:0}
.meta{display:flex;flex-wrap:wrap;gap:8px;font-family:var(--f-mono);font-size:12px;color:var(--ink2)}
.chip{display:inline-flex;align-items:center;gap:6px;background:var(--chip);border-radius:999px;padding:3px 10px;font-family:var(--f-mono);font-size:11.5px;color:var(--ink2);white-space:nowrap}
.chip i{width:8px;height:8px;border-radius:50%;display:inline-block;background:var(--muted)}
.chip.report i{background:var(--accent)} .chip.live i{background:var(--good)} .chip.wait i{background:var(--warn)}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px}
nav.toc a{color:var(--accent);text-decoration:none;border-bottom:1px solid transparent}
nav.toc a:hover,nav.toc a:focus-visible{border-bottom-color:currentColor;outline:none}
.legend-key{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;color:var(--ink2)}
.legend-key span{display:inline-flex;align-items:center;gap:6px}
.sw{width:10px;height:10px;border-radius:50%;display:inline-block;flex:none}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.fact{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:grid;gap:4px;align-content:start}
.fact .v{font-size:26px;font-weight:620;letter-spacing:-.01em}
.fact .v small{font-size:14px;color:var(--ink2);font-weight:500}
.fact .k{font-size:13px;color:var(--ink2)}
section.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding-block:18px 16px;padding-inline:18px;display:grid;gap:12px;min-width:0}
section.panel.placeholder{border-style:dashed;border-color:var(--axis)}
.ph{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px}
.ph .t{display:grid;gap:3px;min-width:0}
.eyebrow{font-family:var(--f-mono);font-size:11.5px;color:var(--muted);letter-spacing:.04em}
.q{color:var(--ink2);margin:0;max-width:78ch;font-size:14px}
.answer{margin:0;font-size:14px;max-width:80ch;border-left:2px solid var(--axis);padding-left:10px}
.answer b{font-weight:620}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}
.grid2>*{min-width:0}
.chart{width:100%;min-width:0;position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{font-family:var(--f-mono);font-size:11px;fill:var(--ink2)}
.chart text.lab{fill:var(--ink)} .chart text.muted{fill:var(--muted)}
.tabs{display:flex;flex-wrap:wrap;gap:4px}
.tabs button,.ctl select{font:inherit;font-size:13px;color:var(--ink2);background:transparent;border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
.tabs button[aria-pressed="true"]{color:var(--ink);border-color:var(--ink);font-weight:600}
.tabs button:focus-visible,.ctl select:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.ctl{display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-size:13px;color:var(--ink2)}
.ctl label{display:inline-flex;gap:6px;align-items:center}
.ctl select{background:var(--panel);color:var(--ink)}
.tbl{overflow-x:auto;min-width:0}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th{font-weight:600;color:var(--ink2);font-size:12px}
th:first-child,td:first-child{text-align:left}
td.num,td.mono{font-family:var(--f-mono);font-size:12px}
td.wrap{white-space:normal;text-align:left;min-width:180px}
details summary{cursor:pointer;font-size:13px;color:var(--accent)}
details[open] summary{margin-bottom:8px}
.pill{display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:600;border-radius:999px;padding:2px 9px;white-space:nowrap}
.pill.ok{background:color-mix(in srgb,var(--good) 18%,transparent);color:var(--good-ink)}
.pill.bad{background:color-mix(in srgb,var(--crit) 16%,transparent);color:var(--crit)}
.pill.mid{background:color-mix(in srgb,var(--warn) 22%,transparent);color:var(--ink)}
.pill.none{background:var(--chip);color:var(--ink2)}
.note{font-size:12.5px;color:var(--muted);margin:0;max-width:85ch}
.empty{border:1px dashed var(--axis);border-radius:8px;padding:16px;color:var(--ink2);font-size:14px;display:grid;gap:6px}
.empty code,.q code,.note code,.answer code{font-family:var(--f-mono);font-size:12px;background:var(--chip);padding:1px 5px;border-radius:4px}
#tip{position:fixed;z-index:20;pointer-events:none;background:var(--ink);color:var(--panel);font-family:var(--f-mono);font-size:12px;line-height:1.45;padding:7px 9px;border-radius:6px;max-width:300px;opacity:0;transition:opacity .08s;white-space:pre-line}
#tip.on{opacity:1}
.hit{fill:transparent;cursor:crosshair}
footer{font-size:12.5px;color:var(--muted)}
@media (prefers-reduced-motion:reduce){#tip{transition:none}}
</style>
<!--BODY-->
<div class="wrap" id="app"></div>
<div id="tip" role="tooltip"></div>
<script id="dash-data" type="application/json">/*__DATA__*/null</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById("dash-data").textContent);
var R = D.report;
var NS = "http://www.w3.org/2000/svg";
var COND = {
  real:{label:"real (native)", c:"--s-real"}, native:{label:"native", c:"--s-real"},
  a:{label:"(a) degree", c:"--s-a"}, b:{label:"(b) + strength", c:"--s-b"}, c:{label:"(c) + type blocks", c:"--s-c"},
  d:{label:"(d) + space", c:"--s-d"}, gentle:{label:"gentle shuffle", c:"--s-gentle"},
  strength_matched:{label:"strength_matched", c:"--s-sm"}, strength6:{label:"strength6", c:"--s-s6"}
};
var CAT = ["--s-b","--s-c","--s-d","--s-s6","--s-sm","--s-gentle","--s-a","--div-pos"];
function lab(k){ return COND[k] ? COND[k].label : k; }
function col(k){ return "var(" + (COND[k] ? COND[k].c : "--muted") + ")"; }
function f3(v){ return v==null||isNaN(v) ? "n/a" : (+v).toFixed(3); }
function fs(v,d){ if(v==null||isNaN(v)) return "n/a"; var s=(+v).toFixed(d==null?3:d); return v>0?"+"+s:s; }
function fint(v){ return v==null?"n/a":Math.round(v).toLocaleString("en-US"); }
function esc(s){ return String(s==null?"":s).replace(/[&<>"]/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c];}); }

function h(tag, attrs, kids){
  var e=document.createElement(tag);
  for(var k in (attrs||{})){ if(k==="html") e.innerHTML=attrs[k]; else if(k==="text") e.textContent=attrs[k]; else e.setAttribute(k,attrs[k]); }
  (kids||[]).forEach(function(c){ if(c!=null) e.appendChild(typeof c==="string"?document.createTextNode(c):c); });
  return e;
}
function s(tag, attrs, parent){
  var e=document.createElementNS(NS,tag);
  for(var k in (attrs||{})){
    if(k==="text") e.textContent=attrs[k];
    else if(k==="style") e.setAttribute("style",attrs[k]);
    else e.setAttribute(k,attrs[k]);
  }
  if(parent) parent.appendChild(e);
  return e;
}
function lin(d0,d1,r0,r1){ var f=function(v){ return r0+(v-d0)/(d1-d0)*(r1-r0); }; f.d=[d0,d1]; return f; }
function ticks(a,b,n){
  var step=Math.pow(10,Math.floor(Math.log10((b-a)/n))), err=(b-a)/n/step;
  if(err>=7.5) step*=10; else if(err>=3.5) step*=5; else if(err>=1.5) step*=2;
  var out=[]; for(var v=Math.ceil(a/step)*step; v<=b+1e-9; v+=step) out.push(+v.toFixed(10)); return out;
}

// tooltip
var tip=document.getElementById("tip");
document.addEventListener("pointermove",function(ev){
  var t=ev.target.closest && ev.target.closest("[data-tip]");
  if(!t){ tip.classList.remove("on"); return; }
  tip.textContent=t.getAttribute("data-tip"); tip.classList.add("on");
  var x=ev.clientX+14, y=ev.clientY+14, w=tip.offsetWidth, hh=tip.offsetHeight;
  if(x+w>window.innerWidth-8) x=ev.clientX-w-14; if(y+hh>window.innerHeight-8) y=ev.clientY-hh-14;
  tip.style.left=x+"px"; tip.style.top=y+"px";
});
document.addEventListener("pointerleave",function(){ tip.classList.remove("on"); });

// responsive chart host: re-render on width change
function chart(render, minH){
  var box=h("div",{"class":"chart"}); var last=0;
  function go(){ var w=Math.max(280, Math.round(box.clientWidth||600)); if(Math.abs(w-last)<8) return; last=w; box.innerHTML=""; render(box,w); }
  if(window.ResizeObserver){ new ResizeObserver(go).observe(box); } else { window.addEventListener("resize",go); }
  setTimeout(go,0);
  return box;
}
function svgRoot(box,w,hgt,label){ var r=s("svg",{viewBox:"0 0 "+w+" "+hgt,width:w,height:hgt,role:"img","aria-label":label},box); return r; }
function xAxis(g,x,y0,y1,tv,fmt,label,w){
  tv.forEach(function(v){
    s("line",{x1:x(v),x2:x(v),y1:y0,y2:y1,style:"stroke:var(--grid)"},g);
    s("text",{x:x(v),y:y1+15,"text-anchor":"middle",text:fmt?fmt(v):v},g);
  });
  if(label) s("text",{x:(x.d? (x(x.d[0])+x(x.d[1]))/2 : w/2),y:y1+31,"text-anchor":"middle","class":"muted",text:label},g);
}
function legend(keys){ return h("div",{"class":"legend-key"}, keys.map(function(k){ return h("span",{},[h("i",{"class":"sw",style:"background:"+(k.color||col(k.k))}), k.label||lab(k.k)]); })); }
function table(headers, rows, cls){
  var t=h("table",{},[h("thead",{},[h("tr",{},headers.map(function(x){return h("th",{text:x});}))]),
    h("tbody",{},rows.map(function(r){ return h("tr",{},r.map(function(c,i){
      var td=h("td",{"class":i===0?"":(cls&&cls[i])||"num"}); if(c instanceof Node) td.appendChild(c); else td.textContent=c==null?"":c; return td; })); }))]);
  return h("div",{"class":"tbl"},[t]);
}
function dataTable(headers, rows, cls){ var d=h("details",{},[h("summary",{text:"Data table"})]); d.appendChild(table(headers,rows,cls)); return d; }
function panel(id, eyebrow, title, chipKind, chipText, question){
  var sec=h("section",{"class":"panel",id:id});
  var head=h("div",{"class":"ph"},[h("div",{"class":"t"},[h("div",{"class":"eyebrow",text:eyebrow}),h("h2",{text:title})]),
    h("span",{"class":"chip "+chipKind},[h("i"),chipText])]);
  sec.appendChild(head);
  if(question) sec.appendChild(h("p",{"class":"q",html:question}));
  return sec;
}
function answer(html){ return h("p",{"class":"answer",html:html}); }

var app=document.getElementById("app");

// ---------- header ----------
var runs=D.runs, e13=D.e13;
var meta=h("div",{"class":"meta"},[
  h("span",{"class":"chip report"},[h("i"),"Report data: E01 to E11 (Nov 10)"]),
  h("span",{"class":"chip "+(runs&&runs.found?"live":"wait")},[h("i"), runs&&runs.found? ("runs.jsonl: "+runs.n_total+" records") : "runs.jsonl: not in this build"]),
  h("span",{"class":"chip "+(e13&&e13.found?"live":"wait")},[h("i"), e13&&e13.found? ("E13: "+e13.n_rows+" rows") : "E13: awaiting data"]),
  h("span",{"class":"chip"},[h("i"),"built "+D.generated+(D.git&&D.git.sha?" @ "+D.git.sha+(D.git.dirty?"+dirty":""):"")])
]);
app.appendChild(h("header",{"class":"top"},[
  h("div",{"class":"eyebrow",text:"MaleCNS LIF brain + MuJoCo fly · native wiring vs the null ladder"}),
  h("h1",{text:"Connectome null ladder"}),
  h("p",{"class":"lede",text:"How much of the fly's simulated behaviour and activity survives when the wiring is randomised under progressively stronger constraints: (a) in/out degree, (b) + in/out strength, (c) + cell-type-pair blocks, (d) + soma distance, (e) real wiring."}),
  meta,
  legend(["real","a","b","c","d","gentle","strength_matched","strength6"].map(function(k){return {k:k};})),
  h("nav",{"class":"toc","aria-label":"Sections"},[
    ["#ladder","Ladder E02"],["#dose","Edges moved E04/E05"],["#e01","Strength E01"],["#e03","Type vs identity E03"],
    ["#e06","Task check E06"],["#e08","Evoked E08"],["#e09","Mixing E09"],["#e10","Max-entropy E10"],
    ["#e11","Readout E11"],["#e13","Equivalence E13"],["#live","Live runs"]
  ].map(function(p){ return h("a",{href:p[0],text:p[1]}); }))
]));

// ---------- summary strip ----------
app.appendChild(h("div",{"class":"strip"},[
  h("div",{"class":"fact"},[h("div",{"class":"k",text:"Noise ceiling (native, new seeds)"}),h("div",{"class":"v",html:"0.964 <small>motor</small> · 0.989 <small>MB</small>"}),h("div",{"class":"k",text:"activation accuracy, E01"})]),
  h("div",{"class":"fact"},[h("div",{"class":"k",text:"Largest single rung step"}),h("div",{"class":"v",html:"+0.22 <small>motor</small> · +0.17 <small>MB</small>"}),h("div",{"class":"k",text:"(b) to (c): adding cell-type blocks, E02"})]),
  h("div",{"class":"fact"},[h("div",{"class":"k",text:"Type blocks at equal edges moved"}),h("div",{"class":"v",html:"+0.10 to +0.29"}),h("div",{"class":"k",text:"(c) over (b) in every region, ≥10 seed SDs, E05"})]),
  h("div",{"class":"fact"},[h("div",{"class":"k",text:"Scene decoding, transfer"}),h("div",{"class":"v",html:"0.80 <small>native</small> · 0.33–0.40 <small>shuffles</small>"}),h("div",{"class":"k",text:"chance 0.33, E11"})])
]));

// ---------- E02 ladder dot strip ----------
(function(){
  var E=R.e02, sec=panel("ladder","E02 · full ladder, 5 seeds each · odour scene","Activation accuracy by rung and region","report","Report data",
    "Fraction of neurons whose active/inactive state matches native (reference seed). Each row is a region; each dot a rung. Rungs move different fractions of edges, so read this with the dose panel below.");
  sec.appendChild(chart(function(box,w){
    var ml=Math.min(110,w*.24), mr=20, rowH=34, top=10, hgt=top+E.regions.length*rowH+40;
    var svg=svgRoot(box,w,hgt,"Dot plot of accuracy by rung for each region"), x=lin(0.45,1.0,ml,w-mr);
    xAxis(svg,x,top,top+E.regions.length*rowH,ticks(0.5,1.0,5),function(v){return v.toFixed(1);},"activation accuracy",w);
    E.regions.forEach(function(rg,i){
      var y=top+i*rowH+rowH/2;
      s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"lab",text:rg},svg);
      var vals=E.rows.map(function(r){return r.vals[i];});
      s("line",{x1:x(Math.min.apply(null,vals)),x2:x(Math.max.apply(null,vals)),y1:y,y2:y,style:"stroke:var(--axis);stroke-width:2"},svg);
      E.rows.forEach(function(r){
        var v=r.vals[i], g=s("g",{"data-tip":rg+" · "+lab(r.cond)+"\naccuracy "+f3(v)+"\nedges retargeted "+r.moved+"%"},svg);
        s("circle",{cx:x(v),cy:y,r:r.cond==="real"?6:5.5,style:"fill:"+col(r.cond)+";stroke:var(--panel);stroke-width:2"},g);
        s("circle",{cx:x(v),cy:y,r:12,"class":"hit"},g);
      });
    });
  }));
  sec.appendChild(answer("<b>(a)</b> is hyperexcitable (70% of internal neurons active vs 33% real), <b>(b)</b> hypoactive (KC 11% vs 33%). Adding cell-type blocks is by far the biggest step."));
  sec.appendChild(dataTable(["rung"].concat(E.regions,["edges retargeted","frac active"]),E.rows.map(function(r){return [lab(r.cond)].concat(r.vals.map(f3),[r.moved+"%",f3(r.frac_active)]);})));
  app.appendChild(sec);
})();

// ---------- dose: accuracy vs edges moved ----------
(function(){
  var E=R.dose, sec=panel("dose","E02 + E04 + E05 · matched perturbation size","Accuracy vs fraction of edges moved","report","Report data",
    "Controls for perturbation size: (b) and (c) rerun at 24% and 71% edges moved. The real wiring sits at 0% (dashed line = native ceiling).");
  var state={ri:1}; var tabs=h("div",{"class":"tabs",role:"group","aria-label":"Region"});
  var host=h("div");
  E.regions.forEach(function(rg,i){ var b=h("button",{type:"button","aria-pressed":i===state.ri?"true":"false",text:rg});
    b.addEventListener("click",function(){ state.ri=i; [].forEach.call(tabs.children,function(c,j){c.setAttribute("aria-pressed",j===i?"true":"false");}); draw(); }); tabs.appendChild(b); });
  sec.appendChild(tabs); sec.appendChild(host);
  function draw(){
    host.innerHTML=""; var ri=state.ri;
    host.appendChild(chart(function(box,w){
      var ml=46, mr=88, mt=12, mb=44, hgt=300, svg=svgRoot(box,w,hgt,"Accuracy versus percent of edges moved");
      var x=lin(0,100,ml,w-mr), y=lin(0.45,1.0,hgt-mb,mt);
      ticks(0.5,1.0,5).forEach(function(v){ s("line",{x1:ml,x2:w-mr,y1:y(v),y2:y(v),style:"stroke:var(--grid)"},svg); s("text",{x:ml-8,y:y(v)+4,"text-anchor":"end",text:v.toFixed(1)},svg); });
      [0,25,50,75,100].forEach(function(v){ s("text",{x:x(v),y:hgt-mb+16,"text-anchor":"middle",text:v+"%"},svg); });
      s("line",{x1:ml,x2:w-mr,y1:hgt-mb,y2:hgt-mb,style:"stroke:var(--axis)"},svg);
      s("text",{x:(ml+w-mr)/2,y:hgt-8,"text-anchor":"middle","class":"muted",text:"edges moved"},svg);
      var real=E.real[ri];
      s("line",{x1:ml,x2:w-mr,y1:y(real),y2:y(real),style:"stroke:var(--s-real);stroke-dasharray:4 4;stroke-width:1.2"},svg);
      s("text",{x:w-mr+6,y:y(real)+4,"class":"lab",text:"real "+f3(real)},svg);
      var labels=[];
      ["b","c","d","a"].forEach(function(k){
        var pts=E.series[k].map(function(p){return [p[0],p[1][ri]];});
        if(pts.length>1) s("path",{d:"M"+pts.map(function(p){return x(p[0])+","+y(p[1]);}).join("L"),style:"fill:none;stroke:"+col(k)+";stroke-width:2"},svg);
        pts.forEach(function(p){ var g=s("g",{"data-tip":E.regions[ri]+" · "+lab(k)+"\n"+p[0]+"% edges moved\naccuracy "+f3(p[1])+"\ngap to real "+fs(p[1]-real)},svg);
          s("circle",{cx:x(p[0]),cy:y(p[1]),r:5,style:"fill:"+col(k)+";stroke:var(--panel);stroke-width:2"},g); s("circle",{cx:x(p[0]),cy:y(p[1]),r:13,"class":"hit"},g); });
        var last=pts[pts.length-1]; labels.push({k:k,y:y(last[1]),x:x(last[0])});
      });
      s("circle",{cx:x(0),cy:y(real),r:6,style:"fill:var(--s-real);stroke:var(--panel);stroke-width:2"},svg);
      // direct labels at right edge, de-collided
      labels.sort(function(a,b){return a.y-b.y;}); for(var i=1;i<labels.length;i++) if(labels[i].y-labels[i-1].y<14) labels[i].y=labels[i-1].y+14;
      labels.forEach(function(l){ s("text",{x:w-mr+6,y:l.y+4,"class":"lab",text:"("+l.k+")"},svg); });
    }));
  }
  draw();
  sec.appendChild(answer("At equal edges moved, <b>type-pair structure adds +0.10 to +0.29 in every region</b>; the apparent spatial gain of (d) vanishes, because matched (c) at 24% equals or beats (d) at 24% everywhere except CX (0.941 vs 0.945)."));
  var rows=[]; ["a","b","c","d"].forEach(function(k){ E.series[k].forEach(function(p){ rows.push([lab(k),p[0]+"%"].concat(p[1].map(f3))); }); }); rows.push(["real","0%"].concat(E.real.map(f3)));
  sec.appendChild(dataTable(["rung","edges moved"].concat(E.regions),rows));
  app.appendChild(sec);
})();

// ---------- E01 strength diagnostic ----------
(function(){
  var E=R.e01, sec=panel("e01","E01 · in-strength diagnostic","Does restoring each neuron's input total rescue the gentle shuffle?","report","Report data",null);
  sec.appendChild(chart(function(box,w){
    var ml=Math.min(110,w*.24), mr=20, rowH=32, top=8, n=E.regions.length, hgt=top+n*rowH+40;
    var svg=svgRoot(box,w,hgt,"Dot plot of E01 accuracy"), x=lin(0.65,1.0,ml,w-mr);
    xAxis(svg,x,top,top+n*rowH,ticks(0.65,1.0,6),function(v){return v.toFixed(2);},"activation accuracy",w);
    E.regions.forEach(function(rg,i){ var y=top+i*rowH+rowH/2; s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"lab",text:rg},svg);
      E.rows.forEach(function(r){ var v=r.vals[i], g=s("g",{"data-tip":rg+" · "+lab(r.cond)+"\naccuracy "+f3(v)},svg);
        s("circle",{cx:x(v),cy:y,r:5.5,style:"fill:"+col(r.cond)+";stroke:var(--panel);stroke-width:2"},g); s("circle",{cx:x(v),cy:y,r:12,"class":"hit"},g); }); });
  }));
  sec.appendChild(answer("<b>No.</b> Restoring exact E and I in-strength recovers about 0.05 of MB accuracy and nothing for motor. Matching in- and out-strength per stratum (strength6) brings MB to 0.93 but motor only to 0.88, so input totals are not the active ingredient."));
  sec.appendChild(dataTable(["condition"].concat(E.regions,["KC frac active"]),E.rows.map(function(r){return [lab(r.cond)].concat(r.vals.map(f3),[f3(r.kc_frac)]);})));
  app.appendChild(sec);
})();

// ---------- E03 dumbbell ----------
(function(){
  var E=R.e03, sec=panel("e03","E03 · re-scored at cell-type level, no new sims","Population code vs neuron identity in the mushroom body","report","Report data",
    "type_acc = 1 − Σ<sub>t</sub> n<sub>t</sub>|f<sub>t</sub> − f<sub>t</sub><sup>ref</sup>| / Σ<sub>t</sub> n<sub>t</sub> is the best neuron-level accuracy reachable given per-type active fractions, so the gap (identity loss) is error that comes only from <i>which</i> neurons inside a type fire.");
  sec.appendChild(chart(function(box,w){
    var ml=Math.min(130,w*.28), mr=56, rowH=30, top=8, hgt=top+E.length*rowH+40, svg=svgRoot(box,w,hgt,"Dumbbell of MB neuron vs type accuracy"), x=lin(0.6,1.0,ml,w-mr);
    xAxis(svg,x,top,top+E.length*rowH,ticks(0.6,1.0,4),function(v){return v.toFixed(1);},"MB accuracy: hollow = neuron level, filled = type level",w);
    E.forEach(function(r,i){ var y=top+i*rowH+rowH/2; s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"lab",text:lab(r.cond)},svg);
      var g=s("g",{"data-tip":lab(r.cond)+"\nMB neuron acc "+f3(r.acc)+"\nMB type_acc "+f3(r.type_acc)+"\nidentity loss "+f3(r.id_loss)+"\nMB per-type r "+f3(r.r)+"\nmotor type_acc "+f3(r.motor_type)},svg);
      s("line",{x1:x(r.acc),x2:x(r.type_acc),y1:y,y2:y,style:"stroke:"+col(r.cond)+";stroke-width:2"},g);
      s("circle",{cx:x(r.acc),cy:y,r:5,style:"fill:var(--panel);stroke:"+col(r.cond)+";stroke-width:2"},g);
      s("circle",{cx:x(r.type_acc),cy:y,r:5,style:"fill:"+col(r.cond)+";stroke:var(--panel);stroke-width:2"},g);
      s("text",{x:x(Math.max(r.acc,r.type_acc))+10,y:y+4,text:"−"+r.id_loss.toFixed(3)},g);
      s("rect",{x:ml,y:y-rowH/2,width:w-mr-ml,height:rowH,"class":"hit"},g); });
  }));
  sec.appendChild(answer("Under (c)/(d) the MB recovers to <b>0.983–0.988 at type level</b> with native KC sparseness, yet loses 12–15 points at neuron level: type-preserving nulls keep the odour code's statistics but not the code itself. Gentle and strength_matched fail computationally (small identity loss, low type_acc)."));
  sec.appendChild(dataTable(["condition","MB neuron acc","MB type_acc","identity loss","MB per-type r","motor type_acc"],E.map(function(r){return [lab(r.cond),f3(r.acc),f3(r.type_acc),f3(r.id_loss),f3(r.r),f3(r.motor_type)];})));
  app.appendChild(sec);
})();

// ---------- E06 odour vs threat ----------
(function(){
  var E=R.e06, sec=panel("e06","E06 · looming threat scene vs odour scene","Does the ranking replicate on a second task?","report","Report data",
    "Each point is one condition × region; x = odour-scene accuracy, y = threat-scene accuracy. The band is ±0.01 around identity.");
  var pts=[]; Object.keys(E.threat).forEach(function(k){ E.regions.forEach(function(rg,i){ var o=E.odour[k][i], t=E.threat[k][i]; if(o!=null) pts.push({k:k,rg:rg,o:o,t:t}); }); });
  sec.appendChild(h("div",{"class":"grid2"},[
    chart(function(box,w){
      var m=44, hgt=Math.min(w,360), svg=svgRoot(box,w,hgt,"Odour versus threat accuracy"), x=lin(0.68,1.0,m,w-12), y=lin(0.68,1.0,hgt-m+6,10);
      ticks(0.7,1.0,3).forEach(function(v){ s("line",{x1:x(v),x2:x(v),y1:10,y2:hgt-m+6,style:"stroke:var(--grid)"},svg); s("line",{x1:m,x2:w-12,y1:y(v),y2:y(v),style:"stroke:var(--grid)"},svg);
        s("text",{x:x(v),y:hgt-m+22,"text-anchor":"middle",text:v.toFixed(1)},svg); s("text",{x:m-6,y:y(v)+4,"text-anchor":"end",text:v.toFixed(1)},svg); });
      s("path",{d:"M"+x(0.68)+","+y(0.69)+"L"+x(0.99)+","+y(1.0)+"L"+x(1.0)+","+y(1.0)+"L"+x(1.0)+","+y(0.99)+"L"+x(0.69)+","+y(0.68)+"L"+x(0.68)+","+y(0.68)+"Z",style:"fill:var(--grid);opacity:.9"},svg);
      s("line",{x1:x(0.68),y1:y(0.68),x2:x(1),y2:y(1),style:"stroke:var(--axis);stroke-dasharray:3 3"},svg);
      s("text",{x:(m+w)/2,y:hgt-4,"text-anchor":"middle","class":"muted",text:"odour accuracy"},svg);
      s("text",{x:12,y:(hgt-m)/2,"class":"muted",transform:"rotate(-90 12 "+((hgt-m)/2)+")","text-anchor":"middle",text:"threat accuracy"},svg);
      pts.forEach(function(p){ var g=s("g",{"data-tip":lab(p.k)+(E.labels[p.k]?" ("+E.labels[p.k]+")":"")+" · "+p.rg+"\nodour "+f3(p.o)+"\nthreat "+f3(p.t)+"\nΔ "+fs(p.t-p.o)},svg);
        s("circle",{cx:x(p.o),cy:y(p.t),r:4.5,style:"fill:"+col(p.k)+";stroke:var(--panel);stroke-width:1.5"},g); s("circle",{cx:x(p.o),cy:y(p.t),r:10,"class":"hit"},g); });
    }),
    h("div",{},[table(["condition","behaviour (threat scene)"],Object.keys(E.behaviour).map(function(k){return [lab(k)+(E.labels[k]?" "+E.labels[k].replace(/^\(.\) /,""):""),E.behaviour[k]];}),["","wrap"])])
  ]));
  var maxd=Math.max.apply(null,pts.map(function(p){return Math.abs(p.t-p.o);}));
  sec.appendChild(answer("Every conclusion replicates (largest |Δ| here "+maxd.toFixed(3)+", same ordering). But the native odour and threat activation sets agree as closely as two seeds of one scene: <b>activation accuracy is close to task-insensitive</b>; it scores the resting regime."));
  sec.appendChild(h("p",{"class":"note",text:"CX odour values for gentle and strength_matched were not in E01, so those two points are absent."}));
  app.appendChild(sec);
})();

// ---------- E08 evoked ----------
(function(){
  var E=R.e08, sec=panel("e08","E07/E08 · stimulus-evoked metric","Is there a reproducible loom-evoked response per neuron?","report","Report data",
    "Δ<sub>i</sub> = spikes<sub>i</sub>(threat) − spikes<sub>i</sub>(no-disc control); score = Pearson r of a condition's Δ with the native reference Δ. Whiskers: ±1 SD over seeds.");
  sec.appendChild(chart(function(box,w){
    var ml=Math.min(110,w*.24), mr=20, rowH=36, top=8, n=E.regions.length, hgt=top+n*rowH+40, svg=svgRoot(box,w,hgt,"Evoked response correlations"), x=lin(-0.7,0.5,ml,w-mr);
    xAxis(svg,x,top,top+n*rowH,ticks(-0.6,0.4,5),function(v){return v.toFixed(1);},"Pearson r with native reference Δ",w);
    s("line",{x1:x(0),x2:x(0),y1:top,y2:top+n*rowH,style:"stroke:var(--axis);stroke-width:1.5"},svg);
    E.regions.forEach(function(rg,i){ var y=top+i*rowH+rowH/2; s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"lab",text:rg},svg);
      var m=E.real_mean[i], sd=E.real_sd[i], g=s("g",{"data-tip":rg+" · real at new seeds\nr "+f3(m)+" ± "+f3(sd)},svg);
      s("line",{x1:x(m-sd),x2:x(m+sd),y1:y-6,y2:y-6,style:"stroke:var(--s-real);stroke-width:2"},g); s("circle",{cx:x(m),cy:y-6,r:5,style:"fill:var(--s-real)"},g); s("rect",{x:x(m-sd),y:y-14,width:Math.max(4,x(m+sd)-x(m-sd)),height:14,"class":"hit"},g);
      [["gentle",E.gentle[i],null],["c",E.c[i],E.c_sd[i]]].forEach(function(p,j){ var yy=y+2+j*7, gg=s("g",{"data-tip":rg+" · "+lab(p[0])+(p[0]==="c"?" 24%":"")+"\nr "+f3(p[1])+(p[2]!=null?" ± "+f3(p[2]):"")},svg);
        if(p[2]!=null) s("line",{x1:x(p[1]-p[2]),x2:x(p[1]+p[2]),y1:yy,y2:yy,style:"stroke:"+col(p[0])+";stroke-width:2"},gg);
        s("circle",{cx:x(p[1]),cy:yy,r:4,style:"fill:"+col(p[0])+";stroke:var(--panel);stroke-width:1.5"},gg); s("circle",{cx:x(p[1]),cy:yy,r:10,"class":"hit"},gg); });
    });
  }));
  sec.appendChild(answer("<b>Negative result.</b> Native wiring at new seeds correlates with its own reference at r ≈ 0.09 in VPN and about 0 elsewhere: chaotic divergence after onset dominates Δ. Only 38 of 1,314 DNs and 4 of 4,501 MB neurons respond within 2 s."));
  sec.appendChild(dataTable(["region","real r","real SD","gentle r","(c) 24% r"],E.regions.map(function(rg,i){return [rg,f3(E.real_mean[i]),f3(E.real_sd[i]),f3(E.gentle[i]),f3(E.c[i])+(E.c_sd[i]!=null?" ± "+f3(E.c_sd[i]):"")];})));
  app.appendChild(sec);
})();

// ---------- E09 mixing ----------
(function(){
  var E=R.e09, sec=panel("e09","E09 · MCMC mixing, full brain","Edge-set Jaccard similarity to real wiring vs sweeps","report","Report data",
    "A null that has not reached its plateau is still partly native and looks closer to native than its ensemble really is.");
  sec.appendChild(chart(function(box,w){
    var ml=48, mr=90, mt=12, mb=44, hgt=280, svg=svgRoot(box,w,hgt,"Jaccard versus sweeps"), lx=function(v){return Math.log2(v);};
    var x=lin(0,6,ml,w-mr), y=lin(0,1,hgt-mb,mt);
    [0,0.25,0.5,0.75,1].forEach(function(v){ s("line",{x1:ml,x2:w-mr,y1:y(v),y2:y(v),style:"stroke:var(--grid)"},svg); s("text",{x:ml-8,y:y(v)+4,"text-anchor":"end",text:v.toFixed(2)},svg); });
    E.sweeps.forEach(function(sw){ s("text",{x:x(lx(sw)),y:hgt-mb+16,"text-anchor":"middle",text:sw},svg); });
    s("text",{x:(ml+w-mr)/2,y:hgt-8,"text-anchor":"middle","class":"muted",text:"sweeps (log scale)"},svg);
    ["b","c","d"].forEach(function(k){ var pts=[]; E[k].forEach(function(v,i){ if(v!=null) pts.push([lx(E.sweeps[i]),v,E.sweeps[i]]); });
      s("path",{d:"M"+pts.map(function(p){return x(p[0])+","+y(p[1]);}).join("L"),style:"fill:none;stroke:"+col(k)+";stroke-width:2"},svg);
      pts.forEach(function(p){ var g=s("g",{"data-tip":lab(k)+"\n"+p[2]+" sweeps\nJaccard "+p[1]+"\n"+E.notes[k]},svg); s("circle",{cx:x(p[0]),cy:y(p[1]),r:4.5,style:"fill:"+col(k)+";stroke:var(--panel);stroke-width:2"},g); s("circle",{cx:x(p[0]),cy:y(p[1]),r:12,"class":"hit"},g); });
      var l=pts[pts.length-1]; s("text",{x:x(l[0])+10,y:y(l[1])+4,"class":"lab",text:"("+k+") "+l[1]},svg); });
  }));
  sec.appendChild(answer("(b) is mixed by 4 sweeps; (c) plateaus near 0.218 (4 sweeps sat 0.016 above it); <b>(d) never mixes</b>, still losing about 0.04 Jaccard per doubling at 64 sweeps, so E02's (d) is a 24% perturbation, not an ensemble sample."));
  sec.appendChild(h("p",{"class":"note",text:"Subcircuits: "+E.subcircuit}));
  app.appendChild(sec);
})();

// ---------- E10 max-entropy ----------
(function(){
  var E=R.e10, sec=panel("e10","E10 · canonical max-entropy ladder · "+E.circuit,"What explains the wiring statistics?","report","Report data, walk_T1R only",
    "Binary models by maximum likelihood, p<sub>ij</sub> = x<sub>i</sub>y<sub>j</sub>/(1 + x<sub>i</sub>y<sub>j</sub>) (DCM) plus reciprocity (RBCM), type-block multipliers (BDCM) and a distance kernel exp(−d/λ) (DDCM, BDDCM). AIC = 2k − 2ℓ; BIC = k ln n<sub>obs</sub> − 2ℓ with n<sub>obs</sub> = n(n−1).");
  var dcm=E.models[1].aic;
  var g2=h("div",{"class":"grid2"});
  g2.appendChild(h("div",{},[h("h3",{text:"Information criteria, relative to DCM (lower is better)"}),
    chart(function(box,w){
      var ml=Math.min(96,w*.26), mr=16, rowH=26, top=22, mods=E.models, hgt=top+mods.length*rowH*2+34;
      var svg=svgRoot(box,w,hgt,"Delta AIC and BIC per model"), mx=120000, x=lin(-mx,mx,ml,w-mr);
      s("text",{x:ml,y:12,"class":"muted",text:"bars: upper ΔAIC, lower ΔBIC (nats ×2)"},svg);
      [-100000,-50000,0,50000,100000].forEach(function(v){ s("line",{x1:x(v),x2:x(v),y1:top,y2:hgt-30,style:"stroke:var(--grid)"},svg); s("text",{x:x(v),y:hgt-14,"text-anchor":"middle",text:(v/1000)+"k"},svg); });
      s("line",{x1:x(0),x2:x(0),y1:top,y2:hgt-30,style:"stroke:var(--axis);stroke-width:1.5"},svg);
      mods.forEach(function(m,i){ var y=top+i*rowH*2+8, da=m.aic-dcm, db=m.dbic;
        s("text",{x:ml-8,y:y+12,"text-anchor":"end","class":"lab",text:m.model},svg);
        [[da,"ΔAIC",y],[db,"ΔBIC",y+15]].forEach(function(p){ var v=Math.max(-mx,Math.min(mx,p[0])), g=s("g",{"data-tip":m.model+"\nk "+fint(m.k)+" · log-lik "+fint(m.ll)+"\nAIC "+fint(m.aic)+" · BIC "+fint(m.bic)+"\n"+p[1]+" vs DCM "+(p[0]>0?"+":"")+fint(p[0])},svg);
          s("rect",{x:Math.min(x(0),x(v)),y:p[2],width:Math.max(1.5,Math.abs(x(v)-x(0))),height:11,rx:2,style:"fill:"+(p[1]==="ΔAIC"?"var(--s-c)":"var(--s-b)")},g);
          s("rect",{x:ml,y:p[2]-2,width:w-mr-ml,height:15,"class":"hit"},g); });
      });
    }),
    legend([{label:"ΔAIC",color:"var(--s-c)"},{label:"ΔBIC",color:"var(--s-b)"}])]));
  g2.appendChild(h("div",{},[h("h3",{text:"Triad motif z-scores, (observed − E)/σ"}),
    chart(function(box,w){
      var ml=96, top=26, cw=(w-ml-8)/E.zmodels.length, rh=34, hgt=top+E.motifs.length*rh+8, svg=svgRoot(box,w,hgt,"Heatmap of motif z-scores");
      E.zmodels.forEach(function(m,j){ s("text",{x:ml+cw*j+cw/2,y:16,"text-anchor":"middle","class":"lab",text:m},svg); });
      E.motifs.forEach(function(mo,i){ s("text",{x:ml-8,y:top+i*rh+rh/2+4,"text-anchor":"end","class":"lab",text:mo},svg);
        E.zmodels.forEach(function(m,j){ var z=E.z[i][j], t=Math.min(1,Math.abs(z)/30), c=z>=0?"var(--div-pos)":"var(--div-neg)";
          var g=s("g",{"data-tip":"motif "+mo+(E.motif_names[mo]?" ("+E.motif_names[mo]+")":"")+"\n"+m+": z = "+z+(Math.abs(z)<=3?"\n|z| ≤ 3: explained":"")},svg);
          s("rect",{x:ml+cw*j+1,y:top+i*rh+1,width:cw-2,height:rh-2,rx:3,style:"fill:color-mix(in srgb,"+c+" "+Math.round(t*85)+"%,var(--div-mid))"},g);
          s("text",{x:ml+cw*j+cw/2,y:top+i*rh+rh/2+4,"text-anchor":"middle",style:"fill:"+(t>.55?"#fff":"var(--ink)")+";font-weight:"+(Math.abs(z)<=3?"400":"600"),text:(z>0?"+":"")+z},g); }); });
    })]));
  sec.appendChild(g2);
  sec.appendChild(answer("<b>Type blocks explain the wiring statistics almost completely</b>: BDCM gains about 69,000 nats of log-likelihood over DCM (ΔAIC ≈ −115,000) and brings every triad to |z| ≤ 3. <b>BIC disagrees</b> (ΔBIC +35,537) because ~11,700 extra parameters × ln n<sub>obs</sub> ≈ 14.9 outweigh the gain; a held-out likelihood would settle it. Distance adds 3 nats once types are in."));
  sec.appendChild(dataTable(["model","k","log-lik","AIC","BIC","ΔAIC vs DCM","ΔBIC vs DCM"],E.models.map(function(m){return [m.model,fint(m.k),fint(m.ll),fint(m.aic),fint(m.bic),(m.aic-dcm>0?"+":"")+fint(m.aic-dcm),(m.dbic>0?"+":"")+fint(m.dbic)];})));
  sec.appendChild(h("p",{"class":"note",text:"Weight models given topology (BIC): "+E.weights.map(function(x){return x.model+" "+fint(x.bic);}).join(" · ")+". "+E.mb_r+"."}));
  app.appendChild(sec);
})();

// ---------- E11 readout + decoding ----------
(function(){
  var E=R.e11, sec=panel("e11","E11 · task-sensitive type-level readout","Native vs shuffles on a readout that can see the task","report","Report data",
    "Type-level response-profile correlation with the native reference (95% CI where reported) and linear decoding of scene identity from region population rates.");
  var keys=["native","gentle","strength_matched"];
  var g2=h("div",{"class":"grid2"});
  g2.appendChild(h("div",{},[h("h3",{text:"Type-level profile r"}),chart(function(box,w){
    var ml=Math.min(140,w*.32), mr=16, rowH=40, top=6, n=E.rows.length, hgt=top+n*rowH+40, svg=svgRoot(box,w,hgt,"Forest plot of profile correlation"), x=lin(-0.3,1.0,ml,w-mr);
    xAxis(svg,x,top,top+n*rowH,[-0.25,0,0.25,0.5,0.75,1],function(v){return v.toFixed(2);},"profile r vs native reference",w);
    s("line",{x1:x(0),x2:x(0),y1:top,y2:top+n*rowH,style:"stroke:var(--axis);stroke-width:1.5"},svg);
    E.rows.forEach(function(r,i){ var y0=top+i*rowH+10; s("text",{x:ml-8,y:y0+14,"text-anchor":"end","class":"lab",text:r.region},svg);
      keys.forEach(function(k,j){ var v=r[k], y=y0+j*10, g=s("g",{"data-tip":r.region+" · "+lab(k)+"\nr "+f3(v[0])+(v[1]!=null?"\n95% CI ["+f3(v[1])+", "+f3(v[2])+"]":"\nCI not reported")},svg);
        if(v[1]!=null) s("line",{x1:x(v[1]),x2:x(v[2]),y1:y,y2:y,style:"stroke:"+col(k)+";stroke-width:2"},g);
        s("circle",{cx:x(v[0]),cy:y,r:4,style:"fill:"+col(k)+";stroke:var(--panel);stroke-width:1.5"},g); s("rect",{x:ml,y:y-5,width:w-mr-ml,height:10,"class":"hit"},g); }); });
  }), legend(keys.map(function(k){return {k:k};}))]));
  g2.appendChild(h("div",{},[h("h3",{text:"Scene decoding accuracy (3 scenes)"}),chart(function(box,w){
    var ml=44, mr=12, mt=14, mb=48, hgt=260, svg=svgRoot(box,w,hgt,"Grouped bars of decoding accuracy"), y=lin(0,1,hgt-mb,mt);
    [0,0.25,0.5,0.75,1].forEach(function(v){ s("line",{x1:ml,x2:w-mr,y1:y(v),y2:y(v),style:"stroke:var(--grid)"},svg); s("text",{x:ml-8,y:y(v)+4,"text-anchor":"end",text:v.toFixed(2)},svg); });
    var groups=[["transfer","transfer (train native, test)"],["own_loo","own leave-one-out"]], gw=(w-ml-mr)/2, bw=Math.min(34,gw/5);
    groups.forEach(function(gp,gi){ var cx=ml+gw*gi+gw/2; s("text",{x:cx,y:hgt-mb+18,"text-anchor":"middle","class":"lab",text:gp[1]},svg);
      keys.forEach(function(k,j){ var v=E.decoding[gp[0]][k], bx=cx+(j-1)*(bw+4)-bw/2, g=s("g",{"data-tip":gp[1]+" · "+lab(k)+"\naccuracy "+f3(v)+"\nchance "+f3(E.decoding.chance)},svg);
        s("path",{d:"M"+bx+","+y(0)+"V"+(y(v)+4)+"q0,-4 4,-4h"+(bw-8)+"q4,0 4,4V"+y(0)+"Z",style:"fill:"+col(k)},g);
        s("text",{x:bx+bw/2,y:y(v)-5,"text-anchor":"middle","class":"lab",text:v.toFixed(2)},g); s("rect",{x:bx-2,y:mt,width:bw+4,height:y(0)-mt,"class":"hit"},g); }); });
    s("line",{x1:ml,x2:w-mr,y1:y(E.decoding.chance),y2:y(E.decoding.chance),style:"stroke:var(--ink2);stroke-dasharray:4 3"},svg);
    s("text",{x:w-mr,y:y(E.decoding.chance)-5,"text-anchor":"end","class":"muted",text:"chance 0.33"},svg);
  }), legend(keys.map(function(k){return {k:k};}))]));
  sec.appendChild(g2);
  sec.appendChild(answer("On the onfood scene the native profile CI [0.993, 0.999] and the shuffles' CIs do not overlap: <b>preliminary answer, the shuffles are not equivalent to native</b>. A decoder trained on native wiring reaches 0.80 on new native runs but only 0.33 and 0.40 on the shuffles, while each shuffle is decodable on its own (0.73): the shuffles still carry scene information, in a different code."));
  sec.appendChild(h("p",{"class":"note",text:E.note+" Native's own leave-one-out decoding (0.60) is below the shuffles' (0.73), so own-wiring decodability is not the separating measure. Shuffled-wiring CIs for motor+DN, MB, CX and nearodor were not in the summary, so only points are drawn."}));
  sec.appendChild(dataTable(["region"].concat(keys),E.rows.map(function(r){return [r.region].concat(keys.map(function(k){var v=r[k];return f3(v[0])+(v[1]!=null?" ["+f3(v[1])+", "+f3(v[2])+"]":"");}));})));
  app.appendChild(sec);
})();

// ---------- E13 equivalence ----------
(function(){
  var E=D.e13, found=E&&E.found;
  var sec=panel("e13","E13 · shuffled vs native equivalence test (TOST, typicality)","Is any null rung functionally equivalent to native?",found?"live":"wait",found?"Live data: results/E13_equiv":"Awaiting data",
    "Per rung: 90% CI of Δ = mean(null graph means) − mean(native seeds), Welch SE, against the pre-registered margin ±δ (one-sided for native-referenced metrics). Typicality: native's rank among the m null graph means, with two-sided Monte Carlo p = 2·min(#{g ≤ y₀} + 1, #{g ≥ y₀} + 1)/(m + 1), and the Crawford–Howell single-case t.");
  if(!found){
    sec.classList.add("placeholder");
    sec.appendChild(h("div",{"class":"empty",html:"<b>No E13 data in this build.</b> When <code>results/E13_equiv/runs.csv</code> exists, this panel shows: the equivalence forest (per null rung, Δ with 90% CI against ±δ, verdict pill), native's rank in each null distribution, pilot between-graph and within-graph SDs for setting power, and ensemble diagnostics from <code>graphs.csv</code> (Jaccard to native, plateau flags, spectral radius). Margins come from <code>analysis/delta.json</code>; with no margin the panel reports δ*, the smallest margin that would declare equivalence."}));
    // ghost forest
    sec.appendChild(chart(function(box,w){
      var ml=120, mr=20, rows=["(c) type blocks","BDCM draws","(b) strength","(a) degree"], rowH=32, top=10, hgt=top+rows.length*rowH+40, svg=svgRoot(box,w,hgt,"Placeholder for the equivalence forest plot");
      var x=lin(-0.1,0.1,ml,w-mr);
      s("rect",{x:x(-0.03),y:top,width:x(0.03)-x(-0.03),height:rows.length*rowH,style:"fill:var(--chip)"},svg);
      s("text",{x:x(0),y:top+rows.length*rowH+16,"text-anchor":"middle","class":"muted",text:"−δ   0   +δ   (δ set in prereg; layout only, no data)"},svg);
      rows.forEach(function(r,i){ var y=top+i*rowH+rowH/2; s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"muted",text:r},svg);
        s("line",{x1:ml,x2:w-mr,y1:y,y2:y,style:"stroke:var(--grid);stroke-dasharray:2 4"},svg); });
      s("line",{x1:x(0),x2:x(0),y1:top,y2:top+rows.length*rowH,style:"stroke:var(--axis)"},svg);
    }));
    app.appendChild(sec); return;
  }
  var T=E.tests;
  var meta=h("p",{"class":"note",text:E.n_rows+" rows · "+(E.first_ts||"?")+" to "+(E.last_ts||"?")+" · git "+(E.git_shas.join(", ")||"n/a")+" · α = "+E.alpha+" · margins loaded: "+E.deltas_loaded+(E.deltas_loaded?"":" (δ unset: showing δ* only)")});
  sec.appendChild(meta);
  function uniq(a){ var o=[]; a.forEach(function(v){ if(o.indexOf(v)<0) o.push(v); }); return o; }
  var keyOf=function(t){return [t.circuit,t.scenario,t.metric,t.region].join(" | ");};
  var keys=uniq(T.map(keyOf));
  var sel=h("select",{id:"e13-sel"}); keys.forEach(function(k){ sel.appendChild(h("option",{value:k,text:k})); });
  sec.appendChild(h("div",{"class":"ctl"},[h("label",{"for":"e13-sel",text:"circuit | scenario | metric | region"}),sel]));
  var host=h("div",{style:"display:grid;gap:14px"}); sec.appendChild(host);
  function pill(t){
    if(t.reading==null) return h("span",{"class":"pill none",text:t.ci90?"δ unset · δ* "+f3(t.noninf?t.delta_star_noninf:t.delta_star):"too few graphs"});
    var cls=t.reading.indexOf("equivalent")===0?"ok":t.reading.indexOf("trivially")>=0?"ok":t.reading==="practically different"?"bad":"mid";
    return h("span",{"class":"pill "+cls,text:(cls==="ok"?"✓ ":cls==="bad"?"✕ ":"? ")+t.reading});
  }
  function draw(){
    host.innerHTML=""; var rows=T.filter(function(t){return keyOf(t)===sel.value;});
    var all=[]; rows.forEach(function(t){ if(t.ci90) all.push(t.ci90[0],t.ci90[1]); if(t.delta!=null) all.push(-t.delta,t.delta); });
    var ext=Math.max(0.01,Math.max.apply(null,all.map(Math.abs).concat([0])))*1.15;
    host.appendChild(chart(function(box,w){
      var ml=Math.min(150,w*.3), mr=16, rowH=36, top=10, hgt=top+rows.length*rowH+40, svg=svgRoot(box,w,hgt,"Equivalence forest plot"), x=lin(-ext,ext,ml,w-mr);
      var d=rows.length&&rows[0].delta;
      if(d!=null) s("rect",{x:x(-d),y:top,width:x(d)-x(-d),height:rows.length*rowH,style:"fill:color-mix(in srgb,var(--good) 12%,transparent)"},svg);
      xAxis(svg,x,top,top+rows.length*rowH,ticks(-ext,ext,6),function(v){return (+v).toFixed(3);},"Δ = null − native"+(d!=null?" · shaded = ±δ ("+d+")":""),w);
      s("line",{x1:x(0),x2:x(0),y1:top,y2:top+rows.length*rowH,style:"stroke:var(--axis);stroke-width:1.5"},svg);
      rows.forEach(function(t,i){ var y=top+i*rowH+rowH/2; s("text",{x:ml-10,y:y+4,"text-anchor":"end","class":"lab",text:t.null+" (m="+t.m+")"},svg);
        if(!t.ci90) return;
        var g=s("g",{"data-tip":t.null+"\nΔ "+fs(t.diff,4)+"  SE "+f3(t.se)+"  df "+(t.df||0).toFixed(1)+"\n90% CI ["+fs(t.ci90[0],4)+", "+fs(t.ci90[1],4)+"]\n95% CI ["+fs(t.ci95[0],4)+", "+fs(t.ci95[1],4)+"]\np superiority "+f3(t.p_sup)+(t.p_tost!=null?"\np "+(t.noninf?"non-inferiority":"TOST")+" "+f3(t.p_tost):"")+"\nδ* "+f3(t.noninf?t.delta_star_noninf:t.delta_star)},svg);
        s("line",{x1:x(t.ci90[0]),x2:x(t.ci90[1]),y1:y,y2:y,style:"stroke:var(--ink);stroke-width:2.5"},g);
        s("line",{x1:x(t.ci95[0]),x2:x(t.ci95[1]),y1:y,y2:y,style:"stroke:var(--ink2);stroke-width:1"},g);
        s("circle",{cx:x(t.diff),cy:y,r:5,style:"fill:var(--ink);stroke:var(--panel);stroke-width:2"},g);
        s("rect",{x:ml,y:y-rowH/2,width:w-mr-ml,height:rowH,"class":"hit"},g); });
    }));
    host.appendChild(table(["null","m graphs","native mean","null mean","Δ","90% CI","δ","test","verdict","native rank","p rank (min)","Crawford–Howell p","r(metric, Jaccard)"],
      rows.map(function(t){ return [t.null,t.m,f3(t.native_mean),f3(t.null_mean),t.diff!=null?fs(t.diff,4):"n/a",t.ci90?"["+fs(t.ci90[0],4)+", "+fs(t.ci90[1],4)+"]":"n/a",t.delta!=null?t.delta:"unset",t.noninf?"non-inferiority":"TOST",pill(t),
        t.rank!=null?t.rank+" of "+(t.m+1):"n/a",t.p_rank!=null?f3(t.p_rank)+" ("+f3(t.p_rank_min)+")":"n/a",t.ch_p!=null?f3(t.ch_p):"n/a",t.jaccard_r!=null?f3(t.jaccard_r):"n/a"]; }),["","num","num","num","num","num","num","mono","mono","num","num","num","num"]));
    // rank histograms
    host.appendChild(h("h3",{text:"Native's position in each null ensemble (graph means)"}));
    var gridR=h("div",{"class":"grid2"}); host.appendChild(gridR);
    rows.forEach(function(t){ if(!t.graph_means.length||t.native_mean==null) return;
      gridR.appendChild(h("div",{},[h("div",{"class":"eyebrow",text:t.null+" · m = "+t.m}),chart(function(box,w){
        var vals=t.graph_means.concat([t.native_mean]), lo=Math.min.apply(null,vals), hi=Math.max.apply(null,vals), pad=(hi-lo||0.01)*0.1; lo-=pad; hi+=pad;
        var nb=Math.min(20,Math.max(5,Math.round(Math.sqrt(t.m)*2))), bins=new Array(nb).fill(0); t.graph_means.forEach(function(v){ bins[Math.min(nb-1,Math.floor((v-lo)/(hi-lo)*nb))]++; });
        var hgt=130, mb=30, svg=svgRoot(box,w,hgt,"Histogram of null graph means"), x=lin(lo,hi,10,w-10), mxb=Math.max.apply(null,bins), y=lin(0,mxb,hgt-mb,10), bw=(w-20)/nb;
        bins.forEach(function(c,i){ if(!c) return; var g=s("g",{"data-tip":c+" graph(s) in ["+(lo+i*(hi-lo)/nb).toFixed(4)+", "+(lo+(i+1)*(hi-lo)/nb).toFixed(4)+")"},svg);
          s("rect",{x:10+i*bw+1,y:y(c),width:Math.max(1,bw-2),height:y(0)-y(c),rx:2,style:"fill:var(--s-b)"},g); });
        s("line",{x1:x(t.native_mean),x2:x(t.native_mean),y1:6,y2:hgt-mb,style:"stroke:var(--s-real);stroke-width:2"},svg);
        s("text",{x:x(t.native_mean),y:hgt-mb+14,"text-anchor":"middle","class":"lab",text:"native "+f3(t.native_mean)},svg);
        s("text",{x:10,y:hgt-4,"class":"muted",text:"rank "+t.rank+" of "+(t.m+1)+" · p "+f3(t.p_rank)},svg);
      })]));
    });
  }
  sel.addEventListener("change",draw); draw();
  // pilot SDs
  var P=E.pilot;
  sec.appendChild(h("h3",{text:"Variance components (pilot: use these for power, never to move δ)"}));
  sec.appendChild(table(["circuit","scenario","metric","region","condition","graphs","runs","mean","between-graph SD σ_G","within-graph SD σ_ε","ICC"],
    P.map(function(p){return [p.circuit,p.scenario,p.metric,p.region,p.null,p.m,p.seeds,f3(p.mean),p.sd_between!=null?p.sd_between.toFixed(4):"n/a",p.sd_within!=null?p.sd_within.toFixed(4):"n/a",p.icc!=null?f3(p.icc):"n/a"];}),
    ["","mono","mono","mono","mono","num","num","num","num","num","num"]));
  if(E.diagnostics.length){
    sec.appendChild(h("h3",{text:"Null ensemble diagnostics (graphs.csv)"}));
    sec.appendChild(table(["null","circuit","graphs","Jaccard mean","Jaccard max","plateau flag","spectral radius","eff. edges","E mass","I mass"],
      E.diagnostics.map(function(g){return [g.null,g.circuit,g.graphs,f3(g.jaccard_mean),f3(g.jaccard_max),g.plateau_frac!=null?Math.round(g.plateau_frac*100)+"%":"n/a",f3(g.spectral_radius_mean),fint(g.eff_edges_mean),f3(g.E_mass_mean),f3(g.I_mass_mean)];})));
  }
  sec.appendChild(h("p",{"class":"note",text:"Monte Carlo rank p has floor 2/(m+1): it cannot reach 0.05 below m = 39 two-sided. Rank and Crawford–Howell tests assume exchangeable, independent draws, so read them only for mixed chains or BDCM draws."}));
  app.appendChild(sec);
})();

// ---------- live runs explorer ----------
(function(){
  var L=D.runs, found=L&&L.found&&L.rows&&L.rows.length;
  var sec=panel("live","results/autoresearch/runs.jsonl","Live run log explorer",found?"live":"wait",found?"Live data":"Not in this build",
    found?("Pick any two numeric fields from the log. "+L.n_total+" records"+(L.n_total>L.n_embedded?" (latest "+L.n_embedded+" embedded)":"")+(L.bad_lines?" · "+L.bad_lines+" unparseable lines skipped":"")+(L.last_ts?" · latest "+L.last_ts:"")+"."):null);
  if(!found){ sec.classList.add("placeholder"); sec.appendChild(h("div",{"class":"empty",html:"No <code>runs.jsonl</code> was read for this build. On the VM, run <code>python scripts/dashboard/build_dashboard.py</code> from the repo root and every record appears here, flattened, with a scatter explorer and a table."})); app.appendChild(sec); return; }
  var rows=L.rows, num=L.numeric, cat=L.categorical;
  function pick(list,res,fb){ for(var i=0;i<res.length;i++){ for(var j=0;j<list.length;j++) if(res[i].test(list[j])) return list[j]; } return fb; }
  var st={x:pick(num,[/edge|moved|frac|sweep/i,/seed/i],num[0]), y:pick(num,[/acc|^r$|_r$|score|motor|MB/i],num[1]||num[0]), c:pick(cat,[/cond|null|rung|config/i,/exp/i],cat[0]||""), e:""};
  function selEl(id,label,opts,val,allowNone){ var sl=h("select",{id:id}); if(allowNone) sl.appendChild(h("option",{value:"",text:"(none)"})); opts.forEach(function(o){ var op=h("option",{value:o,text:o}); if(o===val) op.selected=true; sl.appendChild(op); }); return [h("label",{"for":id,text:label}),sl]; }
  var xs=selEl("lx","x",num,st.x), ys=selEl("ly","y",num,st.y), cs=selEl("lc","colour",cat,st.c,true);
  var es=L.exp_col?selEl("le","experiment",L.experiments,"",true):null;
  var ctl=h("div",{"class":"ctl"},[xs[0],xs[1],ys[0],ys[1],cs[0],cs[1]].concat(es?[es[0],es[1]]:[]));
  sec.appendChild(ctl); var host=h("div"); sec.appendChild(host);
  [xs[1],ys[1],cs[1]].concat(es?[es[1]]:[]).forEach(function(el){ el.addEventListener("change",function(){ st.x=xs[1].value; st.y=ys[1].value; st.c=cs[1].value; st.e=es?es[1].value:""; draw(); }); });
  function draw(){
    host.innerHTML="";
    var sub=rows.filter(function(r){ return (!st.e||String(r[L.exp_col])===st.e) && typeof r[st.x]==="number" && typeof r[st.y]==="number"; });
    var levels=[]; if(st.c){ var cnt={}; sub.forEach(function(r){ var k=String(r[st.c]); cnt[k]=(cnt[k]||0)+1; }); levels=Object.keys(cnt).sort(function(a,b){return cnt[b]-cnt[a];}); }
    var shown=levels.slice(0,7); function colr(r){ if(!st.c) return "var(--s-b)"; var i=shown.indexOf(String(r[st.c])); return i<0?"var(--s-a)":"var("+CAT[i]+")"; }
    if(!sub.length){ host.appendChild(h("div",{"class":"empty",text:"No records have both fields as numbers."})); return; }
    host.appendChild(chart(function(box,w){
      var ml=56, mr=14, mt=10, mb=44, hgt=320, svg=svgRoot(box,w,hgt,"Scatter of run log fields");
      var xv=sub.map(function(r){return r[st.x];}), yv=sub.map(function(r){return r[st.y];});
      var x0=Math.min.apply(null,xv), x1=Math.max.apply(null,xv), y0=Math.min.apply(null,yv), y1=Math.max.apply(null,yv);
      if(x0===x1){x0-=1;x1+=1;} if(y0===y1){y0-=1;y1+=1;} var px=(x1-x0)*.05, py=(y1-y0)*.06;
      var x=lin(x0-px,x1+px,ml,w-mr), y=lin(y0-py,y1+py,hgt-mb,mt);
      ticks(y0-py,y1+py,5).forEach(function(v){ s("line",{x1:ml,x2:w-mr,y1:y(v),y2:y(v),style:"stroke:var(--grid)"},svg); s("text",{x:ml-8,y:y(v)+4,"text-anchor":"end",text:+v.toPrecision(3)},svg); });
      ticks(x0-px,x1+px,6).forEach(function(v){ s("text",{x:x(v),y:hgt-mb+16,"text-anchor":"middle",text:+v.toPrecision(3)},svg); });
      s("text",{x:(ml+w-mr)/2,y:hgt-8,"text-anchor":"middle","class":"muted",text:st.x},svg);
      s("text",{x:ml,y:mt+2,"class":"muted",text:st.y},svg);
      sub.forEach(function(r){ var tipTxt=[st.x+" "+r[st.x],st.y+" "+r[st.y]].concat(st.c?[st.c+" "+r[st.c]]:[]).concat(L.exp_col&&st.c!==L.exp_col?[L.exp_col+" "+r[L.exp_col]]:[]).join("\n");
        var g=s("g",{"data-tip":tipTxt},svg); s("circle",{cx:x(r[st.x]),cy:y(r[st.y]),r:4,style:"fill:"+colr(r)+";stroke:var(--panel);stroke-width:1.2;opacity:.9"},g); s("circle",{cx:x(r[st.x]),cy:y(r[st.y]),r:9,"class":"hit"},g); });
    }));
    if(st.c) host.appendChild(legend(shown.map(function(l,i){return {label:l,color:"var("+CAT[i]+")"};}).concat(levels.length>7?[{label:"other ("+(levels.length-7)+")",color:"var(--s-a)"}]:[])));
    var cols=L.columns.slice(0,14), last=sub.slice(-60).reverse();
    var d=h("details",{},[h("summary",{text:"Latest "+last.length+" records ("+cols.length+" of "+L.columns.length+" fields)"})]);
    d.appendChild(table(cols,last.map(function(r){return cols.map(function(c){var v=r[c]; return typeof v==="number"?+v.toPrecision(5):v;});}),cols.map(function(){return "mono";})));
    host.appendChild(d);
  }
  draw(); app.appendChild(sec);
})();

app.appendChild(h("footer",{html:"Report panels transcribe the numbers in the Nov 10 progress report and the E11 summary; nothing is interpolated. Live panels are computed by <code>scripts/dashboard/build_dashboard.py</code> from the repo's results files at build time."}));
})();
</script>"""

if __name__ == "__main__":
    sys.exit(main())
