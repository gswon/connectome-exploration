"""Surrogate family v2 for the browser model (site/surrogates.html, sections 4-6).

All surrogates act on the effective graph (w >= 6, the LIF minSyn gate); edges below it are inert
in the model and stay fixed. Writes, aligned with graph_w3.bin's CSR (sorted by pre, post):

  site/public/data/nulls/<name>.u16       weights   (weight conditions)
  site/public/data/nulls/<name>.dst.u32   targets   (topology conditions only; rows keep their
                                                     source, so indptr is unchanged)
  site/public/data/nulls/surrogates.json  per condition: question, invariants, motif census

usage: 09_export_surrogates.py [--sweeps 16] [--rewire-sweeps 8] [--seed 11] [--only name,...]
"""
import argparse
import importlib.util
import json
import time

import numpy as np

from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.nulls import StrengthSampler, rewire_equal_weight
from mcns_nulls.surrogates import (MIN_EFFECTIVE, binary_equal, edge_motifs, global_permutation, homologue_sigma,
                                   motif_census, motif_class, rewire_reciprocity, type_mean, type_pair_factors)

DATA = PROJECT / "site/public/data"
OUT = DATA / "nulls"
_spec = importlib.util.spec_from_file_location("export04", PROJECT / "scripts/04_export_browser_nulls.py")
export04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export04)

QUESTIONS = {
    "global": "S0 (Shiu et al. 2024 control): does weight placement matter at all?",
    "binary": "Magnitudes (FlyGM 'unweighted'): do synapse counts matter beyond the effective wiring diagram?",
    "strength6": "S2 on the effective graph: does allocation below the superclass level matter, with every neuron's effective in/out strength by sign exact?",
    "motif": "Weight-motif coupling: S2 plus totals per motif class (reciprocal x feed-forward-triangle bin). Native vs this asks whether allocation matters beyond how strongly reciprocal and triangle-embedded edges are weighted.",
    "typepair": "S3: does individual-neuron allocation matter beyond the cell-type wiring diagram?",
    "typemean": "S4: the type-level mean-field connectome (deterministic).",
    "variability": "S5: a plausible other fly, type-pair strengths jittered by the measured left/right spread.",
    "rewire": "Topology (FlyGM degree-preserving rewiring, strength-exact): does who-connects-to-whom matter? Destroys reciprocity and triangles.",
    "rewirerecip": "Topology, motif-aware: as rewire but the dyad census (mutual pairs) is kept exactly.",
}
TOPOLOGY = {"rewire", "rewirerecip"}


def read_types(meta, n):
    t = meta["types"]
    names = [x if x else f"__untyped_{i}" for i, x in enumerate(t)]
    _, code = np.unique(np.asarray(names), return_inverse=True)
    nb = np.fromfile(DATA / "neurons.bin", np.uint8)
    o = 8 + n * 8 + n * 12 + n * 4 * 2 + n * 2
    side = nb[o + 2 * n:o + 3 * n].astype(np.int64)
    return code.astype(np.int64), side


def strata(*keys):
    k = np.zeros(len(keys[0]), np.int64)
    for x in keys:
        k = k * (int(x.max()) + 1) + x
    return np.unique(k, return_inverse=True)[1].astype(np.int64)


def mcmc(src, dst, w, live, stratum, sweeps, seed):
    """Strength MCMC on the effective edges only (lower bound MIN_EFFECTIVE); others fixed."""
    e = np.flatnonzero(live)
    st = stratum[e].copy()
    st[src[e] == dst[e]] = -1
    sub, stats = StrengthSampler(src[e], dst[e], st, MIN_EFFECTIVE).run(w[e], int(sweeps * len(e)), seed)
    out = w.copy()
    out[e] = sub
    return out, stats


def invariants(src, dst, w, live, null_dst, null_w, sign, n, groups):
    """Effective (post-gate) strength errors by sign, plus group-total errors for named groups."""
    live2 = null_w >= MIN_EFFECTIVE
    res = {}
    for name, (s_n, d_n, w_n, l_n) in {"native": (src, dst, w, live), "null": (src, null_dst, null_w, live2)}.items():
        ks = sign[s_n[l_n]]
        res[name] = (np.bincount(s_n[l_n] * 4 + ks, w_n[l_n], n * 4), np.bincount(d_n[l_n] * 4 + ks, w_n[l_n], n * 4))
    rel = lambda a, b: np.abs(a - b)[a > 50] / a[a > 50]
    out = {"effective_edges_native": int(live.sum()), "effective_edges_null": int(live2.sum()),
           "out_strength_rel_err_p50": float(np.median(rel(res["native"][0], res["null"][0]))),
           "out_strength_rel_err_p90": float(np.quantile(rel(res["native"][0], res["null"][0]), 0.9)),
           "in_strength_rel_err_p50": float(np.median(rel(res["native"][1], res["null"][1]))),
           "in_strength_rel_err_p90": float(np.quantile(rel(res["native"][1], res["null"][1]), 0.9)),
           "edges_weight_changed_frac": float((null_w[live] != w[live]).mean()),
           "edges_rewired_frac": float((null_dst[live] != dst[live]).mean())}
    for gname, g in groups.items():
        a = np.bincount(g[live], w[live]); b = np.bincount(g[live2 & live], null_w[live2 & live], len(a))
        out[f"{gname}_total_max_rel_err"] = float((np.abs(a - b)[a > 0] / a[a > 0]).max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", type=float, default=16)
    ap.add_argument("--rewire-sweeps", type=float, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    want = lambda name: not only or name in only

    cfg = load_config()
    meta, src, dst, w, nt, sc = export04.read_browser_graph()
    src, dst, w = src.astype(np.int64), dst.astype(np.int64), w.astype(np.int64)
    n = int(meta["N"])
    sign_of = dict(cfg["sign_map"], unknown=cfg["missing_nt_sign"])
    sign_names = sorted(set(sign_of.values()))
    node_sign = np.array([sign_names.index(sign_of[x]) for x in meta["nts"]], np.int64)[nt]
    tcode, side = read_types(meta, n)
    live = w >= MIN_EFFECTIVE
    sgn, scs, scd = node_sign[src], sc[src].astype(np.int64), sc[dst].astype(np.int64)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    recip, ff = edge_motifs(src, dst, live, n)
    mclass = motif_class(recip, ff)
    super_st = strata(sgn, scs, scd)
    type_st = strata(sgn, tcode[src], tcode[dst])
    motif_st = strata(sgn, scs, scd, mclass)
    groups = {"superclass_block": super_st, "type_pair": type_st, "motif_class_block": motif_st}
    summary = {"source": "graph_w3.bin (MaleCNS v1.0, w>=3); surrogates act on w>=6 (minSyn)", "min_effective": MIN_EFFECTIVE,
               "seed": args.seed, "sweeps": args.sweeps, "rewire_sweeps": args.rewire_sweeps,
               "strata": {k: int(v.max() + 1) for k, v in groups.items()},
               "census": {"native": motif_census(src, dst, w, live, n)}, "conditions": {}}
    print(json.dumps(summary["census"]["native"]), flush=True)
    OUT.mkdir(exist_ok=True)

    def emit(name, nw, nd=None, extra=None):
        nd = dst if nd is None else nd
        if nw.max() > 65535:
            raise OverflowError(name)
        if name in TOPOLOGY:   # weights travel with their edges: the browser reuses the native vector
            nd.astype(np.uint32).tofile(OUT / f"{name}.dst.u32")
        else:
            nw.astype(np.uint16).tofile(OUT / f"{name}.u16")
        l2 = nw >= MIN_EFFECTIVE
        summary["census"][name] = motif_census(src, nd, nw, l2, n)
        summary["conditions"][name] = {"question": QUESTIONS[name], "topology": name in TOPOLOGY,
                                       "invariants": invariants(src, dst, w, live, nd, nw, node_sign, n, groups), **(extra or {})}
        print(name, round(time.time() - t0), json.dumps(summary["conditions"][name]["invariants"]),
              json.dumps(summary["census"][name]), flush=True)

    if want("global"):
        emit("global", global_permutation(w, live, rng))
    if want("binary"):
        emit("binary", binary_equal(w, live))
    if want("typemean"):
        emit("typemean", type_mean(w, live, type_st, rng))
    if want("variability"):
        sigma, npairs = homologue_sigma(src, dst, w, live, tcode, tcode, side)
        emit("variability", type_pair_factors(w, live, type_st, sigma, rng), extra={"sigma": sigma, "homologue_pairs": npairs})
    for name, st in [("strength6", super_st), ("typepair", type_st), ("motif", motif_st)]:
        if want(name):
            nw, stats = mcmc(src, dst, w, live, st, args.sweeps, args.seed)
            emit(name, nw, extra={"moves": {k: v for k, v in stats.items() if "moved" in k or k == "frozen_pick"}})
    steps = lambda: int(args.rewire_sweeps * live.sum())
    if want("rewire"):
        e = np.flatnonzero(live)
        st = super_st[e].copy()
        st[src[e] == dst[e]] = -1
        sub, stats = rewire_equal_weight(src[e], dst[e], w[e], st, steps(), args.seed)
        nd = dst.copy(); nd[e] = sub
        emit("rewire", w, nd, extra={"moves": stats})
    if want("rewirerecip"):
        nd, stats = rewire_reciprocity(src, dst, w, super_st, live & (src != dst), n, steps(), args.seed)
        emit("rewirerecip", w, nd, extra={"moves": dict(zip(["tried", "skipped_reciprocal", "swapped"], stats.tolist()))})

    path = OUT / "surrogates.json"
    if only and path.exists():   # partial rerun: merge into the existing summary
        old = json.loads(path.read_text())
        old["census"].update(summary["census"]); old["conditions"].update(summary["conditions"])
        summary = {**summary, "census": old["census"], "conditions": old["conditions"]}
    summary["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
