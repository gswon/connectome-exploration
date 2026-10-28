"""Full-graph pilot of W-strength (MCMC) and W-histogram nulls with invariant and dose checks.

Two independent chains start from native; at each checkpoint (cumulative sweeps, one sweep
= n_edges proposals) record actual perturbation, a slow summary statistic, and the distance
between chains. Plateaued traces and chain-to-chain distance near native-to-chain distance
are necessary (not sufficient) signs of mixing. Writes results/pilot/<scheme>/.

usage: 03_pilot_nulls.py [--scheme superclass] [--sweeps 0.25 1 4 16] [--chains 2] [--seed 1000]
"""
import argparse
import json
import time

import numpy as np

from mcns_nulls.diagnostics import check_invariants, perturbation, strength_errors
from mcns_nulls.graph import PROJECT, edge_strata, load_config, load_graph, node_blocks
from mcns_nulls.nulls import StrengthSampler, histogram_shuffle


def heavy_retention(native, null, top=0.01):
    """Share of native mass on the heaviest `top` fraction of edges that is still there."""
    k = max(1, int(len(native) * top))
    idx = np.argpartition(native, -k)[-k:]
    return float(null[idx].sum() / native[idx].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--sweeps", type=float, nargs="+", default=[0.25, 1, 4, 16])
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--save", action="store_true", help="save final null weights (.npz)")
    args = ap.parse_args()

    cfg = load_config()
    scheme = args.scheme or cfg["block_scheme"]
    g = load_graph(cfg)
    block, names = node_blocks(g, scheme)
    stratum, _ = edge_strata(g, block, names, cfg["autapse_policy"])
    out = PROJECT / "results/pilot" / scheme
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    sampler = StrengthSampler(g.src, g.dst, stratum, cfg["lower_bound"])
    report = {"scheme": scheme, "n_edges": g.n_edges, "seed": args.seed,
              "index_seconds": round(time.time() - t0, 1), "chains": [], "cross_chain": []}
    print("index built", report["index_seconds"], "s", flush=True)

    states = [g.weight.copy() for _ in range(args.chains)]
    done = 0.0
    for ci, sweeps in enumerate(args.sweeps):
        steps = int((sweeps - done) * g.n_edges)
        for c in range(args.chains):
            t = time.time()
            states[c], stats = sampler.run(states[c], steps, seed=args.seed + 1000 * c + ci)
            row = {"chain": c, "sweeps": sweeps, "seconds": round(time.time() - t, 1), **stats,
                   **perturbation(g.weight, states[c]),
                   "heavy1pct_retention": heavy_retention(g.weight, states[c])}
            report["chains"].append(row)
            print(json.dumps(row), flush=True)
        if args.chains > 1:
            cross = perturbation(states[0], states[1])
            report["cross_chain"].append({"sweeps": sweeps, "l1_rel_between_chains": cross["l1_rel"],
                                          "log_weight_corr_between_chains": cross["log_weight_corr"]})
        done = sweeps

    report["invariants"] = [check_invariants(g.src, g.dst, stratum, g.weight, s, g.node_sign, block,
                                             cfg["lower_bound"]) for s in states]

    hist = histogram_shuffle(g.weight, stratum, np.random.default_rng(args.seed))
    report["histogram"] = {**perturbation(g.weight, hist),
                           "heavy1pct_retention": heavy_retention(g.weight, hist),
                           "invariants": check_invariants(g.src, g.dst, stratum, g.weight, hist,
                                                          g.node_sign, block, cfg["lower_bound"]),
                           "strength_errors": strength_errors(g.src, g.dst, g.weight, hist, g.node_sign,
                                                              g.sign_names).to_dict(orient="records")}
    report["strength_null_strength_errors"] = strength_errors(
        g.src, g.dst, g.weight, states[0], g.node_sign, g.sign_names).to_dict(orient="records")

    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.save:
        nulls = PROJECT / "results/nulls" / scheme
        nulls.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(nulls / f"seed{args.seed}.npz", native=g.weight, histogram=hist,
                            **{f"strength_chain{c}": s for c, s in enumerate(states)})
    print(json.dumps({"invariants": report["invariants"], "cross_chain": report["cross_chain"],
                      "histogram": {k: v for k, v in report["histogram"].items() if k != "strength_errors"}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
