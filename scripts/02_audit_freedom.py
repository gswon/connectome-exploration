"""How much freedom do fixed-support, strength-preserving weight nulls have? (protocol §3, §5)

For each block scheme: per-stratum edges, cycle-space dimension, 2-core (movable upper
bound) edges and mass. Writes results/freedom/<scheme>.csv and results/freedom/summary.json.
"""
import json
import sys
import time

from mcns_nulls.diagnostics import freedom
from mcns_nulls.graph import BLOCK_SCHEMES, PROJECT, edge_strata, load_config, load_graph, node_blocks


def summarize(df, total_edges, total_mass):
    small = df.edges < 10
    return {
        "strata": int(len(df)),
        "edges": int(df.edges.sum()),
        "strata_with_zero_cycle_dim": int((df.cycle_dim == 0).sum()),
        "strata_under_10_edges": int(small.sum()),
        "edges_in_strata_under_10": int(df.edges[small].sum()),
        "total_cycle_dim": int(df.cycle_dim.sum()),
        "cycle_dim_per_edge": float(df.cycle_dim.sum() / max(df.edges.sum(), 1)),
        "core_edge_frac": float(df.core_edges.sum() / max(df.edges.sum(), 1)),
        "core_mass_frac": float(df.core_mass.sum() / max(df.mass.sum(), 1)),
        "frozen_edges_outside_core": int(df.edges.sum() - df.core_edges.sum()),
        "share_of_all_edges": float(df.edges.sum() / total_edges),
        "share_of_all_mass": float(df.mass.sum() / total_mass),
    }


def main(config_path=None):
    cfg = load_config(config_path)
    g = load_graph(cfg)
    out = PROJECT / "results/freedom"
    out.mkdir(parents=True, exist_ok=True)
    total_mass = float(g.weight.sum())
    summary = {"lower_bound": cfg["lower_bound"], "autapse_policy": cfg["autapse_policy"], "schemes": {}}
    for scheme in BLOCK_SCHEMES:
        t0 = time.time()
        block, names = node_blocks(g, scheme)
        stratum, table = edge_strata(g, block, names, cfg["autapse_policy"])
        df = table.merge(freedom(g.src, g.dst, stratum, g.weight, cfg["lower_bound"]), on="stratum")
        df.sort_values("edges", ascending=False).to_csv(out / f"{scheme}.csv", index=False)
        s = summarize(df, g.n_edges, total_mass)
        s["by_sign"] = {sign: summarize(d, g.n_edges, total_mass) for sign, d in df.groupby("sign")}
        s["seconds"] = round(time.time() - t0, 1)
        summary["schemes"][scheme] = s
        print(scheme, json.dumps({k: v for k, v in s.items() if k != "by_sign"}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
