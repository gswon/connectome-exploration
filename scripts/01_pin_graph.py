"""Pin inputs (hashes, counts) and summarize sign/block composition of the Traced cohort graph.

Writes results/graph-manifest.json. Read-only with respect to data/.

The cross-check against the prior FlyWire audit needs config paths.prior_graph_audit
(results/graph-audit.json), which lives outside this repo. If it is absent the manifest
records the cross-check as null instead of failing.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from mcns_nulls.graph import PROJECT, edge_strata, load_config, load_graph, node_blocks, resolve, sha256


def main(config_path=None):
    cfg = load_config(config_path)
    t0 = time.time()
    g = load_graph(cfg)
    audit = resolve(cfg, "prior_graph_audit")
    prior = json.loads(audit.read_text()) if audit.exists() else None

    n_sign = len(g.sign_names)
    sign_src = g.node_sign[g.src]
    by_sign = pd.DataFrame({"sign": g.sign_names,
                            "neurons": np.bincount(g.node_sign, minlength=n_sign),
                            "edges": np.bincount(sign_src, minlength=n_sign),
                            "synapses": np.bincount(sign_src, g.weight.astype(np.float64), n_sign).astype(np.int64)})
    block, block_names = node_blocks(g, cfg["block_scheme"])
    stratum, table = edge_strata(g, block, block_names, cfg["autapse_policy"])

    manifest = {
        "dataset": cfg["dataset"],
        "cohort": cfg["cohort"],
        "inputs": {k: {"path": str(resolve(cfg, k)), "sha256": sha256(resolve(cfg, k))}
                   for k in ["edges", "annotations", "neurotransmitters"]},
        "raw_edges_sha256_from_prior_audit": prior["source_sha256"] if prior else None,
        "neurons": g.n_nodes,
        "edges": g.n_edges,
        "synapses": int(g.weight.sum()),
        "autapses": int((g.src == g.dst).sum()),
        "matches_prior_audit": {"neurons": g.n_nodes == prior["neuron_count"],
                                "edges": g.n_edges == prior["retained_rows"],
                                "synapses": int(g.weight.sum()) == prior["retained_synapses"]}
        if prior else None,
        "prior_audit_path": str(audit) if prior else f"absent: {audit}",
        "weight_quantiles": dict(zip(["p50", "p90", "p99", "max"],
                                     np.quantile(g.weight, [0.5, 0.9, 0.99, 1.0]).tolist())),
        "frac_edges_weight_1": float((g.weight == 1).mean()),
        "nt_neuron_counts": {str(k): int(v) for k, v in pd.Series(g.node_nt).value_counts().items()},
        "sign_map": cfg["sign_map"],
        "sign_assumptions": cfg["sign_assumptions"],
        "by_source_sign": by_sign.to_dict(orient="records"),
        "block_scheme": cfg["block_scheme"],
        "n_blocks": len(block_names),
        "n_strata": len(table),
        "seconds": round(time.time() - t0, 1),
    }
    out = PROJECT / "results/graph-manifest.json"
    out.write_text(json.dumps(manifest, indent=2, default=int) + "\n")
    print(json.dumps({k: manifest[k] for k in ["neurons", "edges", "synapses", "matches_prior_audit",
                                               "by_source_sign", "n_strata", "seconds"]}, indent=2, default=int))


if __name__ == "__main__":
    main(*sys.argv[1:])
