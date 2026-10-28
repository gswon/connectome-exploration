"""Detailed change report between a native network and a null (reweighted and/or rewired).

Edges are matched on (pre, post); an edge present in only one network is 'removed' or 'added'.
Outputs (all keyed by bodyId, so they can be joined with any annotation table):
  edges    every connection whose count differs: pre/post bodyId+type, sign, native, null, delta, status
  neurons  per neuron: in/out strength by source sign and in/out degree (native, null, delta),
           number of partners changed, L1 of its out/in changes, biggest gain/loss partner
  blocks   per (sign, src block, dst block): connections, synapses native/null, edges changed, L1
  summary  totals, invariant violations, weight-distribution shift, top gains/losses
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _align(n, src0, dst0, w0, src1, dst1, w1):
    k0 = src0.astype(np.int64) * n + dst0
    k1 = src1.astype(np.int64) * n + dst1
    for name, k in (("native", k0), ("null", k1)):
        if len(np.unique(k)) != len(k):
            raise ValueError(f"duplicate (pre, post) pairs in the {name} network")
    keys = np.union1d(k0, k1)
    a = np.zeros(len(keys), np.int64)
    b = np.zeros(len(keys), np.int64)
    a[np.searchsorted(keys, k0)] = w0
    b[np.searchsorted(keys, k1)] = w1
    return keys // n, keys % n, a, b


def _per_node(node, key, n_keys, w, n):
    return np.bincount(node * n_keys + key, w.astype(np.float64), n * n_keys).reshape(n, n_keys)


def change_report(net, null_weight, null_src=None, null_dst=None, block_scheme="superclass", top=50):
    n, sign = net.n, net.node_sign
    s1 = net.src if null_src is None else null_src
    d1 = net.dst if null_dst is None else null_dst
    pre, post, a, b = _align(n, net.src, net.dst, net.weight, s1, d1, null_weight)
    delta = b - a
    ns = len(net.sign_names)
    sp = sign[pre].astype(np.int64)
    nodes = net.nodes

    status = np.where(a == 0, "added", np.where(b == 0, "removed", np.where(delta != 0, "reweighted", "same")))
    ch = delta != 0
    edges = pd.DataFrame({
        "pre_bodyId": nodes.bodyId.to_numpy()[pre[ch]], "post_bodyId": nodes.bodyId.to_numpy()[post[ch]],
        "pre_type": nodes.type.to_numpy()[pre[ch]], "post_type": nodes.type.to_numpy()[post[ch]],
        "sign": np.array(net.sign_names)[sp[ch]], "native": a[ch], "null": b[ch], "delta": delta[ch],
        "status": status[ch]})

    neu = nodes[["bodyId", "type", "superclass"]].copy()
    for label, w in [("native", a), ("null", b)]:
        neu[f"out_{label}"] = np.bincount(pre, w, n)
        neu[f"outdeg_{label}"] = np.bincount(pre, w > 0, n).astype(np.int64)
        neu[f"indeg_{label}"] = np.bincount(post, w > 0, n).astype(np.int64)
        ins = _per_node(post, sp, ns, w, n)
        for k, sname in enumerate(net.sign_names):
            neu[f"in_{sname}_{label}"] = ins[:, k]
    neu["out_delta"] = neu.out_null - neu.out_native
    for sname in net.sign_names:
        neu[f"in_{sname}_delta"] = neu[f"in_{sname}_null"] - neu[f"in_{sname}_native"]
    neu["out_partners_changed"] = np.bincount(pre, ch, n).astype(np.int64)
    neu["in_partners_changed"] = np.bincount(post, ch, n).astype(np.int64)
    neu["out_l1"] = np.bincount(pre, np.abs(delta), n)
    neu["in_l1"] = np.bincount(post, np.abs(delta), n)
    neu["out_l1_rel"] = neu.out_l1 / np.maximum(neu.out_native, 1)
    for col, fn in [("biggest_gain", np.argmax), ("biggest_loss", np.argmin)]:
        order = np.lexsort((delta if fn is np.argmax else -delta, pre))
        last = np.r_[np.flatnonzero(np.diff(pre[order])), len(order) - 1]
        best = order[last]
        partner = np.full(n, "", object)
        partner[pre[best]] = [f"{nodes.type.iat[p] or nodes.bodyId.iat[p]} ({d:+d})" if (d > 0 if fn is np.argmax else d < 0) else ""
                              for p, d in zip(post[best], delta[best])]
        neu[f"out_{col}"] = partner

    block, bnames = net.blocks(block_scheme)
    nb = len(bnames)
    bk = (sp * nb + block[pre]) * nb + block[post]
    uk, inv = np.unique(bk, return_inverse=True)
    blocks = pd.DataFrame({"sign": np.array(net.sign_names)[uk // (nb * nb)],
                           "src_block": np.array(bnames)[(uk // nb) % nb], "dst_block": np.array(bnames)[uk % nb],
                           "edges_native": np.bincount(inv, a > 0), "edges_null": np.bincount(inv, b > 0),
                           "syn_native": np.bincount(inv, a), "syn_null": np.bincount(inv, b),
                           "edges_changed": np.bincount(inv, ch), "l1": np.bincount(inv, np.abs(delta))})
    blocks["syn_delta"] = blocks.syn_null - blocks.syn_native
    blocks = blocks.sort_values("l1", ascending=False).reset_index(drop=True)

    in_err = max(float(neu[f"in_{s}_delta"].abs().max()) for s in net.sign_names)
    hist = lambda w: np.bincount(np.minimum(w[w > 0], 200), minlength=201)
    h0, h1 = hist(a), hist(b)
    summary = {
        "network": net.name, "neurons": n, "block_scheme": block_scheme,
        "connections_native": int((a > 0).sum()), "connections_null": int((b > 0).sum()),
        "synapses_native": int(a.sum()), "synapses_null": int(b.sum()),
        "status_counts": {str(k): int(v) for k, v in zip(*np.unique(status, return_counts=True))},
        "edges_changed_frac_of_native": float(ch.sum() / max((a > 0).sum(), 1)),   # rewiring counts added + removed pairs, so can exceed 1
        "native_edges_changed_or_removed_frac": float(((a > 0) & ch).sum() / max((a > 0).sum(), 1)),
        "l1_rel": float(np.abs(delta).sum() / a.sum()),
        "native_mass_on_changed_frac": float(a[ch].sum() / a.sum()),
        "log_weight_corr_on_shared": float(np.corrcoef(np.log(a[(a > 0) & (b > 0)]), np.log(b[(a > 0) & (b > 0)]))[0, 1]),
        "weight_hist_ks": float(np.abs(np.cumsum(h0) / h0.sum() - np.cumsum(h1) / h1.sum()).max()),
        "invariants": {"max_out_strength_err": float(neu.out_delta.abs().max()),
                       "max_in_strength_by_sign_err": in_err,
                       "max_block_budget_err": float(blocks.syn_delta.abs().max()),
                       "max_outdeg_err": int((neu.outdeg_null - neu.outdeg_native).abs().max()),
                       "max_indeg_err": int((neu.indeg_null - neu.indeg_native).abs().max())},
        "neurons_with_changed_outputs": int((neu.out_partners_changed > 0).sum()),
        "median_neuron_out_l1_rel": float(neu.out_l1_rel[neu.out_native > 0].median()),
        "top_gains": edges.nlargest(top, "delta").to_dict(orient="records"),
        "top_losses": edges.nsmallest(top, "delta").to_dict(orient="records"),
        "most_changed_neurons": neu.nlargest(top, "out_l1")[["bodyId", "type", "out_native", "out_l1", "out_partners_changed",
                                                              "out_biggest_gain", "out_biggest_loss"]].to_dict(orient="records"),
    }
    return {"edges": edges, "neurons": neu, "blocks": blocks, "summary": summary}


def write_report(report, out_dir):
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    report["edges"].to_parquet(out_dir / "changed_edges.parquet", index=False)
    report["neurons"].to_parquet(out_dir / "neurons.parquet", index=False)
    report["neurons"].nlargest(500, "out_l1").to_csv(out_dir / "neurons_top500.csv", index=False)
    report["blocks"].to_csv(out_dir / "blocks.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(report["summary"], indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def format_summary(s) -> str:
    inv = s["invariants"]
    lines = [f"network {s['network']}: {s['neurons']:,} neurons, {s['connections_native']:,} -> {s['connections_null']:,} connections",
             f"  status: {s['status_counts']}",
             f"  connections changed {100 * s['edges_changed_frac_of_native']:.1f}%  |  synapse mass moved (L1/total) {100 * s['l1_rel']:.1f}%"
             f"  |  log-weight corr (shared edges) {s['log_weight_corr_on_shared']:.3f}  |  weight-histogram KS {s['weight_hist_ks']:.3f}",
             f"  neurons with changed outputs {s['neurons_with_changed_outputs']:,}; median neuron out-L1 {100 * s['median_neuron_out_l1_rel']:.1f}% of its output",
             "  invariant errors: " + ", ".join(f"{k}={v:g}" for k, v in inv.items()),
             "  top gains:  " + "; ".join(f"{e['pre_type']}->{e['post_type']} {e['native']}->{e['null']}" for e in s["top_gains"][:5]),
             "  top losses: " + "; ".join(f"{e['pre_type']}->{e['post_type']} {e['native']}->{e['null']}" for e in s["top_losses"][:5])]
    return "\n".join(lines)
