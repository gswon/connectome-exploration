"""Invariant checks, perturbation size and constrained-freedom audits (protocol §5, §7, §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _keyed_totals(node, key, n_keys, w):
    return np.bincount(node.astype(np.int64) * n_keys + key, w.astype(np.float64))


def _max_diff(x, y):
    n = max(len(x), len(y))
    return float(np.abs(np.pad(x, (0, n - len(x))) - np.pad(y, (0, n - len(y)))).max())


def check_invariants(src, dst, stratum, native, null, node_sign, block=None, lower_bound=1) -> dict:
    """Max absolute violation of every declared invariant (all 0 for a W-strength draw)."""
    sign_src = node_sign[src].astype(np.int64)
    res = {"min_weight": float(null.min()), "lower_bound_ok": bool(null.min() >= lower_bound),
           "frozen_changed": int((native[stratum < 0] != null[stratum < 0]).sum())}
    keyings = {"sign": (sign_src, int(node_sign.max()) + 1),
               "stratum": (stratum.astype(np.int64) + 1, int(stratum.max()) + 2)}
    for name, (key, n_keys) in keyings.items():
        for direction, node in [("out", src), ("in", dst)]:
            res[f"{direction}_strength_by_{name}_max_err"] = _max_diff(
                _keyed_totals(node, key, n_keys, native), _keyed_totals(node, key, n_keys, null))
    if block is not None:
        nb = int(block.max()) + 1
        key = (sign_src * nb + block[src]) * nb + block[dst]
        res["block_budget_max_err"] = _max_diff(np.bincount(key, native.astype(np.float64)),
                                                np.bincount(key, null.astype(np.float64)))
    return res


def strength_errors(src, dst, native, null, node_sign, sign_names) -> pd.DataFrame:
    """Per-direction, per-source-sign neuron strength errors (protocol §5 reporting)."""
    n_nodes = len(node_sign)
    n_sign = len(sign_names)
    sign_src = node_sign[src].astype(np.int64)
    rows = []
    for direction, node in [("out", src), ("in", dst)]:
        size = n_nodes * n_sign
        s0 = np.bincount(node.astype(np.int64) * n_sign + sign_src, native.astype(np.float64), size).reshape(n_nodes, n_sign)
        s1 = np.bincount(node.astype(np.int64) * n_sign + sign_src, null.astype(np.float64), size).reshape(n_nodes, n_sign)
        for k, sign in enumerate(sign_names):
            present = s0[:, k] > 0
            if not present.any():
                continue
            diff = np.abs(s1[present, k] - s0[present, k])
            rel = diff / s0[present, k]
            rows.append({"direction": direction, "source_sign": sign, "neurons": int(present.sum()),
                         "rel_err_median": float(np.median(rel)), "rel_err_p95": float(np.quantile(rel, 0.95)),
                         "rel_err_max": float(rel.max()), "abs_err_max": float(diff.max())})
    return pd.DataFrame(rows)


def perturbation(native, null) -> dict:
    """Actual (not attempted) perturbation magnitude."""
    n0, n1 = native.astype(np.float64), null.astype(np.float64)
    changed = n0 != n1
    return {"edges_changed_frac": float(changed.mean()),
            "native_mass_on_changed_frac": float(n0[changed].sum() / n0.sum()),
            "l1_rel": float(np.abs(n1 - n0).sum() / n0.sum()),
            "log_weight_corr": float(np.corrcoef(np.log(n0), np.log(n1))[0, 1])}


def freedom(src, dst, stratum, weight, lower_bound=1) -> pd.DataFrame:
    """Per-stratum degrees of freedom for fixed-support, fixed-margin weight moves.

    Each stratum is a bipartite graph (source copies x target copies). Margin-preserving
    directions form its cycle space, dimension E - V + C. Edges outside the 2-core
    (iteratively stripped leaves) lie on no cycle and are frozen; 2-core edges are an
    upper bound on movable edges (bridges between cycles are not removed). Slack above
    the lower bound is reported because a stratum at its minimum cannot move either.
    """
    live = stratum >= 0
    s = stratum[live].astype(np.int64)
    w = weight[live].astype(np.int64)
    n = int(max(src.max(), dst.max())) + 1
    lu, li = np.unique(s * n + src[live], return_inverse=True)
    ru, ri = np.unique(s * n + dst[live], return_inverse=True)
    nl, v = len(lu), len(lu) + len(ru)
    adj = coo_matrix((np.ones(len(s), np.int8), (li, ri + nl)), shape=(v, v)).tocsr()
    n_comp, comp = connected_components(adj, directed=False)
    node_stratum = np.concatenate([lu // n, ru // n])
    comp_stratum = np.zeros(n_comp, np.int64)
    comp_stratum[comp] = node_stratum

    core = _two_core(li, ri + nl, v)
    n_strata = int(stratum.max()) + 1

    def per_stratum(x, wts=None):
        return np.bincount(x, wts, minlength=n_strata)

    df = pd.DataFrame({
        "stratum": np.arange(n_strata),
        "edges": per_stratum(s),
        "nodes": per_stratum(node_stratum),
        "components": per_stratum(comp_stratum),
        "core_edges": per_stratum(s[core]),
        "mass": per_stratum(s, w.astype(np.float64)),
        "core_mass": per_stratum(s[core], w[core].astype(np.float64)),
        "slack_mass": per_stratum(s, (w - lower_bound).astype(np.float64)),
    })
    df["cycle_dim"] = df.edges - df.nodes + df.components
    return df


def _two_core(a, b, v, max_iter=10_000):
    """Boolean mask of edges surviving iterative removal of degree-1 endpoints."""
    alive = np.ones(len(a), bool)
    for _ in range(max_iter):
        deg = np.bincount(a[alive], minlength=v) + np.bincount(b[alive], minlength=v)
        leaf = alive & ((deg[a] == 1) | (deg[b] == 1))
        if not leaf.any():
            return alive
        alive &= ~leaf
    raise RuntimeError("2-core stripping did not converge")


# ---------------- convergence (native-free) ----------------
def state_stats(weight, stratum, lower_bound=1, track=None):
    """Summary statistics of one weighting that never refer to the native network.

    track: stratum ids whose mean log-weight is also reported (pick the largest few once).
    """
    live = stratum >= 0
    w = weight[live].astype(np.float64)
    k = max(1, int(0.01 * len(w)))
    out = {"frac_at_lower": float((w <= lower_bound).mean()),
           "mean_log_w": float(np.log(w).mean()),
           "concentration": float((w ** 2).sum() / w.sum()),
           "top1pct_share": float(np.partition(w, -k)[-k:].sum() / w.sum())}
    s = stratum[live]
    for t in (track if track is not None else []):
        out[f"stratum{t}_mean_log_w"] = float(np.log(w[s == t]).mean())
    return out


def split_rhat(chains):
    """Rank-normalised split R-hat (Vehtari et al. 2021) for one statistic.

    chains: array (m, n) of draws (n >= 4). Returns max(bulk, folded) R-hat.
    """
    from scipy.stats import norm, rankdata
    x = np.asarray(chains, np.float64)
    half = x.shape[1] // 2
    x = np.concatenate([x[:, :half], x[:, half:2 * half]])            # 2m split chains

    def rhat(y):
        z = norm.ppf((rankdata(y, method="average").reshape(y.shape) - 0.375) / (y.size + 0.25))
        n = z.shape[1]
        b = n * z.mean(1).var(ddof=1)
        wv = z.var(1, ddof=1).mean()
        return float(np.sqrt(((n - 1) / n * wv + b / n) / wv)) if wv > 0 else float("inf")

    return max(rhat(x), rhat(np.abs(x - np.median(x))))
