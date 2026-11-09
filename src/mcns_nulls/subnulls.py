"""Subcircuit nulls embedded in the full brain for closed-loop behaviour runs.

Each builder returns (new internal edges in global ids, info). `subcircuit.embed` then rebuilds the
full CSR and re-matches every subcircuit neuron's effective E/I in-strength (S_in) with edgeGain.

  swap      level (c) target swaps inside the subcircuit (unconstrained by the spectrum)
  n7        spectrum-matched type-preserving swaps (n7.run_chain)
  maxent    a sample from a canonical binary model fitted to the subcircuit (DCM, RBCM, BDCM, BDDCM);
            native internal weights are re-assigned by permutation within source sign
  lowrank   W ~ L_r + R on the native support: keep the rank-r SVD part L_r and the support and Dale
            signs, permute the residual R within (sign, pre type, post type) blocks; r sweeps from 0
            (pure block weight shuffle) to full rank (= real)
"""
from __future__ import annotations

import numpy as np

from .ladder import MIN_EFFECTIVE
from .subcircuit import INH_GAIN, binary_adjacency, internal_edges, local_index


def _sign_factor(G, src):
    sc = G["sign_class"][src]
    return np.where(sc == 0, 1.0, np.where(sc == 1, -INH_GAIN, 0.0)), sc


def swap_or_n7(G, mask, seed, constrained, steps, batch, **kw):
    from .n7 import run_chain
    st, traj, _ = run_chain(G, mask, seed, steps, batch, constrained=constrained, log=lambda r: None, **kw)
    s, d, w = st.global_edges(G, mask)
    return (s, d, w), {"final": traj[-1] if traj else {}, "trajectory": traj}


def maxent_sample(G, mask, seed, model, D=None, lam=None):
    from . import maxent as me
    rng = np.random.default_rng(seed)
    A = binary_adjacency(G, mask)
    idx, _ = local_index(mask)
    blocks = G["type_code"][idx]
    if model == "DCM":
        st = me.dcm_states(me.fit_dcm(A)[0])
    elif model == "RBCM":
        st = me.fit_rbcm(A)[0]
    elif model == "BDCM":
        st = me.dcm_states(me.fit_bdcm(A, blocks)[0])
    elif model == "BDDCM":
        K = np.exp(-D / lam)
        _, b = np.unique(blocks, return_inverse=True)
        st = me.dcm_states(me._fit_xy(A, K, theta_blocks=(b, b.max() + 1))[0])
    else:
        raise ValueError(model)
    A2 = me.sample_states(st, rng)
    i, j = np.nonzero(A2)
    src, dst = idx[i], idx[j]
    # weights: native internal weights permuted within source sign (multiset per sign kept when sizes allow)
    e = internal_edges(G, mask)
    w_nat, sc_nat = G["w"][e], G["sign_class"][G["src"][e]]
    sc_new = G["sign_class"][src]
    w = np.empty(len(src), G["w"].dtype)
    for s in np.unique(sc_new):
        pool = w_nat[sc_nat == s]
        if len(pool) == 0:
            pool = w_nat
        k = np.flatnonzero(sc_new == s)
        w[k] = rng.choice(pool, len(k), replace=len(k) > len(pool))
    info = {"edges_native": int(A.sum()), "edges_sampled": int(A2.sum()),
            "jaccard": float((A & A2).sum() / max((A | A2).sum(), 1))}
    return (src, dst, w), info


def lowrank_residual(G, mask, seed, r):
    rng = np.random.default_rng(seed)
    idx, loc = local_index(mask)
    e = internal_edges(G, mask)
    s, d = G["src"][e], G["dst"][e]
    f, sc = _sign_factor(G, s)
    val = f * G["w"][e]
    n = len(idx)
    W = np.zeros((n, n))
    W[loc[d], loc[s]] = val
    if r > 0:
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        L = (U[:, :r] * S[:r]) @ Vt[:r]
        low = L[loc[d], loc[s]]
    else:
        low = np.zeros(len(e))
        S = None
    R = val - low
    key = (sc * (G["type_code"].max() + 1) + G["type_code"][s]) * (G["type_code"].max() + 1) + G["type_code"][d]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    Rp = R.copy()
    for a, b in zip(starts, ends):
        g = order[a:b]
        Rp[g] = R[g][rng.permutation(len(g))]
    new = low + Rp
    with np.errstate(divide="ignore", invalid="ignore"):
        count = np.where(f != 0, new / f, G["w"][e])        # back to synapse counts (sign kept by Dale)
    clipped = float((count < MIN_EFFECTIVE).mean())
    w = np.clip(np.rint(count), MIN_EFFECTIVE, 65535).astype(G["w"].dtype)
    info = {"r": int(r), "frac_clipped_to_gate": clipped,
            "lowrank_energy_frac": float((S[:r] ** 2).sum() / (S ** 2).sum()) if S is not None else 0.0,
            "weight_corr_with_native": float(np.corrcoef(np.log(w), np.log(G["w"][e]))[0, 1]),
            "frac_weights_changed": float((w != G["w"][e]).mean())}
    return (s, d, w), info
