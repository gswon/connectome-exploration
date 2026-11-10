"""Subcircuits of the browser-model graph, and embedding a subcircuit null back into the full brain.

Subcircuits (right hemisphere, sized for dense linear algebra on 1 CPU / 5 GB):
  MB_R      Kenyon cells, MBONs, DANs, ALPNs (somaSide R) + APL/DPM (R)        2,609 neurons
  walk_T1R  VNC intrinsic + motor neurons with soma in T1 (front leg), side R  1,728 neurons (40 ProLN MNs)

A subcircuit null replaces only the *internal effective* edges (both endpoints in the subcircuit,
w >= minSyn, target not externally driven). Inputs from and outputs to the rest of the brain are
untouched. `embed` rebuilds the full CSR and, by default, a per-target, per-sign edgeGain on the new
internal edges restores every subcircuit neuron's total effective E and I in-strength (S_in) to native,
so behaviour runs never compare brains with different input drive.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .ladder import MIN_EFFECTIVE, in_strength_by_sign

SUBCIRCUITS = ("MB_R", "walk_T1R", "MB_L", "walk_T1L")   # *_L: left-hemisphere mirrors (somaSide L)
INH_GAIN = 0.577   # brain_params.json inhGain: inhibitory synapses are scaled by this in the kernel


def subcircuit_mask(G, name: str, data_dir: Path, ann_path: Path):
    import pandas as pd
    n = G["n"]
    nb = np.fromfile(data_dir / "neurons.bin", np.uint8)
    bid = nb[8:8 + n * 8].view(np.int64)
    a = pd.read_feather(ann_path, columns=["bodyId", "somaNeuromere", "exitNerve"]).set_index("bodyId").reindex(bid)
    C = np.asarray(G["meta"]["classes"])[G["cls"]]
    S = np.asarray(G["meta"]["superclasses"])[G["sc"]]
    T = np.asarray(G["meta"]["types"])
    if name not in SUBCIRCUITS:
        raise ValueError(name)
    side = G["side"] == {"R": 2, "L": 1}[name[-1]]      # neurons.bin side codes: L 1, R 2, M 3
    if name.startswith("MB_"):
        return (np.isin(C, ["Kenyon_Cell", "MBON", "DAN", "ALPN"]) | np.isin(T, ["APL", "DPM"])) & side
    return np.isin(S, ["vnc_intrinsic", "vnc_motor"]) & (a.somaNeuromere.fillna("").to_numpy() == "T1") & side


def internal_edges(G, mask):
    """Edge ids of the subcircuit's internal effective edges."""
    return np.flatnonzero(G["live"] & mask[G["src"]] & mask[G["dst"]])


def local_index(mask):
    loc = np.full(len(mask), -1, np.int64)
    idx = np.flatnonzero(mask)
    loc[idx] = np.arange(len(idx))
    return idx, loc


def signed_matrix(G, mask, src=None, dst=None, w=None, gain=None, dense=True):
    """W[post, pre] = sign(pre) * count * (INH_GAIN if inhibitory) over internal effective edges, in the
    convention dx/dt = -x + W x. `src/dst/w` override the native internal edge list (local or global ids)."""
    idx, loc = local_index(mask)
    if src is None:
        e = internal_edges(G, mask)
        src, dst, w = G["src"][e], G["dst"][e], G["w"][e].astype(np.float64)
        gain = None if gain is None else gain[e]
    s = G["sign_class"][src]
    sg = np.where(s == 0, 1.0, np.where(s == 1, -INH_GAIN, 0.0))
    val = sg * w * (1.0 if gain is None else gain)
    n = len(idx)
    if dense:
        W = np.zeros((n, n))
        np.add.at(W, (loc[dst], loc[src]), val)
        return W
    import scipy.sparse as sp
    return sp.csr_matrix((val, (loc[dst], loc[src])), shape=(n, n))


def binary_adjacency(G, mask):
    """A[i, j] = 1 if i -> j (row = pre) among internal effective edges, local ids."""
    idx, loc = local_index(mask)
    e = internal_edges(G, mask)
    A = np.zeros((len(idx), len(idx)), np.uint8)
    A[loc[G["src"][e]], loc[G["dst"][e]]] = 1
    return A


def embed(G, mask, new_src, new_dst, new_w, match_sin=True):
    """Full-graph CSR with the subcircuit's internal effective edges replaced by (new_src, new_dst, new_w)
    (global ids). Returns dict(indptr, indices, weights, edgegain, sin_unmatched_frac)."""
    old = internal_edges(G, mask)
    keep = np.ones(G["e"], bool)
    keep[old] = False
    src = np.concatenate([G["src"][keep], new_src])
    dst = np.concatenate([G["dst"][keep], new_dst])
    w = np.concatenate([G["w"][keep], np.asarray(new_w, G["w"].dtype)])
    assert (np.asarray(new_w) >= MIN_EFFECTIVE).all(), "new internal edges must pass the minSyn gate"
    order = np.lexsort((dst, src))
    src, dst, w = src[order], dst[order], w[order]
    is_new = np.concatenate([np.zeros(keep.sum(), bool), np.ones(len(new_src), bool)])[order]
    gain = np.ones(len(src), np.float32)
    unmatched = 0.0
    if match_sin:
        H = dict(G, src=src, live=(w >= MIN_EFFECTIVE) & ~G["gated"][dst])
        nat = in_strength_by_sign(G, G["dst"], G["w"])
        cur = in_strength_by_sign(H, dst, w)
        # in-strength carried by the new internal edges, per target and sign
        nw = H["live"] & is_new
        internal = np.bincount(dst[nw] * 3 + G["sign_class"][src[nw]], w[nw].astype(np.float64), G["n"] * 3).reshape(-1, 3)
        need = nat - (cur - internal)            # what the internal edges must deliver
        ratio = np.divide(need, internal, out=np.ones_like(need), where=internal > 0)
        bad = (need > 1e-9) & (internal == 0)
        tgt = np.flatnonzero(mask)
        unmatched = float(bad[tgt].any(1).mean())
        ratio = np.clip(ratio, 0.0, None)
        gain[nw] = ratio[dst[nw], G["sign_class"][src[nw]]].astype(np.float32)
    indptr = np.zeros(G["n"] + 1, np.int64)
    indptr[1:] = np.cumsum(np.bincount(src, minlength=G["n"]))
    return dict(indptr=indptr, indices=dst, weights=w, edgegain=gain, src=src, is_new=is_new, sin_unmatched_frac=unmatched)


def write_condition(out: Path, emb):
    out.mkdir(parents=True, exist_ok=True)
    emb["indptr"].astype(np.uint32).tofile(out / "indptr.u32")
    emb["indices"].astype(np.uint32).tofile(out / "indices.u32")
    emb["weights"].astype(np.uint16).tofile(out / "weights.u16")
    emb["edgegain"].astype(np.float32).tofile(out / "edgegain.f32")


# ------------------------------------------------------------------ swap chains inside a subcircuit
def jaccard(G, mask, dst_new):
    """Jaccard similarity of the internal effective edge set to native (rows keep their source)."""
    e = internal_edges(G, mask)
    a = set((G["src"][e] * G["n"] + G["dst"][e]).tolist())
    b = set((G["src"][e] * G["n"] + dst_new[e]).tolist())
    return len(a & b) / len(a | b)
