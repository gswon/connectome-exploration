"""Surrogate family v2: one null per question (site/surrogates.html, section 4).

Every surrogate here is defined on the graph the browser model integrates: edges with
w >= MIN_EFFECTIVE (the LIF kernel's minSyn gate). Edges below the gate are inert in the model
and are kept fixed, so moving mass across the gate can no longer change effective strengths.

Weight surrogates (fixed topology, return a new weight vector):
  global_permutation   Shiu et al. 2024 control: one permutation over all effective edges
  binary_equal         FlyGM "unweighted" (Jin et al. 2026): every effective edge gets the mean
  type_mean            coarse-graining: each edge -> mean of its (sign, pre type, post type) pair
  type_pair_factors    biological variability: one lognormal factor per type pair, sigma from
                       left/right homologue disagreement measured in this connectome
  (strength MCMC with type-pair or motif-class strata reuses nulls.StrengthSampler)

Topology surrogates (fixed weights travel with their edge, return a new dst vector):
  rewire_reciprocity   equal-weight target swaps that preserve the dyad census (mutual and
                       asymmetric pair counts) exactly; nulls.rewire_equal_weight destroys it

Motif statistics:
  edge_motifs          per-edge reciprocity flag and feed-forward-triangle count
  motif_census         graph totals used to describe what each surrogate keeps
"""
from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.typed import Dict

MIN_EFFECTIVE = 6   # site/public/data/brain_params.json "minSyn"


def effective(weight: np.ndarray, lower: int = MIN_EFFECTIVE) -> np.ndarray:
    return weight >= lower


def global_permutation(weight, live, rng):
    """Permute effective weights over all effective edges (keeps topology and the weight
    multiset; destroys every neuron-, type- and sign-specific allocation)."""
    out = weight.copy()
    idx = np.flatnonzero(live)
    out[idx] = weight[idx][rng.permutation(len(idx))]
    return out


def binary_equal(weight, live):
    """Equal weights on the effective support, total effective mass kept (rounded)."""
    out = weight.copy()
    out[live] = max(MIN_EFFECTIVE, int(round(weight[live].mean())))
    return out


def _largest_remainder(total: int, n: int) -> np.ndarray:
    base = np.full(n, total // n, np.int64)
    base[: total - base.sum()] += 1
    return base


def type_mean(weight, live, group, rng):
    """Replace each effective edge by its group mean, integer-rounded so that every group
    keeps its exact total (largest remainder, ties broken at random). Group means of edges
    >= MIN_EFFECTIVE are >= MIN_EFFECTIVE, so the effective support is unchanged."""
    out = weight.copy()
    idx = np.flatnonzero(live)
    g = group[idx]
    order = np.lexsort((rng.random(len(idx)), g))
    gs = g[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    vals = np.empty(len(idx), np.int64)
    w = weight[idx][order].astype(np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        vals[a:b] = _largest_remainder(int(w[a:b].sum()), b - a)
    out[idx[order]] = vals
    return out


def homologue_sigma(src, dst, weight, live, pre_type, post_type, side, left=1, right=2, min_syn=50):
    """Log-ratio spread of left vs right type-pair connection strength in this connectome.

    For each (pre type, post type) pair present on both sides with >= min_syn synapses per side,
    r = log(mean synapses per presynaptic neuron, left) - log(same, right), counting only
    ipsilateral edges. Two independent draws differ by sqrt(2) sigma, so sigma = sd(r)/sqrt(2).
    Returns (sigma, n_pairs).
    """
    ipsi = live & (side[src] == side[dst]) & ((side[src] == left) | (side[src] == right))
    e = np.flatnonzero(ipsi)
    key = pre_type[src[e]].astype(np.int64) * (post_type.max() + 1) + post_type[dst[e]]
    tot = {}
    pre = {}
    for k, s, s_src, w in zip(key, side[src[e]], src[e], weight[e]):
        tot[(k, s)] = tot.get((k, s), 0) + int(w)
        pre.setdefault((k, s), set()).add(int(s_src))
    r = [np.log(tot[(k, left)] / len(pre[(k, left)])) - np.log(tot[(k, right)] / len(pre[(k, right)]))
         for (k, s) in tot if s == left and (k, right) in tot
         and tot[(k, left)] >= min_syn and tot[(k, right)] >= min_syn]
    r = np.asarray(r)
    return float(np.std(r) / np.sqrt(2)), int(len(r))


def type_pair_factors(weight, live, group, sigma, rng):
    """Biological-variability surrogate: every effective edge of a group is multiplied by one
    mean-one lognormal factor drawn for that group. Within-group allocation stays native.
    Edges may fall below MIN_EFFECTIVE (and drop out of the model) as in a weaker real fly."""
    out = weight.copy()
    idx = np.flatnonzero(live)
    _, inv = np.unique(group[idx], return_inverse=True)
    f = np.exp(rng.normal(-0.5 * sigma ** 2, sigma, inv.max() + 1))
    out[idx] = np.maximum(1, np.rint(weight[idx] * f[inv])).astype(weight.dtype)
    return out


# ------------------------------------------------------------------ motifs
def _csr(src, dst, n):
    order = np.lexsort((dst, src))
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, src + 1, 1)
    return np.cumsum(ptr), dst[order].astype(np.int64)


@njit(cache=True)
def _has(ptr, nbr, a, b):
    lo, hi = ptr[a], ptr[a + 1]
    while lo < hi:
        m = (lo + hi) >> 1
        if nbr[m] < b:
            lo = m + 1
        else:
            hi = m
    return lo < ptr[a + 1] and nbr[lo] == b


@njit(cache=True)
def _edge_motifs(src, dst, optr, onbr, iptr, inbr, recip, ff):
    for e in range(len(src)):
        a, b = src[e], dst[e]
        recip[e] = _has(optr, onbr, b, a)
        # feed-forward triangles over this edge: a -> k -> b (sorted merge of out(a) and in(b))
        i, j, c = optr[a], iptr[b], 0
        while i < optr[a + 1] and j < iptr[b + 1]:
            x, y = onbr[i], inbr[j]
            if x == y:
                c += 1
                i += 1
                j += 1
            elif x < y:
                i += 1
            else:
                j += 1
        ff[e] = c


def edge_motifs(src, dst, live, n):
    """Per effective edge: reciprocated (b->a also effective) and the number of feed-forward
    triangles a->k->b it closes. Non-effective edges get (False, 0)."""
    e = np.flatnonzero(live)
    s, d = src[e].astype(np.int64), dst[e].astype(np.int64)
    optr, onbr = _csr(s, d, n)
    iptr, inbr = _csr(d, s, n)
    r, f = np.zeros(len(e), np.bool_), np.zeros(len(e), np.int64)
    _edge_motifs(s, d, optr, onbr, iptr, inbr, r, f)
    recip, ff = np.zeros(len(src), bool), np.zeros(len(src), np.int64)
    recip[e], ff[e] = r, f
    return recip, ff


def motif_census(src, dst, weight, live, n):
    """Totals describing what a surrogate keeps: mutual dyads, feed-forward triangles, and how
    synapses sit on reciprocal / triangle-embedded edges (the weight-motif coupling)."""
    recip, ff = edge_motifs(src, dst, live, n)
    w = weight[live].astype(np.float64)
    r, f = recip[live], ff[live]
    return {"effective_edges": int(live.sum()), "mutual_dyads": int(r.sum() // 2),
            "ff_triangles": int(f.sum()), "mean_w_reciprocal": float(w[r].mean()) if r.any() else 0.0,
            "mean_w_nonreciprocal": float(w[~r].mean()),
            "mass_on_triangle_edges": float(w[f > 0].sum() / w.sum()),
            "w_ff_corr": float(np.corrcoef(np.log(w), np.log1p(f))[0, 1])}


def motif_class(recip, ff, cuts=(1, 5, 25)):
    """Small integer class per edge: reciprocal flag x feed-forward-triangle bin."""
    return recip.astype(np.int64) * (len(cuts) + 1) + np.searchsorted(np.asarray(cuts), ff, side="right")


# ------------------------------------------------------------------ dyad-preserving rewire
@njit(cache=True)
def rewire_reciprocity(src, dst, weight, group, live, n, n_steps, seed, collide_all=False):
    """Swap targets a->b, c->d -> a->d, c->b for two asymmetric (non-reciprocated) live edges of
    the same group and equal weight, rejecting swaps that would create a duplicate, an autapse
    or a new reciprocal pair. Reciprocal edges never move. Keeps every in/out degree, in/out
    weight multiset per group, and the mutual/asymmetric dyad counts exactly. The proposal
    ignores the current wiring (invalid swaps are rejected), so the kernel is symmetric.
    Returns (new dst, [tried, skipped_reciprocal, swapped]).

    collide_all=True (condition rewirerecip2): duplicates are also checked against every pair
    in (src, dst), non-live (inert) edges included, held in a second pair-count dictionary that
    starts from the incoming state and follows every accepted move. Reciprocity checks keep
    using the live pairs only, so an inert reverse edge never counts as a mutual pair. With no
    candidate edge it returns the input unchanged. stats gains a 4th entry: proposals rejected
    only because the new pair is already held by a non-live edge. The default (False) is the
    original kernel, bit for bit."""
    np.random.seed(seed)
    d = dst.copy()
    exists = dict()
    for e in range(len(src)):
        if live[e]:
            exists[src[e] * n + d[e]] = 1
    occ = Dict.empty(key_type=types.int64, value_type=types.int64)   # all current pairs -> count
    if collide_all:
        for e in range(len(src)):
            k = src[e] * n + d[e]
            occ[k] = occ.get(k, 0) + 1
    cand = np.empty(len(src), np.int64)
    m = 0
    for e in range(len(src)):
        if live[e] and (d[e] * n + src[e]) not in exists:
            cand[m] = e
            m += 1
    cand = cand[:m]
    key = group[cand] * (weight.max() + 1) + weight[cand]
    srt = np.argsort(key, kind="mergesort")
    order = cand[srt]
    ks = key[srt]
    gid = np.empty(m, np.int64)
    gptr = [0]
    g = 0
    for i in range(m):
        if i > 0 and ks[i] != ks[i - 1]:
            g += 1
            gptr.append(i)
        gid[i] = g
    gptr.append(m)
    pos = np.full(len(src), -1, np.int64)
    for i in range(m):
        pos[order[i]] = i
    stats = np.zeros(4 if collide_all else 3, np.int64)
    if collide_all and m == 0:
        stats[0] = n_steps
        return d, stats
    for _ in range(n_steps):
        stats[0] += 1
        i1 = np.random.randint(m)
        e1 = order[i1]
        lo, hi = gptr[gid[i1]], gptr[gid[i1] + 1]
        if hi - lo < 2:
            continue
        e2 = order[lo + np.random.randint(hi - lo)]
        a, b, c, dd = src[e1], d[e1], src[e2], d[e2]
        if e1 == e2 or a == c or b == dd or a == dd or c == b:
            continue
        if (b * n + a) in exists or (dd * n + c) in exists:   # became reciprocal since indexing
            stats[1] += 1
            continue
        if (a * n + dd) in exists or (c * n + b) in exists:
            continue
        if (dd * n + a) in exists or (b * n + c) in exists:   # would create a mutual dyad
            continue
        if collide_all:
            if (a * n + dd) in occ or (c * n + b) in occ:     # pair held by an inert edge
                stats[3] += 1
                continue
            for k in (a * n + b, c * n + dd):
                occ[k] -= 1
                if occ[k] == 0:
                    del occ[k]
            occ[a * n + dd] = 1
            occ[c * n + b] = 1
        del exists[a * n + b]
        del exists[c * n + dd]
        exists[a * n + dd] = 1
        exists[c * n + b] = 1
        d[e1] = dd
        d[e2] = b
        stats[2] += 1
    return d, stats
