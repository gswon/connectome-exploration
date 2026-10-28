"""Fixed-support weight nulls (protocol §4-§5) and Besag-Clifford null generation.

W-histogram: permute weights among existing edges inside each stratum (exact permutation null).
W-strength:  MCMC over integer weightings with fixed support, lower bound, and all per-neuron
             per-stratum in/out totals. Moves are alternating cycles of length 4, 6, ..., 2*K_MAX
             in the bipartite (source, target) support of one stratum.

Sampler correctness. Each step picks an alternating cycle using only the support (never the
weights), with a cycle-length distribution fixed in advance. Along that cycle the feasible
weightings form a line {w + delta * d}; delta is drawn from the target restricted to the line
(a Gibbs step). The proposal is state-independent and the line is the same from every point on
it, so the kernel is reversible with respect to the target:
  target="uniform"        pi(w) constant          (uniform over reachable integer tables)
  target="hypergeometric" pi(w) ~ prod 1/(w-l)!   (Poisson counts conditioned on all margins;
                                                   the exact-test reference distribution)
Cycles up to length 2*min(I, J) are needed to connect every table with structural zeros
(Aoki & Takemura 2005); K_MAX bounds the length we propose, so reachability must still be
checked (tests, diagnostics.freedom, scripts/07_mixing.py).
Modes "concentrate" and "spread" are deliberately NOT reversible: they only build overdispersed
starting points for convergence diagnostics.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

K_MAX = 8                                    # longest proposed cycle = 2 * K_MAX edges
TARGETS = {"uniform": 0, "hypergeometric": 1, "concentrate": 2, "spread": 3}
DEFAULT_K_PROBS = {2: 0.55, 3: 0.2, 4: 0.1, 5: 0.06, 6: 0.04, 7: 0.03, 8: 0.02}


def histogram_shuffle(weight: np.ndarray, stratum: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact per-stratum weight multiset; neuron strengths generally change."""
    by_stratum = np.argsort(stratum, kind="stable")
    shuffled = np.lexsort((rng.random(len(weight)), stratum))
    out = np.empty_like(weight)
    out[by_stratum] = weight[shuffled]
    frozen = stratum < 0
    out[frozen] = weight[frozen]
    return out


def interpolate(native: np.ndarray, null: np.ndarray, alpha: float) -> np.ndarray:
    """U_alpha = (1-alpha) U_native + alpha U_null (protocol §9). Continuous for 0<alpha<1."""
    return (1.0 - alpha) * native.astype(np.float64) + alpha * null.astype(np.float64)


def _segments(major: np.ndarray, stratum: np.ndarray, minor: np.ndarray):
    """Sort edges by (major, stratum, minor); return order, position-of-edge, segment ids, ptr."""
    order = np.lexsort((minor, stratum, major)).astype(np.int64)
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))
    m, s = major[order], stratum[order]
    new = np.ones(len(order), bool)
    new[1:] = (m[1:] != m[:-1]) | (s[1:] != s[:-1])
    seg = (np.cumsum(new) - 1).astype(np.int64)
    ptr = np.append(np.flatnonzero(new), len(order)).astype(np.int64)
    return order, pos, seg, ptr


def besag_clifford(step, native, n_draws: int, seed: int):
    """Parallel Besag-Clifford (1989) null generation for a reversible kernel.

    step(state, seed) -> new state must apply a fixed number of steps of a kernel that is
    reversible w.r.t. the null distribution. One run from the native state gives a hub; every
    null is an independent run from the hub. Native and the nulls are then exchangeable under
    the null hypothesis, so p = (1 + #{T_null >= T_native}) / (B + 1) is exact however slowly
    the chain mixes (poor mixing costs power, not validity). Returns (hub, [draws]).
    """
    hub = step(native, seed)
    return hub, [step(hub, seed + 1 + i) for i in range(n_draws)]


class StrengthSampler:
    """Index structures over a fixed support; reusable across chains and seeds."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, stratum: np.ndarray, lower_bound: int = 1):
        self.src = np.ascontiguousarray(src, np.int64)
        self.dst = np.ascontiguousarray(dst, np.int64)
        self.stratum = np.ascontiguousarray(stratum, np.int64)
        self.lower = int(lower_bound)
        # out-segments: (src, stratum) sorted by dst; in-segments: (dst, stratum) sorted by src
        self.out = _segments(self.src, self.stratum, self.dst)
        self.inn = _segments(self.dst, self.stratum, self.src)

    def run(self, weight: np.ndarray, n_steps: int, seed: int, target: str = "uniform", k_probs=None):
        """Advance a copy of `weight` by n_steps proposals. Returns (weights, move stats)."""
        if weight.min() < self.lower:
            raise ValueError("initial weights violate the lower bound")
        probs = np.zeros(K_MAX + 1)
        for k, v in (k_probs or DEFAULT_K_PROBS).items():
            if not 2 <= k <= K_MAX:
                raise ValueError(f"cycle half-length {k} outside 2..{K_MAX}")
            probs[k] = v
        cum = np.cumsum(probs / probs.sum())
        w = np.array(weight, dtype=np.int64)
        stats = np.zeros((K_MAX + 1, 3), np.int64)
        frozen = np.zeros(1, np.int64)
        _run(w, self.src, self.dst, self.stratum, *self.out, *self.inn,
             n_steps, cum, TARGETS[target], self.lower, seed, stats, frozen)
        out = {"frozen_pick": int(frozen[0])}
        for k in range(2, K_MAX + 1):
            if probs[k] > 0:
                out.update({f"c{2 * k}_tried": int(stats[k, 0]), f"c{2 * k}_closed": int(stats[k, 1]),
                            f"c{2 * k}_moved": int(stats[k, 2])})
        return w.astype(weight.dtype), out


@njit(cache=True)
def _find(order, key, lo, hi, target):
    """Edge e in order[lo:hi] (sorted by key) with key[e] == target, else -1."""
    end = hi
    while lo < hi:
        mid = (lo + hi) >> 1
        if key[order[mid]] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < end and key[order[lo]] == target:
        return order[lo]
    return -1


@njit(cache=True)
def _pick(order, seg, ptr, pos, e):
    """Uniform random edge from the segment containing edge e (may return e itself)."""
    s = seg[pos[e]]
    lo, hi = ptr[s], ptr[s + 1]
    return order[lo + np.random.randint(hi - lo)]


@njit(cache=True)
def _delta(w, plus, minus, k, lower, mode):
    """Draw delta on the feasible line {+delta on plus, -delta on minus}."""
    dlo = -(1 << 62)
    dhi = 1 << 62
    for j in range(k):
        dlo = max(dlo, lower - w[plus[j]])
        dhi = min(dhi, w[minus[j]] - lower)
    if mode == 0:                                  # uniform
        return dlo + np.random.randint(dhi - dlo + 1)
    if mode == 1:                                  # hypergeometric: prod 1/(w-l)!  (exact Gibbs)
        n = dhi - dlo + 1
        logp = np.empty(n)
        top = -1e300
        for i in range(n):
            d = dlo + i
            v = 0.0
            for j in range(k):
                v -= math.lgamma(w[plus[j]] + d - lower + 1) + math.lgamma(w[minus[j]] - d - lower + 1)
            logp[i] = v
            top = max(top, v)
        total = 0.0
        for i in range(n):
            logp[i] = math.exp(logp[i] - top)
            total += logp[i]
        u = np.random.random() * total
        for i in range(n):
            u -= logp[i]
            if u <= 0:
                return dlo + i
        return dhi
    if mode == 2:                                  # concentrate: jump to an end of the line
        return dlo if np.random.random() < 0.5 else dhi
    sp = 0                                         # spread: minimise sum of squares on the line
    sm = 0
    for j in range(k):
        sp += w[plus[j]]
        sm += w[minus[j]]
    d = int(round((sm - sp) / (2.0 * k)))
    return min(max(d, dlo), dhi)


@njit(cache=True)
def _run(w, src, dst, stratum, o_ord, o_pos, o_seg, o_ptr, i_ord, i_pos, i_seg, i_ptr,
         n_steps, cum, mode, lower, seed, stats, frozen):
    np.random.seed(seed)
    n_edges = len(w)
    plus = np.empty(K_MAX, np.int64)
    minus = np.empty(K_MAX, np.int64)
    srcs = np.empty(K_MAX, np.int64)
    dsts = np.empty(K_MAX, np.int64)
    for _ in range(n_steps):
        e1 = np.random.randint(n_edges)
        if stratum[e1] < 0:
            frozen[0] += 1
            continue
        r = np.random.random()
        k = 2
        while cum[k] < r:
            k += 1
        stats[k, 0] += 1
        # walk a->c (+), b->c (-), b->d (+), ..., then close with a->t_last (-)
        plus[0] = e1
        srcs[0] = src[e1]
        dsts[0] = dst[e1]
        cur = e1
        ok = True
        for j in range(1, k):
            eb = _pick(i_ord, i_seg, i_ptr, i_pos, cur)        # new source -> current target
            b = src[eb]
            for q in range(j):
                if srcs[q] == b:
                    ok = False
            if not ok:
                break
            ef = _pick(o_ord, o_seg, o_ptr, o_pos, eb)         # new source -> new target
            t = dst[ef]
            for q in range(j):
                if dsts[q] == t:
                    ok = False
            if not ok:
                break
            minus[j - 1] = eb
            plus[j] = ef
            srcs[j] = b
            dsts[j] = t
            cur = ef
        if not ok:
            continue
        s = o_seg[o_pos[e1]]
        ec = _find(o_ord, dst, o_ptr[s], o_ptr[s + 1], dsts[k - 1])
        if ec < 0:
            continue
        minus[k - 1] = ec
        stats[k, 1] += 1
        d = _delta(w, plus, minus, k, lower, mode)
        if d != 0:
            for j in range(k):
                w[plus[j]] += d
                w[minus[j]] -= d
            stats[k, 2] += 1


def rewire_equal_weight(src, dst, weight, stratum, n_steps: int, seed: int):
    """T-block null: swap targets of a->b, c->d (same stratum, equal weight) to a->d, c->b.

    Preserves every neuron's in/out degree and in/out weight multiset within each stratum,
    hence all sign-resolved strengths and block budgets. No duplicates or new autapses.
    Proposals pick edge pairs independently of the current wiring (invalid swaps are rejected,
    not resampled), so the kernel is symmetric. Reachability is not established.
    Returns (new_dst, stats).
    """
    live = np.flatnonzero(stratum >= 0)
    key = stratum[live].astype(np.int64) * (int(weight.max()) + 1) + weight[live]
    order = live[np.argsort(key, kind="stable")].astype(np.int64)
    ks = np.sort(key)
    new = np.ones(len(ks), bool)
    new[1:] = ks[1:] != ks[:-1]
    ptr = np.append(np.flatnonzero(new), len(ks)).astype(np.int64)
    group = np.full(len(src), -1, np.int64)
    group[order] = np.cumsum(new) - 1
    pos = np.full(len(src), -1, np.int64)
    pos[order] = np.arange(len(order))
    d = np.array(dst, dtype=np.int64)
    stats = np.zeros(3, np.int64)
    _rewire(np.asarray(src, np.int64), d, order, ptr, group, live.astype(np.int64),
            int(max(src.max(), dst.max())) + 1, n_steps, seed, stats)
    return d.astype(dst.dtype), dict(zip(["tried", "group_singleton", "swapped"], stats.tolist()))


@njit(cache=True)
def _rewire(src, dst, order, ptr, group, live, n, n_steps, seed, stats):
    np.random.seed(seed)
    exists = dict()
    for e in range(len(src)):
        exists[src[e] * n + dst[e]] = 1
    for _ in range(n_steps):
        stats[0] += 1
        e1 = live[np.random.randint(len(live))]
        g = group[e1]
        lo, hi = ptr[g], ptr[g + 1]
        if hi - lo < 2:
            stats[1] += 1
            continue
        e2 = order[lo + np.random.randint(hi - lo)]
        a, b, c, d = src[e1], dst[e1], src[e2], dst[e2]
        if e1 == e2 or a == c or b == d or a == d or c == b:
            continue
        if (a * n + d) in exists or (c * n + b) in exists:
            continue
        del exists[a * n + b]
        del exists[c * n + d]
        exists[a * n + d] = 1
        exists[c * n + b] = 1
        dst[e1] = d
        dst[e2] = b
        stats[2] += 1


def make_null(net, kind, blocks, sweeps, seed, target="uniform"):
    """One null of `kind` run from the native network; returns (src, dst, weight, move stats)."""
    stratum = net.strata(blocks)
    src, dst, w = net.src, net.dst, net.weight
    steps = int(sweeps * len(w))
    if kind == "strength":
        w, stats = StrengthSampler(src, dst, stratum, net.lower_bound).run(net.weight, steps, seed, target)
    elif kind == "histogram":
        w, stats = histogram_shuffle(net.weight, stratum, np.random.default_rng(seed)), {}
    elif kind == "rewire":
        dst, stats = rewire_equal_weight(src, dst, net.weight, stratum, steps, seed)
    else:
        raise ValueError(kind)
    return src, dst, w, stats


def make_nulls(net, kind, blocks, sweeps, n_draws, seed, target="uniform"):
    """B exchangeable nulls: Besag-Clifford hub for MCMC kinds, independent permutations otherwise.

    Returns a list of (src, dst, weight) and a dict describing how they were generated.
    """
    stratum = net.strata(blocks)
    steps = int(sweeps * len(net.weight))
    if kind == "histogram":
        draws = [(net.src, net.dst, histogram_shuffle(net.weight, stratum, np.random.default_rng(seed + i)))
                 for i in range(n_draws)]
        return draws, {"method": "independent within-stratum permutations"}
    if kind == "strength":
        sampler = StrengthSampler(net.src, net.dst, stratum, net.lower_bound)
        step = lambda w, s: sampler.run(w, steps, s, target)[0]
        hub, ws = besag_clifford(step, net.weight, n_draws, seed)
        return [(net.src, net.dst, w) for w in ws], {"method": "Besag-Clifford parallel", "target": target,
                                                      "sweeps_per_leg": sweeps, "hub_l1_rel": float(np.abs(hub - net.weight).sum() / net.weight.sum())}
    if kind == "rewire":
        step = lambda d, s: rewire_equal_weight(net.src, d, net.weight, stratum, steps, s)[0]
        hub, ds = besag_clifford(step, net.dst, n_draws, seed)
        return [(net.src, d, net.weight) for d in ds], {"method": "Besag-Clifford parallel", "sweeps_per_leg": sweeps,
                                                         "hub_edges_moved_frac": float((hub != net.dst).mean())}
    raise ValueError(kind)
