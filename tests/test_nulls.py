"""Sampler correctness on small graphs: invariants, exact uniformity by enumeration, reachability."""
import itertools

import numpy as np
import pytest

from mcns_nulls.diagnostics import check_invariants, freedom, perturbation
from mcns_nulls.nulls import StrengthSampler, histogram_shuffle


def edges(pairs):
    a = np.array(pairs, dtype=np.int32)
    return a[:, 0], a[:, 1]


def chain_states(sampler, w0, n_samples, thin, seed=0):
    w = w0.copy()
    states = []
    for i in range(n_samples):
        w, _ = sampler.run(w, thin, seed=seed + i)
        states.append(tuple(w.tolist()))
    return states


def enumerate_states(src, dst, w0, lower, upper):
    """Brute force: all integer weightings on the support with identical row/column sums."""
    rows = np.bincount(src, w0)
    cols = np.bincount(dst, w0)
    out = []
    for cand in itertools.product(range(lower, upper + 1), repeat=len(w0)):
        c = np.array(cand)
        if np.array_equal(np.bincount(src, c, len(rows)), rows) and np.array_equal(np.bincount(dst, c, len(cols)), cols):
            out.append(tuple(cand))
    return set(out)


def random_graph(n=120, m=2500, seed=0):
    rng = np.random.default_rng(seed)
    pairs = {(int(a), int(b)) for a, b in rng.integers(0, n, size=(m, 2)) if a != b}
    src, dst = edges(sorted(pairs))
    w = rng.geometric(0.3, size=len(src)).astype(np.int32)
    sign = rng.integers(0, 3, size=n).astype(np.int8)
    block = rng.integers(0, 2, size=n).astype(np.int32)
    stratum = ((sign[src].astype(np.int32) * 2 + block[src]) * 2 + block[dst]).astype(np.int32)
    return src, dst, w, sign, block, stratum


def test_invariants_exact_on_random_graph():
    src, dst, w, sign, block, stratum = random_graph()
    stratum[:5] = -1  # frozen edges must not move
    sampler = StrengthSampler(src, dst, stratum)
    null, stats = sampler.run(w, 200_000, seed=1)
    inv = check_invariants(src, dst, stratum, w, null, sign, block)
    assert inv["lower_bound_ok"] and inv["frozen_changed"] == 0
    for k, v in inv.items():
        if k.endswith("max_err"):
            assert v == 0, k
    assert stats["c4_moved"] > 0 and stats["c6_moved"] > 0 and stats["c8_moved"] > 0
    assert perturbation(w, null)["edges_changed_frac"] > 0.5


def test_uniform_on_small_transportation_polytope():
    # 2 sources x 3 targets, complete support: 7 feasible states (see enumeration)
    src, dst = edges([(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)])
    w0 = np.array([1, 2, 3, 3, 2, 1], dtype=np.int32)
    states = enumerate_states(src, dst, w0, 1, 6)
    assert len(states) == 7
    sampler = StrengthSampler(src, dst, np.zeros(len(src), np.int32))
    draws = chain_states(sampler, w0, 14_000, thin=10)
    assert set(draws) == states
    counts = np.array([draws.count(s) for s in sorted(states)])
    expected = len(draws) / len(states)
    chi2 = ((counts - expected) ** 2 / expected).sum()
    assert chi2 < 22.5  # chi2(6) 0.999 quantile


def test_hexagon_only_support_is_reachable():
    # single alternating 6-cycle: no rectangles exist, cycle space dimension 1
    src, dst = edges([(0, 10), (1, 10), (1, 11), (2, 11), (2, 12), (0, 12)])
    w0 = np.array([3, 1, 3, 1, 3, 1], dtype=np.int32)
    stratum = np.zeros(6, np.int32)
    assert freedom(src, dst, stratum, w0).cycle_dim.iloc[0] == 1
    sampler = StrengthSampler(src, dst, stratum)
    draws = chain_states(sampler, w0, 2_000, thin=20)
    assert set(draws) == enumerate_states(src, dst, w0, 1, 4)


@pytest.mark.parametrize("n_cycle", [4, 5])
def test_long_cycle_only_support_is_reachable(n_cycle):
    # a single chordless alternating 8- or 10-cycle: no shorter move exists, cycle space dimension 1
    pairs = [(i, 10 + i) for i in range(n_cycle)] + [((i + 1) % n_cycle, 10 + i) for i in range(n_cycle)]
    src, dst = edges(pairs)
    w0 = np.array([2] * n_cycle + [1] * n_cycle, dtype=np.int32)
    stratum = np.zeros(len(src), np.int32)
    assert freedom(src, dst, stratum, w0).cycle_dim.iloc[0] == 1
    draws = chain_states(StrengthSampler(src, dst, stratum), w0, 600, thin=200)
    assert set(draws) == enumerate_states(src, dst, w0, 1, 3)


def test_hypergeometric_target_matches_enumeration():
    # same 2x3 support as the uniform test; target prod 1/(w-1)! must be hit exactly
    import math
    src, dst = edges([(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)])
    w0 = np.array([1, 2, 3, 3, 2, 1], dtype=np.int32)
    states = sorted(enumerate_states(src, dst, w0, 1, 6))
    p = np.array([1 / np.prod([math.factorial(x - 1) for x in st]) for st in states])
    p /= p.sum()
    sampler = StrengthSampler(src, dst, np.zeros(len(src), np.int32))
    w, draws = w0.copy(), []
    for i in range(14_000):
        w, _ = sampler.run(w, 10, seed=i, target="hypergeometric")
        draws.append(tuple(w.tolist()))
    counts = np.array([draws.count(st) for st in states])
    chi2 = ((counts - len(draws) * p) ** 2 / (len(draws) * p)).sum()
    assert chi2 < 22.5   # chi2(6) 0.999 quantile


def test_start_modes_keep_invariants():
    src, dst, w, sign, block, stratum = random_graph(seed=7)
    sampler = StrengthSampler(src, dst, stratum)
    for mode in ["concentrate", "spread"]:
        x, _ = sampler.run(w, 100_000, seed=1, target=mode)
        inv = check_invariants(src, dst, stratum, w, x, sign, block)
        assert inv["lower_bound_ok"] and all(v == 0 for k, v in inv.items() if k.endswith("max_err"))
    conc, _ = sampler.run(w, 100_000, seed=1, target="concentrate")
    flat, _ = sampler.run(w, 100_000, seed=1, target="spread")
    assert (conc.astype(float) ** 2).sum() > (w.astype(float) ** 2).sum() > (flat.astype(float) ** 2).sum()


def test_strata_never_exchange_mass():
    # rectangle exists only across two strata; nothing may move
    src, dst = edges([(0, 2), (0, 3), (1, 2), (1, 3)])
    w0 = np.array([5, 1, 1, 5], dtype=np.int32)
    stratum = np.array([0, 0, 1, 1], np.int32)
    null, _ = StrengthSampler(src, dst, stratum).run(w0, 10_000, seed=0)
    assert np.array_equal(null, w0)


def test_histogram_shuffle_preserves_stratum_multisets():
    src, dst, w, sign, block, stratum = random_graph(seed=4)
    stratum[:7] = -1
    null = histogram_shuffle(w, stratum, np.random.default_rng(0))
    for s in np.unique(stratum):
        m = stratum == s
        assert np.array_equal(np.sort(w[m]), np.sort(null[m]))
    assert np.array_equal(null[:7], w[:7])
    assert (null != w).mean() > 0.3


@pytest.mark.parametrize("pairs,dim,core", [
    ([(0, 5), (1, 5), (1, 6), (2, 6)], 0, 0),                # path: no freedom
    ([(0, 5), (0, 6), (1, 5), (1, 6), (1, 7)], 1, 4),         # rectangle plus pendant edge
])
def test_freedom_counts(pairs, dim, core):
    src, dst = edges(pairs)
    f = freedom(src, dst, np.zeros(len(src), np.int32), np.ones(len(src), np.int32))
    assert f.cycle_dim.iloc[0] == dim and f.core_edges.iloc[0] == core
