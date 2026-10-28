import numpy as np

from mcns_nulls.surrogates import (MIN_EFFECTIVE, binary_equal, edge_motifs, global_permutation, motif_census,
                                   rewire_reciprocity, type_mean, type_pair_factors)


def toy(n=60, p=0.15, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((n, n)) < p
    np.fill_diagonal(a, False)
    src, dst = np.nonzero(a)
    w = rng.integers(3, 40, len(src))
    return src.astype(np.int64), dst.astype(np.int64), w.astype(np.int64), n, rng


def strengths(src, dst, w, live, n):
    return np.bincount(src[live], w[live], n), np.bincount(dst[live], w[live], n)


def test_global_and_binary_keep_mass_and_support():
    src, dst, w, n, rng = toy()
    live = w >= MIN_EFFECTIVE
    g = global_permutation(w, live, rng)
    assert sorted(g[live]) == sorted(w[live]) and (g[~live] == w[~live]).all()
    b = binary_equal(w, live)
    assert len(set(b[live])) == 1 and (b[live] >= MIN_EFFECTIVE).all()


def test_type_mean_keeps_group_totals_and_support():
    src, dst, w, n, rng = toy()
    live = w >= MIN_EFFECTIVE
    group = (src % 4) * 4 + dst % 4
    t = type_mean(w, live, group, rng)
    for k in np.unique(group[live]):
        m = live & (group == k)
        assert t[m].sum() == w[m].sum() and t[m].max() - t[m].min() <= 1
    assert (t[live] >= MIN_EFFECTIVE).all() and (t[~live] == w[~live]).all()


def test_type_pair_factor_is_shared_within_group():
    src, dst, w, n, rng = toy()
    live = w >= MIN_EFFECTIVE
    group = (src % 3) * 3 + dst % 3
    v = type_pair_factors(w, live, group, 0.3, rng)
    for k in np.unique(group[live]):
        m = live & (group == k) & (w >= 20)
        if m.sum() > 2:
            r = v[m] / w[m]
            assert r.max() - r.min() < 0.1   # one factor per group, up to integer rounding


def test_edge_motifs_match_brute_force():
    src, dst, w, n, _ = toy(n=30, p=0.25)
    live = w >= MIN_EFFECTIVE
    recip, ff = edge_motifs(src, dst, live, n)
    A = np.zeros((n, n), int)
    A[src[live], dst[live]] = 1
    for e in np.flatnonzero(live)[:200]:
        a, b = src[e], dst[e]
        assert recip[e] == bool(A[b, a])
        assert ff[e] == int((A[a] * A[:, b]).sum())


def test_rewire_reciprocity_keeps_degrees_strengths_dyads():
    src, dst, w, n, _ = toy(n=80, p=0.2)
    w = np.where(w >= MIN_EFFECTIVE, (w // 10) * 10 + 6, w)   # coarse weights so equal-weight swaps exist
    live = w >= MIN_EFFECTIVE
    group = np.zeros(len(src), np.int64)
    d2, stats = rewire_reciprocity(src, dst, w, group, live, n, 20000, 3)
    assert stats[2] > 0
    so, si = strengths(src, dst, w, live, n)
    so2, si2 = strengths(src, d2, w, live, n)
    assert (so == so2).all() and (si == si2).all()
    pairs = set(zip(src[live].tolist(), d2[live].tolist()))
    assert len(pairs) == live.sum() and all(a != b for a, b in pairs)
    c0, c1 = motif_census(src, dst, w, live, n), motif_census(src, d2, w, live, n)
    assert c0["mutual_dyads"] == c1["mutual_dyads"]
    assert (d2[~live] == dst[~live]).all()
