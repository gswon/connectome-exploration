import numpy as np

from mcns_nulls.ladder import MIN_EFFECTIVE, _combine, invariants, ladder_null, strength_matched_shuffle


def toy_graph(n=300, p=0.08, seed=0):
    rng = np.random.default_rng(seed)
    adj = rng.random((n, n)) < p
    np.fill_diagonal(adj, False)
    src, dst = np.nonzero(adj)
    w = rng.choice([3, 4, 6, 6, 7, 7, 8, 9, 12], size=len(src)).astype(np.uint16)
    indptr = np.zeros(n + 1, np.int64)
    indptr[1:] = np.cumsum(np.bincount(src, minlength=n))
    gated = np.zeros(n, bool)
    gated[:10] = True
    sign_class = rng.choice([0, 1, 2], n, p=[0.6, 0.35, 0.05])
    type_code = rng.integers(0, 12, n)
    soma = rng.random((n, 3)) * 100
    live = (w >= MIN_EFFECTIVE) & ~gated[dst]
    return dict(n=n, e=len(src), indptr=indptr, src=src.astype(np.int64), dst=dst.astype(np.int64), w=w,
                soma=soma, sign_class=sign_class, type_code=type_code, gated=gated, live=live)


def test_strength_matched_exact_in_strength_and_topology():
    G = toy_graph()
    w, gain = strength_matched_shuffle(G, 3)
    inv = invariants(G, G["dst"], w, gain)
    assert inv["in_strength_by_sign_err"] < 1e-5
    assert inv["edges_retargeted_frac"] == 0
    assert inv["weights_changed_frac"] > 0.3
    lv = G["live"]
    # each source keeps its own weight multiset; inert edges untouched
    for i in range(0, G["n"], 17):
        m = lv & (G["src"] == i)
        assert sorted(w[m]) == sorted(G["w"][m])
    assert (w[~lv] == G["w"][~lv]).all() and (gain[~lv] == 1).all()


def test_ladder_levels_nested_invariants():
    G = toy_graph()
    lv = G["live"]
    res = {}
    for lev in "abcd":
        dst, w, st = ladder_null(G, lev, sweeps=20, seed=5)
        inv = invariants(G, dst, w)
        res[lev] = inv
        assert inv["in_degree_err"] == 0, lev
        assert (dst[~lv] == G["dst"][~lv]).all() and (w[~lv] == G["w"][~lv]).all()
        assert not G["gated"][dst[lv]].any()
        assert len(np.unique(G["src"] * G["n"] + dst)) == G["e"]            # no duplicates
        assert not (G["src"] == dst).any()                                   # no autapses
        assert st["swapped"] > 0, (lev, st)
    assert res["a"]["in_strength_by_sign_err"] > 0.1
    for lev in "bcd":
        assert res[lev]["in_strength_by_sign_err"] < 1e-9 and res[lev]["out_strength_err"] < 1e-9
    for lev in "cd":
        assert res[lev]["type_pair_counts_exact"]
    assert not res["b"]["type_pair_counts_exact"]
    assert res["a"]["edges_retargeted_frac"] >= res["b"]["edges_retargeted_frac"] >= res["c"]["edges_retargeted_frac"] >= res["d"]["edges_retargeted_frac"]


def test_level_d_keeps_distance_bins():
    G = toy_graph()
    lv = G["live"]
    dst, w, _ = ladder_null(G, "d", sweeps=20, seed=1, n_dist_bins=8)
    d0 = np.sqrt(((G["soma"][G["src"][lv]] - G["soma"][G["dst"][lv]]) ** 2).sum(1))
    d1 = np.sqrt(((G["soma"][G["src"][lv]] - G["soma"][dst[lv]]) ** 2).sum(1))
    edges = np.quantile(d0, np.linspace(0, 1, 9)[1:-1])
    k = _combine(G["type_code"][G["src"][lv]], G["type_code"][G["dst"][lv]] * 0)
    h0 = np.unique(_combine(np.searchsorted(edges, d0), G["type_code"][G["src"][lv]]), return_counts=True)
    h1 = np.unique(_combine(np.searchsorted(edges, d1), G["type_code"][G["src"][lv]]), return_counts=True)
    assert len(k) and (h0[0] == h1[0]).all() and (h0[1] == h1[1]).all()
