"""Change report, rewiring invariants, and the relabelling implementation check."""
import numpy as np
import pandas as pd
import torch

from mcns_nulls import bench
from mcns_nulls.changes import change_report
from mcns_nulls.networks import Net
from mcns_nulls.nulls import make_null, rewire_equal_weight


def toy_net(n=60, m=900, seed=0):
    rng = np.random.default_rng(seed)
    pairs = sorted({(int(a), int(b)) for a, b in rng.integers(0, n, (m, 2)) if a != b})
    src, dst = (np.array(x, np.int32) for x in zip(*pairs))
    nodes = pd.DataFrame({"bodyId": np.arange(n) + 1000, "type": [f"T{i % 7}" for i in range(n)],
                          "superclass": ["a" if i % 2 else "b" for i in range(n)], "class": "X"})
    return Net("toy", src, dst, rng.integers(1, 6, len(src)).astype(np.int32),
               rng.integers(0, 2, n).astype(np.int8), ["E", "I"], nodes)


def test_report_identity_is_empty():
    net = toy_net()
    rep = change_report(net, net.weight)
    assert len(rep["edges"]) == 0 and rep["summary"]["l1_rel"] == 0


def test_report_counts_reweighting_and_rewiring():
    net = toy_net()
    src, dst, w, _ = make_null(net, "strength", "superclass", 50, seed=1)
    rep = change_report(net, w, src, dst)
    s = rep["summary"]
    assert s["status_counts"].get("reweighted", 0) == len(rep["edges"]) > 0
    assert all(v == 0 for v in s["invariants"].values())
    assert (rep["edges"].null - rep["edges"].native == rep["edges"].delta).all()

    src, dst, w, _ = make_null(net, "rewire", "superclass", 50, seed=2)
    rep = change_report(net, w, src, dst)
    s = rep["summary"]
    assert s["status_counts"]["added"] == s["status_counts"]["removed"] > 0
    assert all(v == 0 for v in s["invariants"].values())


def test_rewire_preserves_weight_multisets_and_simplicity():
    net = toy_net(seed=3)
    stratum = net.strata("superclass")
    new_dst, stats = rewire_equal_weight(net.src, net.dst, net.weight, stratum, 20_000, seed=0)
    assert stats["swapped"] > 0
    keys = net.src.astype(np.int64) * net.n + new_dst
    assert len(np.unique(keys)) == len(keys) and not (net.src == new_dst).any()
    for node_col, node_new in [(net.src, net.src), (net.dst, new_dst)]:
        for i in range(net.n):
            a = sorted(zip(stratum[node_col == i], net.weight[node_col == i]))
            b = sorted(zip(stratum[node_new == i], net.weight[node_new == i]))
            assert a == b


def test_relabelling_neurons_leaves_computation_unchanged():
    net = toy_net(n=40, m=500, seed=5)
    W = bench.recurrent_matrix(net.n, net.src, net.dst, net.weight, net.node_sign, net.sign_names)
    cfg = {"dt": 20, "tau": 60, "rec_noise": 0.0, "bias": 0.2}
    in_idx = [np.arange(0, 5), np.arange(5, 10), np.arange(10, 15)]
    trials = {"obs": np.random.default_rng(0).random((8, 30, 3)).astype(np.float32),
              "mask": np.r_[np.zeros(20), np.ones(10)][None].repeat(8, 0).astype(np.float32)}
    dev = torch.device("cpu")
    f0, _ = bench.Core(W, 0.05, in_idx, 1.0, cfg, dev).run(trials, 0)
    perm = np.random.default_rng(1).permutation(net.n)          # new label of old neuron i is inv[i]
    inv = np.argsort(perm)
    Wp = W[np.ix_(perm, perm)]
    f1, _ = bench.Core(Wp, 0.05, [inv[ix] for ix in in_idx], 1.0, cfg, dev).run(trials, 0)
    assert np.allclose(f0, f1[:, inv], atol=1e-5)


def test_cx_type_families_are_consistent():
    from mcns_nulls.networks import type_family
    expected = {"PFNa": "PFN", "PFNd": "PFN", "PFGs": "PFG", "PFL1": "PFL", "PFR_a": "PFR", "EPG": "EPG", "EPGt": "EPG",
                "LNO1": "LNO", "LNOa": "LNO", "ExR3": "ExR", "ER4m": "ER", "FB4A": "FB4", "FB6A_c": "FB6",
                "hDeltaB": "hDelta", "vDeltaA_a": "vDelta", "Delta7": "Delta7", "PEN_a(PEN1)": "PEN", "": "untyped"}
    assert {t: type_family(t) for t in expected} == expected


def test_report_rejects_duplicate_pairs():
    import pytest as _pytest
    net = toy_net()
    with _pytest.raises(ValueError):
        change_report(net, np.r_[net.weight, 1], np.r_[net.src, net.src[0]], np.r_[net.dst, net.dst[0]])
