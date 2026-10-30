"""Tests for src/mcns_nulls/conncore_jax.py: the JAX port of site/src/ratenet.js's rate dynamics.

Three checks asked for, following this repo's existing test style (tiny hand-built graphs, no
fixtures/conftest -- see tests/test_nulls.py / tests/test_changes_bench.py):
  1. gain=1 reproduces native (ungained) dynamics -- internal consistency.
  2. jax.grad of a scalar readout w.r.t. per-neuron gains matches central finite differences.
  3. parity vs a real site/src/ratenet.js run, dumped by site/scripts/conncore_parity_dump.mjs into
     tests/fixtures/conncore_parity.json (regenerate with `node scripts/conncore_parity_dump.mjs`
     from site/ -- Node is installed on this VM; the fixture is checked in so pytest itself never
     needs Node at test time).
Plus a null-swap smoke check (apply_null round-trips shape/length for all 11 conditions).
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mcns_nulls import conncore_jax as cc

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "conncore_parity.json"


def _tiny_graph(n=14, m=35, seed=0):
    """Small random directed graph, same style as tests/test_nulls.py:random_graph."""
    rng = np.random.default_rng(seed)
    cand = list(zip(rng.integers(0, n, m * 2).tolist(), rng.integers(0, n, m * 2).tolist()))
    pairs = list(dict.fromkeys((s, d) for s, d in cand if s != d))[:m]
    src = np.array([p[0] for p in pairs], np.int32)
    dst = np.array([p[1] for p in pairs], np.int32)
    weight = rng.integers(1, 40, len(pairs)).astype(np.float32)
    nt = rng.integers(0, 8, n).astype(np.int32)
    return src, dst, weight, nt


def _params(n, seed=1, **overrides):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.7, 1.3, n).astype(np.float32)
    theta = rng.uniform(0.05, 0.3, n).astype(np.float32)
    tau = rng.uniform(10, 25, n).astype(np.float32)
    rmax = rng.uniform(8, 15, n).astype(np.float32)
    p = dict(adaptK=0.0, adaptTau=200.0, depU=0.0, depTau=300.0, dt=1.0, snap=0.05)
    p.update(overrides)
    return cc.Params(a=jnp.asarray(a), theta=jnp.asarray(theta), tau=jnp.asarray(tau), rmax=jnp.asarray(rmax),
                      sensory=jnp.zeros(n, bool), **p)


def test_gain_one_matches_native():
    src, dst, weight, nt = _tiny_graph()
    n = int(max(src.max(), dst.max())) + 1
    edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                      pre_factor=jnp.asarray(cc.pre_factor(nt)), n_nodes=n)
    params = _params(n)
    ext = jnp.zeros((5, n)).at[:, 0].set(3.0)
    state0 = cc.init_state(n)
    _, r_native = cc.unroll(state0, ext, edges, params, gains=None)
    _, r_gain1 = cc.unroll(state0, ext, edges, params, gains=jnp.ones(n))
    assert np.allclose(r_native, r_gain1, atol=1e-4)


def test_grad_matches_finite_difference():
    src, dst, weight, nt = _tiny_graph()
    n = int(max(src.max(), dst.max())) + 1
    edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                      pre_factor=jnp.asarray(cc.pre_factor(nt)), n_nodes=n)
    params = _params(n)
    ext = jnp.zeros((6, n)).at[:, 0].set(3.0)
    state0 = cc.init_state(n)

    def loss(gains):
        _, r = cc.unroll(state0, ext, edges, params, gains=gains)
        return jnp.sum(r[-1])

    gains0 = jnp.ones(n) * 1.1
    analytic = np.asarray(jax.grad(loss)(gains0))
    h = 1e-3
    fd = np.array([(loss(gains0.at[i].add(h)) - loss(gains0.at[i].add(-h))) / (2 * h) for i in range(n)])
    assert np.allclose(analytic, fd, atol=5e-3, rtol=5e-2)


def test_parity_vs_ratenet_js_dump():
    if not FIXTURE.exists():
        pytest.skip(f"{FIXTURE} missing -- regenerate with `node scripts/conncore_parity_dump.mjs` from site/")
    d = json.loads(FIXTURE.read_text())
    n = d["N"]
    indptr = np.array(d["indptr"], np.int64)
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    dst = np.array(d["indices"], np.int32)
    weight = np.array(d["weights"], np.float32)
    pf = cc.pre_factor(np.array(d["nt"], np.int32), modulatory_sign=1.0)
    edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                      pre_factor=jnp.asarray(pf), n_nodes=n)
    ext = jnp.tile(jnp.zeros(n).at[0].set(d["ext0"]), (d["K"], 1))
    state0 = cc.init_state(n)
    base_params = cc.Params(a=jnp.asarray(d["a"], jnp.float32), theta=jnp.asarray(d["theta"], jnp.float32),
                             tau=jnp.asarray(d["tau"], jnp.float32), rmax=jnp.asarray(d["rmax"], jnp.float32),
                             sensory=jnp.zeros(n, bool), adaptK=0.0, depU=0.0)
    _, r_base = cc.unroll(state0, ext, edges, base_params, gains=None)
    assert np.allclose(np.asarray(r_base), np.array(d["base"]), atol=2e-4)

    ad_params = base_params._replace(adaptK=0.5, adaptTau=50.0, depU=0.3, depTau=40.0)
    _, r_ad = cc.unroll(state0, ext, edges, ad_params, gains=None)
    assert np.allclose(np.asarray(r_ad), np.array(d["adapt_depress"]), atol=2e-4)


@pytest.mark.parametrize("kind", [None, "native", "strength", "histogram", "global", "binary",
                                  "typemean", "strength6", "typepair", "motif", "variability",
                                  "rewire", "rewirerecip"])
def test_apply_null_kinds_recognized(kind, tmp_path):
    # Synthetic data dir with one tiny file per kind -- doesn't touch the real multi-GB nulls/.
    src = np.arange(5, dtype=np.int32)
    dst = (src + 1) % 5
    weight = np.array([1, 2, 3, 4, 5], np.int32)
    if kind in (None, "native"):
        s2, d2, w2 = cc.apply_null(src, dst, weight, kind, data_dir=tmp_path)
        assert np.array_equal(s2, src) and np.array_equal(d2, dst) and np.array_equal(w2, weight)
        return
    if kind in {"rewire", "rewirerecip"}:
        (tmp_path / f"{kind}.dst.u32").write_bytes(np.array([4, 3, 2, 1, 0], np.uint32).tobytes())
        s2, d2, w2 = cc.apply_null(src, dst, weight, kind, data_dir=tmp_path)
        assert np.array_equal(s2, src) and np.array_equal(w2, weight) and not np.array_equal(d2, dst)
    else:
        (tmp_path / f"{kind}.u16").write_bytes(np.array([9, 8, 7, 6, 5], np.uint16).tobytes())
        s2, d2, w2 = cc.apply_null(src, dst, weight, kind, data_dir=tmp_path)
        assert np.array_equal(s2, src) and np.array_equal(d2, dst) and not np.array_equal(w2, weight)


def test_apply_null_rejects_wrong_length(tmp_path):
    src = np.arange(5, dtype=np.int32)
    (tmp_path / "strength.u16").write_bytes(np.array([1, 2, 3], np.uint16).tobytes())
    with pytest.raises(ValueError):
        cc.apply_null(src, src, src, "strength", data_dir=tmp_path)


def test_region_of_and_subcircuit_mask():
    superclass = np.array(["ol_intrinsic", "cb_intrinsic", "vnc_intrinsic", "descending_neuron", "ascending_neuron"])
    assert cc.region_of(superclass).tolist() == [0, 1, 2, 2, 2]
    assert cc.subcircuit_mask(superclass).tolist() == [False, True, True, True, True]
