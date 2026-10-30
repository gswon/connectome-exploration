"""Benchmark src/mcns_nulls/conncore_jax.py on this machine (CPU, no GPU) and project the wallclock
cost of a 1,000,000-env-step OGBench training run, per docs/PLAN_connectome_rl.md's Stage 1 ask.

Two measurements, because they answer different questions:
  (a) correctness scale (the tiny graph tests/test_conncore.py uses) -- confirms the functions run,
      not representative of real cost.
  (b) sub-circuit scale (brain + VNC minus optic lobe, via conncore_jax.subcircuit_mask) -- the real
      question: forward-only unroll (isolates the sparse-scatter cost) and forward+backward unroll
      (the actual BPTT cost one OGBench env step would pay), at K=10 and K=20, with JIT warm-up
      separated out from steady-state per-call time.

Writes results/conncore_benchmark.json. Read-only with respect to data/ and site/public/data/.
"""
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from mcns_nulls import conncore_jax as cc
from mcns_nulls.graph import PROJECT


def _timed(fn, *args):
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    compile_s = time.time() - t0
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    steady_s = time.time() - t0
    return compile_s, steady_s


def _bench(edges, params, n, K, label, out):
    gains0 = jnp.ones(n)
    state0 = cc.init_state(n)
    ext = jnp.zeros((K, n))

    fwd = jax.jit(lambda s0, e, p, g: cc.unroll(s0, e, edges, p, g)[1])
    c_fwd, s_fwd = _timed(fwd, state0, ext, params, gains0)

    def loss(g):
        _, r = cc.unroll(state0, ext, edges, params, g)
        return jnp.sum(r[-1])
    bwd = jax.jit(jax.grad(loss))
    c_bwd, s_bwd = _timed(bwd, gains0)

    rec = {"K": K, "n_nodes": n, "n_edges_stored": len(edges.src),
           "n_edges_effective": int((np.asarray(edges.weight) > 0).sum()),
           "forward_only": {"compile_s": round(c_fwd, 4), "steady_s": round(s_fwd, 4),
                             "ms_per_env_step": round(s_fwd / K * 1000, 3)},
           "forward_and_backward": {"compile_s": round(c_bwd, 4), "steady_s": round(s_bwd, 4),
                                     "ms_per_env_step": round(s_bwd / K * 1000, 3)}}
    proj_s = s_bwd / K * 1_000_000
    rec["projected_1e6_env_steps"] = {"seconds": round(proj_s, 1), "hours": round(proj_s / 3600, 2)}
    print(label, json.dumps(rec, indent=2))
    out.append(rec)


def main():
    out = {"machine": "CPU-only VM: 1 vCPU, 5.8 GiB RAM, aarch64, no GPU (see docs/HANDOFF.md)",
           "correctness_scale": [], "subcircuit_scale": []}

    # (a) correctness scale: same tiny random graph tests/test_conncore.py uses.
    rng = np.random.default_rng(0)
    n_tiny = 40
    pairs = list(dict.fromkeys((s, d) for s, d in zip(rng.integers(0, n_tiny, 200), rng.integers(0, n_tiny, 200))
                               if s != d))
    src = np.array([p[0] for p in pairs], np.int32)
    dst = np.array([p[1] for p in pairs], np.int32)
    weight = rng.integers(1, 40, len(pairs)).astype(np.float32)
    nt = rng.integers(0, 8, n_tiny).astype(np.int32)
    tiny_edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                          pre_factor=jnp.asarray(cc.pre_factor(nt)), n_nodes=n_tiny)
    tiny_params = cc.Params(a=jnp.ones(n_tiny), theta=jnp.full(n_tiny, 0.1), tau=jnp.full(n_tiny, 20.0),
                            rmax=jnp.full(n_tiny, 10.0), sensory=jnp.zeros(n_tiny, bool))
    for K in (10, 20):
        _bench(tiny_edges, tiny_params, n_tiny, K, "correctness-scale", out["correctness_scale"])

    # (b) sub-circuit scale: brain + VNC minus optic lobe, native weights, effective (w>=6) gate applied.
    data = cc.load_browser_edges()
    superclass = data["net"].nodes["superclass"].to_numpy()
    mask = cc.subcircuit_mask(superclass)
    edges = cc.build_edges(data, kind=None, mask=mask)
    n = edges.n_nodes
    params = cc.init_params(data["nt"][mask], data["size"][mask], superclass[mask], seed=1)
    for K in (10, 20):
        _bench(edges, params, n, K, "subcircuit-scale", out["subcircuit_scale"])

    dest = PROJECT / "results/conncore_benchmark.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
