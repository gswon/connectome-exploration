"""JAX port of site/src/ratenet.js's connectome rate-model dynamics (Pugliese et al. 2025).

Loads the browser's native w>=3 CSR graph via `networks.load_net("browser", cfg)` -- the same parser
`scripts/04_export_browser_nulls.py:read_browser_graph` and `scripts/09_export_surrogates.py` use -- then
implements the discretized rate update exactly as in site/src/ratenet.js:33-108, as a pure, differentiable
JAX function over a flat (src, dst, weight) edge list. Never a dense N x N matrix: a sub-circuit mask
(brain + VNC minus optic lobe, ~40-60k neurons) would need >=6.4 GB for one float32 N x N matrix, more
than this machine's 5.8 GiB RAM. src/mcns_nulls/bench.py's dense Core is a different, simpler model
(no adaptation/depression/size-scaling) built for the small CX benchmark; it is not reused here.

Reference equation (site/src/ratenet.js:82-104), vectorized over all N neurons every step (the JS
per-neuron early-`continue` and incremental-delta propagation are pure optimizations for an interpreted
per-step loop over mostly-dead neurons -- skipping them gives the exact same arithmetic, see PR notes):
    A'      = A + (dt/adaptTau) * (r - A)
    x       = ext + (sensory ? 0 : inp) - theta * (1 + adaptK * A' / rmax)
    act     = x > 0 ? rmax * tanh(a/rmax * x) : 0
    r'      = r + dt/tau * (act - r)                 # snapped to 0 when act == 0 and r' < snap
    u'      = u + dt * ((1 - u)/depTau - depU * u * r' / 1000)      # Tsodyks-Markram depression
    out'    = r' * u'
    inp'    = scatter-add over edges: inp'[dst] += preFactor[src] * w_eff[edge] * out'[src]
preFactor[i] = (NT_SIGN or modulatorySign)[nt[i]] * b   (ratenet.js:8-9,61); w_eff = weight * gain[src].
`inp` lags `out` by one step, matching the JS's event timing (a neuron's new output affects its targets'
*next* step, not its own current one).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .graph import PROJECT, load_config
from .networks import load_net, type_family

DATA = PROJECT / "site/public/data"
NULLS_DIR = DATA / "nulls"
MIN_EFFECTIVE = 6  # site/public/data/brain_params.json "minSyn"; gate applied at ratenet.js:37
B_SCALE = 0.03  # ratenet.js RATE_DEFAULTS.b

# meta.json "nts" order == ratenet.js NT_SIGN order: unknown, ACh, GABA, Glu, DA, 5HT, OA, histamine.
NT_SIGN = np.array([1, 1, -1, -1, 1, 1, 1, -1], np.float32)  # ratenet.js:8
MODULATORY_NT = (4, 5, 6)  # DA, 5HT, OA -> ratenet.js:61 (k >= 4 && k <= 6)

RATE_DEFAULTS = dict(dt=1.0, b=B_SCALE, aMean=1.0, aStd=0.1, thMean=7.5, thStd=0.6, tauMean=20.0, tauStd=2.0,
                      rmaxMean=200.0, rmaxStd=10.0, snap=0.05, modulatorySign=1.0, maxSizeScale=20.0,
                      adaptK=0.0, adaptTau=200.0, depU=0.0, depTau=300.0)

# site/src/ratenet.js:23 REGION_OF, ported verbatim (region 0 = optic lobe, 1 = central brain, 2 = VNC/periphery).
_OPTIC_LOBE_RE = re.compile(r"^(ol_|visual_projection|visual_centrifugal)")
_PERIPHERAL_RE = re.compile(r"^(vnc_|descending|ascending|sensory_ascending|sensory_descending|efferent_)")


def region_of(superclass: np.ndarray) -> np.ndarray:
    """Per-neuron region code (0=optic lobe, 1=central brain, 2=VNC/periphery), site/src/ratenet.js:23."""
    names = np.asarray(superclass, dtype=object)
    region = np.ones(len(names), np.int8)
    for i, name in enumerate(names):
        name = name or ""
        if _OPTIC_LOBE_RE.match(name):
            region[i] = 0
        elif _PERIPHERAL_RE.match(name):
            region[i] = 2
    return region


def subcircuit_mask(superclass: np.ndarray) -> np.ndarray:
    """brain + VNC minus optic lobe: everything that isn't region 0."""
    return region_of(superclass) != 0


class Edges(NamedTuple):
    src: jnp.ndarray       # int32 [E]
    dst: jnp.ndarray       # int32 [E]
    weight: jnp.ndarray    # float32 [E], already minSyn-gated (zeroed below MIN_EFFECTIVE)
    pre_factor: jnp.ndarray  # float32 [N], per-source-neuron sign*b factor (ratenet.js:61)
    n_nodes: int


class Params(NamedTuple):
    a: jnp.ndarray
    theta: jnp.ndarray
    tau: jnp.ndarray
    rmax: jnp.ndarray
    sensory: jnp.ndarray   # bool [N]
    dt: float = 1.0
    snap: float = 0.05
    adaptK: float = 0.0
    adaptTau: float = 200.0
    depU: float = 0.0
    depTau: float = 300.0


def load_browser_edges(cfg: Optional[dict] = None) -> dict:
    """Native w>=3 browser graph + raw per-neuron NT code (0-7) and size, all aligned to the same index.

    Returns the net's src/dst/weight plus `nt` (raw NT code, needed for ratenet.js's own sign convention
    -- NOT the same as Net.node_sign's 4-way E/I/M/U config bucket, which collapses DA/5HT/OA into one
    "M" value and is used only by the null-generation strata, a different purpose) and `size`.
    """
    cfg = cfg or load_config()
    net = load_net("browser", cfg)
    meta = json.loads((DATA / "meta.json").read_text())
    n = meta["N"]
    nb = np.fromfile(DATA / "neurons.bin", np.uint8)
    # header(8) + bodyId(int64*n) + soma(float32*3*n) + indeg(uint32*n) + outdeg(uint32*n) + cls(uint16*n)
    # -> nt(uint8*n) next; same offset formula as networks.py:_browser / 04_export_browser_nulls.py.
    o = 8 + n * 8 + n * 12 + n * 4 * 2 + n * 2
    nt = nb[o:o + n].astype(np.int32)
    size = np.fromfile(DATA / "neuron_size.bin", np.float32)
    if len(nt) != n or len(size) != n or net.n != n:
        raise ValueError(f"neuron count mismatch: meta={n} nt={len(nt)} size={len(size)} net={net.n}")
    return {"net": net, "nt": nt, "size": size, "meta": meta}


def pre_factor(nt: np.ndarray, modulatory_sign: float = 1.0, b: float = B_SCALE) -> np.ndarray:
    """preFactor[i] = sign(nt[i]) * b, ratenet.js:61 (modulatory NTs use a single shared sign)."""
    sign = NT_SIGN[nt].copy()
    sign[np.isin(nt, MODULATORY_NT)] = modulatory_sign
    return (sign * b).astype(np.float32)


def effective_mask(weight: np.ndarray, min_effective: int = MIN_EFFECTIVE) -> np.ndarray:
    return weight >= min_effective


def apply_null(src: np.ndarray, dst: np.ndarray, weight: np.ndarray, kind: Optional[str],
                data_dir: Path = NULLS_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swap in one of the 11 site/public/data/nulls/ conditions. Every file is length == len(src),
    aligned to native's row order (confirmed by exploration): *.u16 replace `weight` only, *.dst.u32
    replace `dst` only -- `src`/indptr never change (data.js:36-43,51-57 does the identical swap client-side).
    """
    if kind in (None, "native"):
        return src, dst, weight
    n_edges = len(src)
    u16_kinds = {"strength", "histogram", "global", "binary", "typemean", "strength6", "typepair",
                 "motif", "variability"}
    dst_kinds = {"rewire", "rewirerecip"}
    if kind in u16_kinds:
        arr = np.fromfile(data_dir / f"{kind}.u16", np.uint16)
        if len(arr) != n_edges:
            raise ValueError(f"{kind}.u16 has {len(arr)} edges, graph has {n_edges}")
        return src, dst, arr.astype(np.int32)
    if kind in dst_kinds:
        arr = np.fromfile(data_dir / f"{kind}.dst.u32", np.uint32)
        if len(arr) != n_edges:
            raise ValueError(f"{kind}.dst.u32 has {len(arr)} edges, graph has {n_edges}")
        return src, arr.astype(np.int32), weight
    raise ValueError(f"unknown null kind {kind!r}")


def gain_groups(types: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Phase-1 gain grouping: g_i = G[type_family(type(i))], reusing networks.py's existing family
    normalizer instead of inventing a new one."""
    import pandas as pd
    families = pd.Series(types).fillna("").map(type_family).to_numpy()
    names, index = np.unique(families, return_inverse=True)
    return index.astype(np.int32), names.tolist()


def init_params(nt: np.ndarray, size: np.ndarray, superclass: np.ndarray, seed: int = 1,
                 **overrides) -> Params:
    """Truncated-normal per-neuron params, size-scaled like ratenet.js:24-31,46-49. Uses NumPy's RNG
    (not ratenet.js's mulberry32/truncNormal) -- draws need not be bit-identical to the JS reference,
    only the *dynamics equation* does (see tests/test_conncore.py's parity check, which overrides these
    arrays with fixed values on both sides instead of relying on matching RNGs).
    """
    p = {**RATE_DEFAULTS, **overrides}
    rng = np.random.default_rng(seed)
    n = len(size)

    def trunc_normal(mean, std, shape):
        x = rng.normal(mean, std, shape)
        for _ in range(50):
            bad = x <= 0
            if not bad.any():
                break
            x[bad] = rng.normal(mean, std, int(bad.sum()))
        return np.maximum(x, 1e-6).astype(np.float32)

    region = region_of(superclass)
    size_pos = np.where(size > 0, size, np.nan)
    # a region-restricting mask (e.g. subcircuit_mask) can legitimately leave a whole region (optic
    # lobe) with zero neurons here; fall back to 1.0 for that region's reference rather than warning.
    region_median = np.array([np.nanmedian(bucket) if bucket.size and np.isfinite(bucket).any() else 1.0
                              for bucket in (np.where(region == r, size_pos, np.nan) for r in range(3))])
    ref = region_median[region]
    s = np.where(size > 0, np.clip(size / ref, 1.0 / p["maxSizeScale"], p["maxSizeScale"]), 1.0).astype(np.float32)

    a = trunc_normal(p["aMean"], p["aStd"], n) / s
    theta = trunc_normal(p["thMean"], p["thStd"], n) * s
    tau = trunc_normal(p["tauMean"], p["tauStd"], n)
    rmax = trunc_normal(p["rmaxMean"], p["rmaxStd"], n)
    return Params(a=jnp.asarray(a), theta=jnp.asarray(theta), tau=jnp.asarray(tau), rmax=jnp.asarray(rmax),
                  sensory=jnp.zeros(n, bool), dt=float(p["dt"]), snap=float(p["snap"]),
                  adaptK=float(p["adaptK"]), adaptTau=float(p["adaptTau"]), depU=float(p["depU"]),
                  depTau=float(p["depTau"]))


def init_state(n_nodes: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """(r, A, u, inp); ratenet.js constructor: r=A=inp=0, u=1."""
    return jnp.zeros(n_nodes), jnp.zeros(n_nodes), jnp.ones(n_nodes), jnp.zeros(n_nodes)


def step(carry, ext: jnp.ndarray, edges: Edges, params: Params,
         gains: Optional[jnp.ndarray] = None):
    """One discretized update of every neuron, vectorized (site/src/ratenet.js:82-104). `gains` is
    None (native, no scaling) or a [N] array; w_eff_ij = w_ij * gains[i] (gain on each neuron's
    *outgoing* synapses, per docs/PLAN_connectome_rl.md's `w_eff_ij = w_ij . g_i`)."""
    r, A, u, inp = carry
    dt = params.dt
    a1 = A + (dt / params.adaptTau) * (r - A)
    x = ext + jnp.where(params.sensory, 0.0, inp) - params.theta * (1.0 + params.adaptK * a1 / params.rmax)
    act = jnp.where(x > 0, params.rmax * jnp.tanh(params.a / params.rmax * x), 0.0)
    r1 = r + dt / params.tau * (act - r)
    r1 = jnp.where((act == 0.0) & (r1 < params.snap), 0.0, r1)
    u1 = u + dt * ((1.0 - u) / params.depTau - params.depU * u * r1 / 1000.0)
    out1 = r1 * u1
    w_eff = edges.weight if gains is None else edges.weight * gains[edges.src]
    inp1 = jax.ops.segment_sum(edges.pre_factor[edges.src] * w_eff * out1[edges.src], edges.dst,
                                num_segments=edges.n_nodes)
    return (r1, a1, u1, inp1), r1


def unroll(state0, ext_schedule: jnp.ndarray, edges: Edges, params: Params,
           gains: Optional[jnp.ndarray] = None):
    """jax.lax.scan over `step`; ext_schedule is [K, N] (K in [10,20] per one OGBench env step).
    Returns (final_carry, r_trace [K, N])."""
    def f(carry, ext):
        return step(carry, ext, edges, params, gains)
    return jax.lax.scan(f, state0, ext_schedule)


def build_edges(data: dict, kind: Optional[str] = None, mask: Optional[np.ndarray] = None,
                 modulatory_sign: float = 1.0) -> Edges:
    """Assemble an `Edges` ready for `step`/`unroll`: apply a null swap, the minSyn gate, and an
    optional node mask (e.g. `subcircuit_mask`) that drops edges touching excluded nodes and remaps
    node indices to a contiguous 0..n'-1 range."""
    net = data["net"]
    src, dst, weight = apply_null(net.src, net.dst, net.weight, kind)
    weight = np.where(effective_mask(weight), weight, 0).astype(np.float32)
    pf = pre_factor(data["nt"], modulatory_sign=modulatory_sign)
    n = net.n
    if mask is not None:
        keep_edge = mask[src] & mask[dst]
        remap = np.full(n, -1, np.int32)
        remap[mask] = np.arange(mask.sum(), dtype=np.int32)
        src, dst, weight = remap[src[keep_edge]], remap[dst[keep_edge]], weight[keep_edge]
        pf = pf[mask]
        n = int(mask.sum())
    return Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                 pre_factor=jnp.asarray(pf), n_nodes=n)
