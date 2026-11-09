"""Nested null ladder + strength-matched shuffle for the browser LIF model (autoresearch loop).

All nulls act on the *effective* graph the model integrates: edges of graph_w3.bin with
w >= MIN_EFFECTIVE (the minSyn gate) whose target is not externally driven (sensory superclasses
and flyvis-driven optic neurons; input onto those is dropped by writeGraph). Every other edge is
inert in the model and stays exactly where it is. Signs are per source neuron (Dale's law), so
every null here keeps each neuron's sign.

Conditions (outputs aligned with graph_w3.bin's CSR; rows keep their source):

  strength_matched   per source: permute its effective weights among its existing targets, then
                     rescale each target's incoming edges (edgeGain) so its effective E and I
                     in-strength equal native exactly. Topology and out-degree exact.
  ladder level a     degree: target swaps a->b, c->d => a->d, c->b over all effective edges, then
                     one global permutation of effective weights. Keeps in/out degree only.
  ladder level b     + strength: swaps only between edges of equal weight and equal source sign.
                     Keeps in/out degree, in/out strength, in-strength by sign.
  ladder level c     + cell-type blocks: b, and the two edges share the source type or the
                     target type. Keeps every (sign, pre type, post type) edge count and weight
                     multiset: a degree- and strength-corrected microcanonical SBM on cell types.
  ladder level d     + space: c, and each new edge falls in the same soma-distance quantile bin
                     as the edge it replaces. Keeps the distance-bin histogram of every type pair.

The swap proposal ignores the current wiring (invalid swaps are rejected, not resampled), and the
partner groups are invariant under accepted swaps, so the kernel is symmetric: the chain targets the
uniform distribution on the reachable configurations of each level. Reachability is not proven.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

MIN_EFFECTIVE = 6   # site/public/data/brain_params.json "minSyn"


# ---------------------------------------------------------------- graph used by the browser model
def load_site_graph(data_dir: Path, vision_map: Path | None = None) -> dict:
    """graph_w3.bin CSR + per-neuron attributes, plus the effective-edge mask."""
    meta = json.loads((data_dir / "meta.json").read_text())
    n = meta["N"]
    g = np.fromfile(data_dir / "graph_w3.bin", np.uint8)
    e = int(g[:8].view(np.uint32)[1])
    o = 8
    indptr = g[o:o + (n + 1) * 4].view(np.uint32).astype(np.int64); o += (n + 1) * 4
    dst = g[o:o + e * 4].view(np.uint32).astype(np.int64); o += e * 4
    w = g[o:o + e * 2].view(np.uint16).copy()
    src = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    nb = np.fromfile(data_dir / "neurons.bin", np.uint8)
    o = 8 + n * 8
    soma = nb[o:o + n * 12].view(np.float32).reshape(n, 3).astype(np.float64); o += n * 12 + n * 8
    cls = nb[o:o + n * 2].view(np.uint16).astype(np.int64); o += n * 2 + n   # skip nt
    sc = nb[o:o + n].astype(np.int64); o += n
    side = nb[o:o + n].astype(np.int64)
    sgn = np.fromfile(data_dir / "ntsign.bin", np.float32)
    sign_class = np.where(sgn > 0, 0, np.where(sgn < 0, 1, 2)).astype(np.int64)   # E, I, other
    names = [t if t else f"__untyped_{i}" for i, t in enumerate(meta["types"])]
    _, type_code = np.unique(np.asarray(names), return_inverse=True)
    gated = np.array([("sensory" in meta["superclasses"][k]) for k in sc])
    if vision_map is not None and vision_map.exists():
        vm = json.loads(vision_map.read_text())
        for sd in ("L", "R"):
            for p in vm["eyes"][sd]["pairs"]:
                gated[p[0]] = True
    live = (w >= MIN_EFFECTIVE) & ~gated[dst]
    soma, soma_imputed = impute_soma(soma, type_code.astype(np.int64), side, sc)
    return dict(soma_imputed=soma_imputed, meta=meta, n=n, e=e, indptr=indptr, src=src, dst=dst, w=w, soma=soma, cls=cls, sc=sc,
                side=side, sign_class=sign_class, type_code=type_code.astype(np.int64), gated=gated, live=live)


def impute_soma(soma, type_code, side, sc):
    """15% of neurons (mostly optic-lobe intrinsic and sensory) have no soma location. Fill each with
    the mean soma of its (cell type, side), else its (superclass, side), else its superclass."""
    soma = soma.copy()
    bad = ~np.isfinite(soma).all(1)
    for key in (type_code * 4 + side, sc * 4 + side, sc):
        ok = np.isfinite(soma).all(1) & ~bad
        m = key.max() + 1
        cnt = np.bincount(key[ok], minlength=m)
        mean = np.stack([np.bincount(key[ok], soma[ok, k], m) for k in range(3)], 1)
        todo = ~np.isfinite(soma).all(1) & (cnt[key] > 0)
        soma[todo] = mean[key[todo]] / cnt[key[todo], None]
    rest = ~np.isfinite(soma).all(1)
    soma[rest] = soma[~rest].mean(0)
    return soma, bad


def effective_mask(G, dst, w):
    """Edges that carry current in the model for a given wiring: w >= gate, target not driven."""
    return (w >= MIN_EFFECTIVE) & ~G["gated"][dst]


def in_strength_by_sign(G, dst, w, gain=None):
    """(n, 3) effective in-strength per target and source sign class (E, I, other)."""
    lv = effective_mask(G, dst, w)
    val = w[lv].astype(np.float64) * (1.0 if gain is None else gain[lv])
    return np.bincount(dst[lv] * 3 + G["sign_class"][G["src"][lv]], val, G["n"] * 3).reshape(-1, 3)


def out_strength(G, w, gain=None, dst=None):
    lv = effective_mask(G, G["dst"] if dst is None else dst, w)
    val = w[lv].astype(np.float64) * (1.0 if gain is None else gain[lv])
    return np.bincount(G["src"][lv], val, G["n"])


# ---------------------------------------------------------------- strength-matched shuffle
def strength_matched_shuffle(G, seed: int):
    """Permute each source's effective weights among its own effective targets, then a per-target,
    per-sign gain restores native effective in-strength. Returns (weights u16, edgegain f32)."""
    rng = np.random.default_rng(seed)
    w = G["w"].copy()
    lv = np.flatnonzero(G["live"])
    # random keys sorted within source rows -> independent per-row permutation in one vectorised pass
    order = lv[np.lexsort((rng.random(len(lv)), G["src"][lv]))]   # lv is sorted by src already
    w[lv] = G["w"][order]
    nat = in_strength_by_sign(G, G["dst"], G["w"])
    shf = in_strength_by_sign(G, G["dst"], w)
    ratio = np.divide(nat, shf, out=np.ones_like(nat), where=shf > 0)
    gain = np.ones(G["e"], np.float32)
    gain[lv] = ratio[G["dst"][lv], G["sign_class"][G["src"][lv]]]
    return w, gain


# ---------------------------------------------------------------- constrained target swaps
def _groups(key):
    """Group slots by key: (order, ptr, gid per slot index in `key`)."""
    srt = np.argsort(key, kind="stable")
    ks = key[srt]
    new = np.ones(len(ks), bool)
    new[1:] = ks[1:] != ks[:-1]
    ptr = np.append(np.flatnonzero(new), len(ks)).astype(np.int64)
    gid = np.empty(len(key), np.int64)
    gid[srt] = np.cumsum(new) - 1
    return srt.astype(np.int64), ptr, gid


def _combine(*keys):
    k = np.zeros(len(keys[0]), np.int64)
    for x in keys:
        x = np.asarray(x, np.int64)
        k = k * (int(x.max()) + 1) + x
    return k


@njit(cache=True)
def _dist(soma, x, y):
    return np.sqrt(((soma[x] - soma[y]) ** 2).sum())


@njit(cache=True)
def _swap_chain(src, dst, slots, o1, p1, g1, o2, p2, g2, soma, edges_all_src, edges_all_dst,
                bin_edges, use_dist, n, n_steps, seed, stats):
    """slots: effective edge ids; (o, p, g): partner groups over slot positions (two schemes,
    picked at random each step; pass the same arrays twice for one scheme)."""
    np.random.seed(seed)
    exists = dict()
    for e in range(len(edges_all_src)):
        exists[edges_all_src[e] * n + edges_all_dst[e]] = 1
    m = len(slots)
    for _ in range(n_steps):
        stats[0] += 1
        i1 = np.random.randint(m)
        if np.random.random() < 0.5:
            gg, oo = g1[i1], o1
            lo, hi = p1[gg], p1[gg + 1]
        else:
            gg, oo = g2[i1], o2
            lo, hi = p2[gg], p2[gg + 1]
        if hi - lo < 2:
            stats[1] += 1
            continue
        i2 = oo[lo + np.random.randint(hi - lo)]
        e1, e2 = slots[i1], slots[i2]
        a, b, c, d = src[e1], dst[e1], src[e2], dst[e2]
        if e1 == e2 or a == c or b == d or a == d or c == b:
            continue
        if (a * n + d) in exists or (c * n + b) in exists:
            stats[2] += 1
            continue
        if use_dist:
            ok = (np.searchsorted(bin_edges, _dist(soma, a, b)) == np.searchsorted(bin_edges, _dist(soma, a, d))
                  and np.searchsorted(bin_edges, _dist(soma, c, d)) == np.searchsorted(bin_edges, _dist(soma, c, b)))
            if not ok:
                stats[3] += 1
                continue
        del exists[a * n + b]
        del exists[c * n + d]
        exists[a * n + d] = 1
        exists[c * n + b] = 1
        dst[e1] = d
        dst[e2] = b
        stats[4] += 1


LEVELS = ("a", "b", "c", "d")


def ladder_null(G, level: str, sweeps: float, seed: int, n_dist_bins: int = 16):
    """One draw of ladder `level`. Returns (dst int64, weights u16, stats dict)."""
    assert level in LEVELS
    slots = np.flatnonzero(G["live"]).astype(np.int64)
    s_src, s_w = G["src"][slots], G["w"][slots].astype(np.int64)
    s_sign = G["sign_class"][s_src]
    s_tsrc = G["type_code"][s_src]
    use_dist = level == "d"
    dist = np.sqrt(((G["soma"][s_src] - G["soma"][G["dst"][slots]]) ** 2).sum(1))
    bin_edges = np.quantile(dist, np.linspace(0, 1, n_dist_bins + 1)[1:-1])
    if use_dist and not np.isfinite(bin_edges).all():
        raise ValueError("non-finite soma distances: level d would silently equal level c")
    dst = G["dst"].copy()
    stats = np.zeros(5, np.int64)
    # Levels c/d alternate two partner schemes (same source type / same target type). A target-type
    # group goes stale once a source-type swap moves a slot's target, so the schemes run in separate
    # rounds and groups are rebuilt from the current wiring before each round. Every round is a
    # symmetric kernel with uniform stationary law on the level's reachable set; so is the composition.
    rounds = 1 if level in ("a", "b") else 4
    steps = int(sweeps * len(slots)) // rounds
    for r in range(rounds):
        if level == "a":
            key = np.zeros(len(slots), np.int64)
        elif level == "b":
            key = _combine(s_w, s_sign)
        elif r % 2 == 0:
            key = _combine(s_w, s_sign, s_tsrc)
        else:
            key = _combine(s_w, s_sign, G["type_code"][dst[slots]])
        o, p, g = _groups(key)
        _swap_chain(G["src"], dst, slots, o, p, g, o, p, g, G["soma"], G["src"], dst.copy(),
                    bin_edges, use_dist, G["n"], steps, seed * 101 + r, stats)
    w = G["w"].copy()
    if level == "a":
        rng = np.random.default_rng(seed + 7919)
        w[slots] = G["w"][slots][rng.permutation(len(slots))]
    st = dict(zip(["tried", "singleton_group", "duplicate", "distance_reject", "swapped"], stats.tolist()))
    st["edges_retargeted_frac"] = float((dst[slots] != G["dst"][slots]).mean())
    if use_dist and st["distance_reject"] == 0:
        raise RuntimeError("level d: the distance constraint never rejected a swap")
    return dst, w, st


def invariants(G, dst, w, gain=None):
    """Max relative errors of the effective invariants vs native (for logging, not trust)."""
    lv = G["live"]
    n = G["n"]
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1)))
    nat_in, nul_in = in_strength_by_sign(G, G["dst"], G["w"]), in_strength_by_sign(G, dst, w, gain)
    out = {
        "in_degree_err": rel(np.bincount(G["dst"][lv], minlength=n), np.bincount(dst[lv], minlength=n)),
        "in_strength_by_sign_err": rel(nat_in, nul_in),
        "in_strength_E_median_rel": float(np.median(np.abs(nul_in[:, 0] - nat_in[:, 0])[nat_in[:, 0] > 0] / nat_in[:, 0][nat_in[:, 0] > 0])),
        "in_strength_I_median_rel": float(np.median(np.abs(nul_in[:, 1] - nat_in[:, 1])[nat_in[:, 1] > 0] / nat_in[:, 1][nat_in[:, 1] > 0])),
        "out_strength_err": rel(out_strength(G, G["w"]), out_strength(G, w, gain, dst)),
        "out_strength_median_rel": float(np.median(np.abs(out_strength(G, w, gain, dst) - out_strength(G, G["w"]))[out_strength(G, G["w"]) > 0] / out_strength(G, G["w"])[out_strength(G, G["w"]) > 0])),
        "effective_edges_null": int(effective_mask(G, dst, w).sum()),
        "edges_retargeted_frac": float((dst[lv] != G["dst"][lv]).mean()),
        "weights_changed_frac": float((w[lv] != G["w"][lv]).mean()),
    }
    tp = lambda d: np.unique(_combine(G["sign_class"][G["src"][lv]], G["type_code"][G["src"][lv]], G["type_code"][d[lv]]), return_counts=True)
    ka, ca = tp(G["dst"])
    kb, cb = tp(dst)
    out["type_pair_counts_exact"] = bool(len(ka) == len(kb) and (ka == kb).all() and (ca == cb).all())
    return out


def ladder_trajectory(G, level: str, checkpoints, seed: int, n_dist_bins: int = 16, plateau_tol=None, log=None):
    """Run one level-(level) chain on the full effective graph and record, at cumulative sweep counts
    `checkpoints`, the fraction of slots retargeted and the Jaccard similarity of the effective edge
    set to native (|E ∩ E'| / |E ∪ E'|; an edge counts as kept wherever it sits). Level a's weight
    permutation does not affect topology, so it is skipped. Stops early once Jaccard changes by less
    than plateau_tol between consecutive checkpoints (if given)."""
    slots = np.flatnonzero(G["live"]).astype(np.int64)
    s_src, s_w = G["src"][slots], G["w"][slots].astype(np.int64)
    s_sign, s_tsrc = G["sign_class"][s_src], G["type_code"][s_src]
    dist = np.sqrt(((G["soma"][s_src] - G["soma"][G["dst"][slots]]) ** 2).sum(1))
    bin_edges = np.quantile(dist, np.linspace(0, 1, n_dist_bins + 1)[1:-1])
    native = np.sort(G["src"][slots] * G["n"] + G["dst"][slots])
    dst = G["dst"].copy()
    stats = np.zeros(5, np.int64)
    done, r, out = 0.0, 0, []
    for cp in checkpoints:
        chunk = cp - done
        rounds = 1 if level in ("a", "b") else 2
        for k in range(rounds):
            if level == "a":
                key = np.zeros(len(slots), np.int64)
            elif level == "b":
                key = _combine(s_w, s_sign)
            elif r % 2 == 0:
                key = _combine(s_w, s_sign, s_tsrc)
            else:
                key = _combine(s_w, s_sign, G["type_code"][dst[slots]])
            o, p, g = _groups(key)
            _swap_chain(G["src"], dst, slots, o, p, g, o, p, g, G["soma"], G["src"], dst.copy(),
                        bin_edges, level == "d", G["n"], int(chunk / rounds * len(slots)), seed * 1009 + r, stats)
            r += 1
        done = cp
        cur = G["src"][slots] * G["n"] + dst[slots]
        shared = int(np.isin(cur, native, assume_unique=False).sum())
        jac = shared / (2 * len(slots) - shared)
        rec = {"sweeps": float(cp), "jaccard": jac, "retargeted": float((dst[slots] != G["dst"][slots]).mean()),
               "accepted_swaps": int(stats[4])}
        out.append(rec)
        if log:
            log(level, rec)
        if plateau_tol is not None and len(out) > 1 and abs(out[-2]["jaccard"] - jac) < plateau_tol:
            break
    return out
