"""Null draws for the full-brain experiments (.conn-agents/tasks/fullbrain-plan-v2.md §2.2, §5, §7.1).

Every draw is a function of the native browser graph (graph_w3.bin, every w >= 3 edge, CSR order)
and of SeedSequence([base, method_id, role, index]), role 0 = hub, 1 = spoke. Method ids are fixed.

  strength6, motif, typepair  strength MCMC on the effective edges (w >= 6, lower bound 6), 16 sweeps
  strength                    legacy v1: strength MCMC on every w >= 3 edge, lower bound 3, 16 sweeps
  rewire2                     rewire_equal_weight on the FULL w >= 3 arrays; inert edges (w < 6) and
                              autapses sit at stratum -1, so they block collisions and never move
  rewirerecip2                rewire_reciprocity(collide_all=True) on the full arrays, 8 sweeps
  global, histogram           independent uniform permutations (histogram = legacy v1 on w >= 3)
  variability                 independent draws (descriptive)
  binary, typemean, ablate_lplc2gf   one graph each (ablate: LPLC2->DNp01 and LC4->DNp01 set to 0)

The first six use the Besag-Clifford hub (nulls.besag_clifford): one leg from native to the hub,
then every spoke is one leg from the hub. What keeps that test exact: the proposal count per leg
is fixed (same on hub and spoke legs), the target is "uniform", strata / supports / autapse
exclusions / motif classes come from native only, and each leg starts from its actual incoming
state (rewire occupancy is rebuilt from that state, never from a native blacklist).
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from mcns_nulls.nulls import DEFAULT_K_PROBS, StrengthSampler, besag_clifford, histogram_shuffle, rewire_equal_weight
from mcns_nulls.surrogates import (MIN_EFFECTIVE, binary_equal, edge_motifs, global_permutation, homologue_sigma,
                                   motif_class, rewire_reciprocity, type_mean, type_pair_factors)

LEGACY_LOWER = 3                 # v1 strength / histogram act on every w >= 3 edge (scripts/04)
DEFAULT_BASE = 20261112
HUB, SPOKE = 0, 1
METHOD_IDS = {"global": 1, "histogram": 2, "strength": 3, "strength6": 4, "motif": 5, "typepair": 6,
              "rewire2": 7, "rewirerecip2": 8, "variability": 9, "binary": 10, "typemean": 11,
              "ablate_lplc2gf": 12}
# method -> (scheme, sweeps per leg, B), plan v2 §2.2
METHODS = {"strength6": ("hub", 16, 199), "motif": ("hub", 16, 199), "typepair": ("hub", 16, 199),
           "strength": ("hub", 16, 199), "rewire2": ("hub", 8, 199), "rewirerecip2": ("hub", 8, 199),
           "global": ("independent", None, 199), "histogram": ("independent", None, 199),
           "variability": ("independent", None, 19), "binary": ("single", None, 1),
           "typemean": ("single", None, 1), "ablate_lplc2gf": ("single", None, 1)}
TOPOLOGY = {"rewire2", "rewirerecip2"}
ABLATE_PRE, ABLATE_POST = ("LPLC2", "LC4"), "DNp01"
MOTIF_RADIX = 8                  # motif_class values are 0..7 (reciprocal flag x 4 triangle bins)


# ------------------------------------------------------------------ seeds
def seed_entropy(base: int, method: str, role: int, index: int) -> list[int]:
    return [int(base), METHOD_IDS[method], int(role), int(index)]


def seed_sequence(base, method, role, index) -> np.random.SeedSequence:
    return np.random.SeedSequence(seed_entropy(base, method, role, index))


def kernel_seed(base, method, role, index) -> int:
    """uint32 seed for the numba kernels (np.random.seed inside njit)."""
    return int(seed_sequence(base, method, role, index).generate_state(1, np.uint32)[0])


# ------------------------------------------------------------------ native graph
def strata(*keys):
    """Compressed id of the key tuple per edge (same code as scripts/09 `strata`)."""
    k = np.zeros(len(keys[0]), np.int64)
    for x in keys:
        k = k * (int(x.max()) + 1) + x
    return np.unique(k, return_inverse=True)[1].astype(np.int64)


def type_codes(types) -> np.ndarray:
    """Cell-type code per neuron; every untyped neuron is its own type (scripts/09 read_types)."""
    names = [x if x else f"__untyped_{i}" for i, x in enumerate(types)]
    return np.unique(np.asarray(names), return_inverse=True)[1].astype(np.int64)


def recip_candidates(src, dst, live, n) -> np.ndarray:
    """Edge-id mask of the edges rewire_reciprocity may move: live edges whose reverse pair is not live."""
    e = np.flatnonzero(live)
    mask = np.zeros(len(src), bool)
    if not len(e):
        return mask
    keys = np.sort(src[e] * n + dst[e])
    rev = dst[e] * n + src[e]
    pos = np.minimum(np.searchsorted(keys, rev), len(keys) - 1)
    mask[e[keys[pos] != rev]] = True
    return mask


def duplicates(src, dst, n) -> int:
    k = src * n + dst
    return int(len(k) - len(np.unique(k)))


class Native:
    """Native browser graph plus everything derived from it once (strata, motif classes, masks)."""

    def __init__(self, src, dst, w, n, node_sign, sc, types, side):
        self.src = np.ascontiguousarray(src, np.int64)
        self.dst = np.ascontiguousarray(dst, np.int64)
        self.w = np.ascontiguousarray(w, np.int64)
        self.n = int(n)
        if max(self.src.max(), self.dst.max()) >= self.n:
            raise ValueError("edge endpoint >= neuron count")
        if duplicates(self.src, self.dst, self.n):
            raise ValueError("native graph has duplicate (pre, post) pairs")
        self.node_sign = np.asarray(node_sign, np.int64)
        self.sc = np.asarray(sc, np.int64)
        self.side = np.asarray(side, np.int64)
        self.types = np.asarray(types, dtype=object)
        self.live = self.w >= MIN_EFFECTIVE
        self.autapse = self.src == self.dst
        self.sgn = self.node_sign[self.src]

    @cached_property
    def tcode(self):
        return type_codes(self.types)

    @cached_property
    def super_st(self):
        return strata(self.sgn, self.sc[self.src], self.sc[self.dst])

    @cached_property
    def type_st(self):
        return strata(self.sgn, self.tcode[self.src], self.tcode[self.dst])

    @cached_property
    def motifs(self):
        return edge_motifs(self.src, self.dst, self.live, self.n)

    @cached_property
    def mclass(self):
        return motif_class(*self.motifs)

    @cached_property
    def motif_st(self):
        return strata(self.sgn, self.sc[self.src], self.sc[self.dst], self.mclass)

    @cached_property
    def sigma(self):
        return homologue_sigma(self.src, self.dst, self.w, self.live, self.tcode, self.tcode, self.side)

    @cached_property
    def recip_cand(self):
        return recip_candidates(self.src, self.dst, self.live & ~self.autapse, self.n)

    @cached_property
    def ablation_mask(self):
        pre = np.isin(self.types, ABLATE_PRE)
        post = self.types == ABLATE_POST
        return pre[self.src] & post[self.dst]


# ------------------------------------------------------------------ kernels (one leg = fixed proposals)
_K_PROBS = {str(k): v for k, v in DEFAULT_K_PROBS.items()}


class StrengthKernel:
    topology = False

    def __init__(self, nat, stratum, edges, lower, sweeps, strata_name, proposals=None):
        st = stratum[edges].copy()
        st[nat.src[edges] == nat.dst[edges]] = -1          # autapses frozen
        self.idx, self.lower = edges, int(lower)
        self.sampler = StrengthSampler(nat.src[edges], nat.dst[edges], st, lower)
        self.proposals = int(sweeps * len(edges)) if proposals is None else int(proposals)
        self.config = {"kernel": "StrengthSampler", "target": "uniform", "k_probs": _K_PROBS,
                       "strata": strata_name, "lower_bound": self.lower, "acted_edges": int(len(edges)),
                       "autapses": "frozen", "sweeps": sweeps, "proposals": self.proposals}

    def step(self, w, seed):
        sub, stats = self.sampler.run(w[self.idx], self.proposals, seed, "uniform")
        out = w.copy()
        out[self.idx] = sub
        return out, stats


class RewireKernel:
    """rewire2: full arrays, inert edges and autapses at stratum -1 (no library change)."""
    topology = True

    def __init__(self, nat, sweeps, proposals=None):
        self.nat = nat
        self.stratum = nat.super_st.copy()
        self.stratum[~nat.live | nat.autapse] = -1
        self.proposals = int(sweeps * nat.live.sum()) if proposals is None else int(proposals)
        self.config = {"kernel": "rewire_equal_weight", "target": "uniform", "strata": "superclass_block x weight",
                       "arrays": "all w>=3 edges; inert (w<6) and autapses at stratum -1",
                       "acted_edges": int((self.stratum >= 0).sum()), "sweeps": sweeps,
                       "proposals": self.proposals}

    def step(self, d, seed):
        return rewire_equal_weight(self.nat.src, np.asarray(d, np.int64), self.nat.w, self.stratum,
                                   self.proposals, seed)


class RecipKernel:
    """rewirerecip2: rewire_reciprocity with the all-edge collision set (collide_all=True)."""
    topology = True

    def __init__(self, nat, sweeps, proposals=None):
        self.nat, self.group = nat, nat.super_st
        self.live = nat.live & ~nat.autapse
        self.proposals = int(sweeps * nat.live.sum()) if proposals is None else int(proposals)
        self.config = {"kernel": "rewire_reciprocity", "collide_all": True, "target": "uniform",
                       "strata": "superclass_block x weight",
                       "live": "w>=6, autapses excluded", "acted_edges": int(nat.recip_cand.sum()),
                       "sweeps": sweeps, "proposals": self.proposals}

    def step(self, d, seed):
        nat = self.nat
        nd, st = rewire_reciprocity(nat.src, np.ascontiguousarray(d, np.int64), nat.w, self.group, self.live,
                                    nat.n, self.proposals, seed, True)
        return nd, dict(zip(("tried", "skipped_reciprocal", "swapped", "inert_blocked"), st.tolist()))


def make_kernel(method, nat, proposals=None):
    """Kernel of a hub-and-spoke method. `proposals` overrides sweeps (toy tests only)."""
    sweeps = METHODS[method][1]
    if METHODS[method][0] != "hub":
        raise ValueError(f"{method} has no MCMC kernel")
    live = np.flatnonzero(nat.live)
    if method == "strength6":
        return StrengthKernel(nat, nat.super_st, live, MIN_EFFECTIVE, sweeps, "superclass_block", proposals)
    if method == "motif":
        return StrengthKernel(nat, nat.motif_st, live, MIN_EFFECTIVE, sweeps, "motif_class_block", proposals)
    if method == "typepair":
        return StrengthKernel(nat, nat.type_st, live, MIN_EFFECTIVE, sweeps, "type_pair", proposals)
    if method == "strength":
        return StrengthKernel(nat, nat.super_st, np.arange(len(nat.w)), LEGACY_LOWER, sweeps,
                              "superclass_block (legacy, every w>=3 edge)", proposals)
    if method == "rewire2":
        return RewireKernel(nat, sweeps, proposals)
    return RecipKernel(nat, sweeps, proposals)


def native_state(kernel, nat):
    return nat.dst if kernel.topology else nat.w


def hub(kernel, nat, method, base):
    """Hub leg: one leg from native. Returns (state, move stats)."""
    return kernel.step(native_state(kernel, nat), kernel_seed(base, method, HUB, 0))


def spoke(kernel, hub_state, method, base, index):
    """Spoke `index`: one leg from the hub state."""
    return kernel.step(hub_state, kernel_seed(base, method, SPOKE, index))


def hub_and_spokes(kernel, nat, method, base, n_draws):
    """All legs through nulls.besag_clifford: its seed -1 is the hub leg and seed i is spoke i,
    so the result equals hub() and spoke(i) called one at a time."""
    def step(x, s):
        return kernel.step(x, kernel_seed(base, method, HUB, 0) if s < 0 else kernel_seed(base, method, SPOKE, s))[0]
    return besag_clifford(step, native_state(kernel, nat), n_draws, -1)


# ------------------------------------------------------------------ one-shot methods
ONE_SHOT_CONFIG = {
    "global": {"kernel": "global_permutation", "edges": "effective (w>=6)"},
    "histogram": {"kernel": "histogram_shuffle", "edges": "every w>=3 edge (legacy)", "strata": "superclass_block",
                  "autapses": "frozen"},
    "variability": {"kernel": "type_pair_factors", "edges": "effective (w>=6)", "strata": "type_pair"},
    "binary": {"kernel": "binary_equal", "edges": "effective (w>=6)"},
    "typemean": {"kernel": "type_mean", "edges": "effective (w>=6)", "strata": "type_pair"},
    "ablate_lplc2gf": {"kernel": "zero edges", "pre_types": list(ABLATE_PRE), "post_type": ABLATE_POST},
}


def one_shot(method, nat, base, index):
    """Weights of draw `index` of an independent or single-graph method (topology unchanged)."""
    rng = np.random.default_rng(seed_sequence(base, method, SPOKE, index))
    if method == "global":
        return global_permutation(nat.w, nat.live, rng)
    if method == "histogram":
        st = nat.super_st.copy()
        st[nat.autapse] = -1
        return histogram_shuffle(nat.w, st, rng)
    if method == "variability":
        return type_pair_factors(nat.w, nat.live, nat.type_st, nat.sigma[0], rng)
    if method == "typemean":
        return type_mean(nat.w, nat.live, nat.type_st, rng)
    if method == "binary":
        return binary_equal(nat.w, nat.live)
    if method == "ablate_lplc2gf":
        out = nat.w.copy()
        out[nat.ablation_mask] = 0
        return out
    raise ValueError(f"{method} is not a one-shot method")


# ------------------------------------------------------------------ invariants
def movable(method, nat):
    """Edges the method may change; any change outside this mask is a fault."""
    if method in ("strength6", "motif", "typepair", "rewire2"):
        return nat.live & ~nat.autapse
    if method in ("strength", "histogram"):
        return ~nat.autapse
    if method == "rewirerecip2":
        return nat.recip_cand
    if method == "ablate_lplc2gf":
        return nat.ablation_mask
    return nat.live                                         # global, variability, binary, typemean


def _compare_totals(k0, w0, k1, w1):
    """Totals per category key, native (k0, w0) vs draw (k1, w1), compared by key."""
    u0, i0 = np.unique(k0, return_inverse=True)
    u1, i1 = np.unique(k1, return_inverse=True)
    t0, t1 = np.bincount(i0, w0, len(u0)), np.bincount(i1, w1, len(u1))
    pos = np.minimum(np.searchsorted(u1, u0), max(len(u1) - 1, 0))
    hit = (u1[pos] == u0) if len(u1) else np.zeros(len(u0), bool)
    at = np.zeros(len(u0))
    at[hit] = t1[pos[hit]]
    rel = np.abs(t0 - at) / np.where(t0 > 0, t0, 1)
    return {"max_rel_err": float(rel.max()) if len(rel) else 0.0, "keys": int(len(u0)),
            "keys_missing": int((~hit).sum()), "keys_new": int(len(u1) - hit.sum())}


def _strength_by_sign(nat, d, w, live):
    ns = int(nat.node_sign.max()) + 1
    s, t, k, x = nat.src[live], d[live], nat.sgn[live], w[live].astype(np.float64)
    return np.bincount(s * ns + k, x, nat.n * ns), np.bincount(t * ns + k, x, nat.n * ns)


def _census(src, dst, live, n, motifs=None):
    recip, ff = motifs if motifs is not None else edge_motifs(src, dst, live, n)
    return {"mutual_dyads": int(recip[live].sum() // 2), "ff_triangles": int(ff[live].sum())}, (recip, ff)


EXACT = {   # invariant -> methods that must keep it exactly
    "effective_strength": {"strength6", "motif", "typepair", "rewire2", "rewirerecip2"},
    "effective_edges": {"strength6", "motif", "typepair", "rewire2", "rewirerecip2", "global", "binary", "typemean"},
    "superclass_block": {"strength6", "motif", "rewire2", "rewirerecip2"},   # type pairs need not nest in blocks
    "type_pair": {"typepair", "typemean"},
    "motif_class_block": {"motif"},
}
LOWER = {"strength6": MIN_EFFECTIVE, "motif": MIN_EFFECTIVE, "typepair": MIN_EFFECTIVE, "strength": LEGACY_LOWER}


def check_draw(method, nat, w2, d2, hub_state=None, census=True):
    """Invariants, movement and collision counts of one draw (weights w2, targets d2) against native.
    Returns (invariants dict, list of failed expectations)."""
    src, n = nat.src, nat.n
    live2 = w2 >= MIN_EFFECTIVE
    changed = (w2 != nat.w) | (d2 != nat.dst)
    mov = movable(method, nat)
    inv = {"edges_changed": int(changed.sum()), "edges_movable": int(mov.sum()),
           "edges_changed_frac": float(changed.sum() / max(int(mov.sum()), 1)),
           "edges_changed_frac_w3": float(changed.mean()),
           "changed_outside_movable": int((changed & ~mov).sum()),
           "duplicates_w3": duplicates(src, d2, n), "autapses_new": int(((src == d2) & ~nat.autapse).sum()),
           "effective_edges": {"native": int(nat.live.sum()), "draw": int(live2.sum())}}
    if hub_state is not None:
        inv["edges_changed_frac_vs_hub"] = float((hub_state != (d2 if method in TOPOLOGY else w2)).sum()
                                                 / max(int(mov.sum()), 1))
    if method in LOWER:
        inv["min_weight_movable"] = int(w2[mov].min()) if mov.any() else None
    o0, i0 = _strength_by_sign(nat, nat.dst, nat.w, nat.live)
    o1, i1 = _strength_by_sign(nat, d2, w2, live2)
    inv["effective_strength_max_abs_err"] = {"out": float(np.abs(o0 - o1).max()), "in": float(np.abs(i0 - i1).max())}
    rs, rt = int(nat.sc.max()) + 1, int(nat.tcode.max()) + 1
    sb0 = (nat.sgn * rs + nat.sc[src]) * rs + nat.sc[nat.dst]
    sb1 = (nat.sgn * rs + nat.sc[src]) * rs + nat.sc[d2]
    tp0 = (nat.sgn * rt + nat.tcode[src]) * rt + nat.tcode[nat.dst]
    tp1 = (nat.sgn * rt + nat.tcode[src]) * rt + nat.tcode[d2]
    same_support = bool(np.array_equal(live2, nat.live) and np.array_equal(d2, nat.dst))
    groups = {"superclass_block": _compare_totals(sb0[nat.live], nat.w[nat.live], sb1[live2], w2[live2]),
              "type_pair": _compare_totals(tp0[nat.live], nat.w[nat.live], tp1[live2], w2[live2])}
    motifs2 = None
    if census:                                              # classes from the draw's own effective graph
        motifs2 = nat.motifs if same_support else edge_motifs(src, d2, live2, n)
    elif same_support and "motifs" in vars(nat):            # already computed (motif strata): free
        motifs2 = nat.motifs
    if motifs2 is not None:
        mc1 = motif_class(*motifs2)
        groups["motif_class_block"] = _compare_totals((sb0 * MOTIF_RADIX + nat.mclass)[nat.live], nat.w[nat.live],
                                                      (sb1 * MOTIF_RADIX + mc1)[live2], w2[live2])
        inv["census"] = {"native": _census(src, nat.dst, nat.live, n, nat.motifs)[0],
                         "draw": _census(src, d2, live2, n, motifs2)[0]}
    inv["group_totals"] = groups
    if method == "rewirerecip2":
        cand = recip_candidates(src, d2, nat.live & ~nat.autapse, n)
        inv["candidate_mask_equal_native"] = bool(np.array_equal(cand, nat.recip_cand))
    if method == "ablate_lplc2gf":
        m = nat.ablation_mask
        inv["ablated"] = {"edges": int(m.sum()), "effective_edges": int((m & nat.live).sum()),
                          "synapses": int(nat.w[m].sum()), "zero_in_draw": int((w2[m] == 0).sum()),
                          "by_pre_type": {t: int((m & (nat.types == t)[src]).sum()) for t in ABLATE_PRE}}
    return inv, _failures(method, inv)


def _failures(method, inv):
    bad = []
    for key in ("changed_outside_movable", "duplicates_w3", "autapses_new"):
        if inv[key]:
            bad.append(key)
    if method in EXACT["effective_strength"] and max(inv["effective_strength_max_abs_err"].values()) > 0:
        bad.append("effective_strength")
    if method in EXACT["effective_edges"] and inv["effective_edges"]["native"] != inv["effective_edges"]["draw"]:
        bad.append("effective_edges")
    for g in ("superclass_block", "type_pair", "motif_class_block"):
        r = inv["group_totals"].get(g)
        if method in EXACT[g] and (r is None or r["max_rel_err"] > 0 or r["keys_new"] or r["keys_missing"]):
            bad.append(g)
    if method in LOWER and inv["min_weight_movable"] is not None and inv["min_weight_movable"] < LOWER[method]:
        bad.append("lower_bound")
    if method == "rewirerecip2":
        if not inv["candidate_mask_equal_native"]:
            bad.append("candidate_mask")
        c = inv.get("census")                               # without it, the mask check above covers dyads
        if c is not None and c["native"]["mutual_dyads"] != c["draw"]["mutual_dyads"]:
            bad.append("mutual_dyads")
    if method == "ablate_lplc2gf" and inv["ablated"]["zero_in_draw"] != inv["ablated"]["edges"]:
        bad.append("ablation")
    return bad


# ------------------------------------------------------------------ legacy collision count (plan v2 §5)
def inert_collisions(nat, d) -> int:
    """Effective edges whose (pre, post) pair, after rewiring, equals the pair of an inert (w < 6) edge."""
    inert = ~nat.live
    k_inert = nat.src[inert] * nat.n + d[inert]
    return int(np.isin(nat.src[nat.live] * nat.n + d[nat.live], k_inert).sum())


def legacy_rewires(nat, seed=11, sweeps=8):
    """Regenerate the legacy scripts/09 `rewire` and `rewirerecip` draws exactly (same calls, seed 11,
    8 sweeps) and count their collisions with inert pairs. Returns {name: (dst, record)}."""
    e = np.flatnonzero(nat.live)
    st = nat.super_st[e].copy()
    st[nat.src[e] == nat.dst[e]] = -1
    steps = int(sweeps * nat.live.sum())
    sub, s1 = rewire_equal_weight(nat.src[e], nat.dst[e], nat.w[e], st, steps, seed)
    d1 = nat.dst.copy()
    d1[e] = sub
    d2, s2 = rewire_reciprocity(nat.src, nat.dst, nat.w, nat.super_st, nat.live & ~nat.autapse, nat.n, steps, seed)
    s2 = dict(zip(("tried", "skipped_reciprocal", "swapped"), s2.tolist()))
    return {name: (d, {"seed": seed, "sweeps": sweeps, "proposals": steps, "moves": s,
                       "duplicates_w3": duplicates(nat.src, d, nat.n), "inert_collisions": inert_collisions(nat, d),
                       "edges_rewired": int((d != nat.dst).sum())})
            for name, d, s in (("rewire", d1, s1), ("rewirerecip", d2, s2))}
