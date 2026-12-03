"""Toy-connectome export for site/methods.html ("Shuffle methods, explained").

Runs all 11 shuffles of scripts 04 and 09 on a 16-neuron toy connectome through the real code
(mcns_nulls.nulls, mcns_nulls.surrogates, and the strata()/mcmc() helpers of script 09), measures
what each one keeps and what it leaves unconstrained over many draws, records single moves by
calling the samplers with n_steps=1 and diffing the state, and writes one JSON for the page:

  site/public/data/methods/methods.json

Nothing here re-implements a sampler. Enumerations (alternating cycles, candidate swap pairs,
small tables) are brute-force oracles used to label and check what the real samplers did.
Every required check must pass before the file is written (temp file, then rename); otherwise the
script raises with the list of failures and writes nothing.

usage: 16_export_methods.py [--draws 200] [--trace-cap 2000] [--diag-runs 4000]
                            [--coverage-steps 20000] [--seed 7] [--out PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import platform
import time
import warnings
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import numba
import numpy as np
from scipy.stats import chi2 as chi2_dist

from mcns_nulls import nulls, surrogates
from mcns_nulls.diagnostics import check_invariants, freedom
from mcns_nulls.graph import PROJECT
from mcns_nulls.nulls import K_MAX, StrengthSampler, histogram_shuffle, interpolate, rewire_equal_weight
from mcns_nulls.surrogates import (MIN_EFFECTIVE, binary_equal, edge_motifs, global_permutation, homologue_sigma,
                                   motif_census, motif_class, rewire_reciprocity, type_mean, type_pair_factors)


def _load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


export04 = _load_script("export04", "scripts/04_export_browser_nulls.py")
export09 = _load_script("export09", "scripts/09_export_surrogates.py")

OUT = PROJECT / "site/public/data/methods/methods.json"
NULLS_DATA = PROJECT / "site/public/data/nulls"
SIZE_LIMIT = 400_000
TRACE_SEED = 9000          # trace step i uses seed TRACE_SEED + i
COVERAGE_SEED = 20_000     # coverage call i (from native) uses seed COVERAGE_SEED + i
DIAG_SEED = 40_000
HOMOLOGUE_MIN_SYN = 10     # homologue_sigma's default 50 finds no type pair on the toy
N_SHOW = 8                 # draws stored per method for the page's reshuffle button


class CheckError(RuntimeError):
    """A required check failed; no JSON is written."""


# ------------------------------------------------------------------ toy connectome
SIGNS = ["E", "I"]
SUPERCLASSES = ["sensory", "central", "motor"]
TYPES = ["A", "B", "G", "D", "S"]
TYPE_SUPER = {"A": 0, "B": 1, "G": 1, "D": 2, "S": 0}
TYPE_SIGN = {"A": 0, "B": 0, "G": 1, "D": 0, "S": 0}
CELLS = [("A1", "A", 0.08, 0.12), ("A2", "A", 0.30, 0.12), ("B1", "B", 0.38, 0.62), ("B2", "B", 0.06, 0.62),
         ("G", "G", 0.19, 0.40), ("D1", "D", 0.34, 0.92), ("D2", "D", 0.08, 0.92),
         ("S", "S", 0.44, 0.12)]   # left side; right: x -> 1 - x
SIDE_CODE = {"L": 1, "R": 2}   # homologue_sigma's defaults (surrogates.py, left=1, right=2)
SIDE_EDGES = [  # (pre, post, w left, w right) on each hemisphere
    ("A1", "B1", 12, 12), ("A1", "B2", 7, 9), ("A1", "G", 15, 11), ("A2", "B1", 9, 7), ("A2", "B2", 12, 12),
    ("A2", "G", 8, 7), ("B1", "D1", 20, 26), ("B1", "D2", 6, 6), ("B2", "D1", 6, 8), ("B2", "D2", 14, 14),
    ("B1", "B2", 9, 9), ("B2", "B1", 11, 10), ("B1", "G", 9, 8), ("B2", "G", 6, 9), ("G", "B1", 16, 12),
    ("G", "B2", 10, 8), ("D1", "B1", 6, 7), ("A2", "D1", 4, 3),
    # lead, after the first export: a second sensory type, so a stratum has >= 2 source and >= 2 target types
    ("S", "B1", 8, 7), ("S", "G", 12, 11), ("S", "B2", 4, 4)]
EXTRA_EDGES = [  # across the midline or special
    ("B1L", "B1R", 7), ("B1R", "B1L", 7), ("B2L", "B1R", 7), ("B2R", "B1L", 6), ("GL", "B1R", 8), ("GR", "B1L", 8),
    ("D2L", "D2L", 8), ("GL", "A1L", 5), ("GR", "A1R", 4),
    ("A1L", "B1R", 4)]   # plan v2: inert edge in a populated stratum (histogram gate crossing, rewire collision)
TRIANGLE_BINS = ["0 triangles", "1–4 triangles", "5–24 triangles", "≥25 triangles"]   # motif_class cuts (1, 5, 25)


def build_toy():
    names, ntype, side, xy = [], [], [], []
    for s in "LR":
        for cell, t, x, y in CELLS:
            names.append(cell + s)
            ntype.append(TYPES.index(t))
            side.append(SIDE_CODE[s])
            xy.append((x if s == "L" else round(1 - x, 2), y))
    idx = {nm: i for i, nm in enumerate(names)}
    pairs = {}
    for a, b, wl, wr in SIDE_EDGES:
        pairs[(idx[a + "L"], idx[b + "L"])] = wl
        pairs[(idx[a + "R"], idx[b + "R"])] = wr
    for a, b, wt in EXTRA_EDGES:
        if (idx[a], idx[b]) in pairs:
            raise ValueError(f"duplicate toy edge {a}->{b}")
        pairs[(idx[a], idx[b])] = wt
    keys = sorted(pairs)                                  # edge ids follow the (src, dst) sort, as in the CSR
    src = np.array([k[0] for k in keys], np.int64)
    dst = np.array([k[1] for k in keys], np.int64)
    w = np.array([pairs[k] for k in keys], np.int64)
    ntype = np.array(ntype, np.int64)
    sc = np.array([TYPE_SUPER[TYPES[t]] for t in ntype], np.int64)
    sign = np.array([TYPE_SIGN[TYPES[t]] for t in ntype], np.int64)
    n = len(names)
    live = w >= MIN_EFFECTIVE
    # strata exactly as the export scripts build them
    nb = len(SUPERCLASSES)
    key04 = (sign[src] * nb + sc[src]) * nb + sc[dst]                        # 04: stratum_key
    st04 = np.unique(key04, return_inverse=True)[1].astype(np.int64)
    st04[src == dst] = -1                                                    # 04: autapses frozen
    sgn, scs, scd = sign[src], sc[src], sc[dst]
    recip, ff = edge_motifs(src, dst, live, n)                               # 09: native motif classes
    mclass = motif_class(recip, ff)
    return SimpleNamespace(
        names=names, idx=idx, n=n, ntype=ntype, sc=sc, sign=sign, side=np.array(side, np.int64), xy=xy,
        src=src, dst=dst, w=w, live=live, autapse=src == dst, st04=st04, recip=recip, ff=ff, mclass=mclass,
        super_st=export09.strata(sgn, scs, scd), type_st=export09.strata(sgn, ntype[src], ntype[dst]),
        motif_st=export09.strata(sgn, scs, scd, mclass))


def ename(t, e, d=None):
    d = t.dst[e] if d is None else d
    return f"{t.names[t.src[e]]}→{t.names[d]}"


# ------------------------------------------------------------------ method metadata
METHODS = [  # COND order (site/src/nulls/charts.js)
    dict(id="strength", family="original", kind="chain", fn="nulls.StrengthSampler", scope="w3", strata="super"),
    dict(id="histogram", family="original", kind="oneshot", fn="nulls.histogram_shuffle", scope="w3", strata="super"),
    dict(id="global", family="weights", kind="oneshot", fn="surrogates.global_permutation", scope="w6", strata=None),
    dict(id="binary", family="weights", kind="deterministic", fn="surrogates.binary_equal", scope="w6", strata=None),
    dict(id="strength6", family="weights", kind="chain", fn="nulls.StrengthSampler via script 09 mcmc()", scope="w6", strata="super"),
    dict(id="motif", family="weights", kind="chain", fn="nulls.StrengthSampler via script 09 mcmc()", scope="w6", strata="motif"),
    dict(id="typepair", family="weights", kind="chain", fn="nulls.StrengthSampler via script 09 mcmc()", scope="w6", strata="type"),
    dict(id="typemean", family="weights", kind="oneshot", fn="surrogates.type_mean", scope="w6", strata="type"),
    dict(id="variability", family="weights", kind="oneshot", fn="surrogates.type_pair_factors", scope="w6", strata="type"),
    dict(id="rewire", family="wiring", kind="chain", fn="nulls.rewire_equal_weight", scope="w6", strata="super"),
    dict(id="rewirerecip", family="wiring", kind="chain", fn="surrogates.rewire_reciprocity", scope="w6", strata="super"),
]
METHOD_IDS = [m["id"] for m in METHODS]
SPEC = {m["id"]: m for m in METHODS}
MCMC = ("strength", "strength6", "typepair", "motif")
V2_MCMC = ("strength6", "typepair", "motif")
WIRING = ("rewire", "rewirerecip")

INVARIANTS = [  # (id, label, help, unit, what the error counts)
    ("support_eff", "Same effective connections", "the set of (source, target) pairs with w ≥ 6", "count",
     "connections added plus removed"),
    ("multiset_global", "Same weight list overall", "the sorted list of all synapse counts (every edge, w ≥ 3)",
     "synapses", "L1 distance between the sorted lists"),
    ("multiset_stratum", "Same weight list per stratum",
     "the sorted counts in each (source sign, superclass → superclass) stratum; the autapse is its own group",
     "synapses", "summed L1 distance between sorted lists"),
    ("total_mass", "Same total synapses", "the sum of all counts (every edge, w ≥ 3)", "fraction", "relative change"),
    ("block_total", "Same total per superclass block",
     "the total per (source sign, superclass → superclass), groups recomputed from each edge's current target",
     "fraction", "largest relative change over blocks"),
    ("typepair_total", "Same total per cell-type pair",
     "the total per (source sign, pre type, post type), groups recomputed from each edge's current target",
     "fraction", "largest relative change over type pairs"),
    ("motif_class_total", "Same total per motif class",
     "effective edges only: the total per block × motif class (reciprocal flag × triangle bin), "
     "classes recomputed on the shuffled graph", "fraction", "largest relative change over classes"),
    ("out_strength_raw", "Same output per neuron (w ≥ 3)", "each neuron's total outgoing synapses, every edge",
     "synapses", "largest change over neurons"),
    ("in_strength_raw", "Same input per neuron and sign (w ≥ 3)",
     "each neuron's incoming synapses from excitatory and from inhibitory sources, every edge", "synapses",
     "largest change over neurons and signs"),
    ("out_strength_eff", "Same effective output per neuron",
     "as above, counting only connections with w ≥ 6, the ones the model uses", "synapses", "largest change"),
    ("in_strength_eff", "Same effective input per neuron and sign",
     "as above, counting only connections with w ≥ 6, the ones the model uses", "synapses", "largest change"),
    ("degree_eff", "Same number of partners", "each neuron's effective in-degree and out-degree", "count",
     "neurons whose degree changed"),
    ("node_weight_multiset", "Same weights at each neuron",
     "each neuron's list of (stratum, count) on its incoming and on its outgoing connections", "count",
     "neurons whose list changed"),
    ("mutual_dyads", "Same number of two-way pairs",
     "motif_census mutual_dyads (code definition: reciprocal-flagged edges // 2)", "count", "change in the count"),
    ("ff_triangles", "Same number of triangles",
     "motif_census ff_triangles: closures a→k→b over effective edges (code definition; includes closures "
     "through the autapse)", "count", "change in the count"),
    ("recip_weight_means", "Same mean weight, two-way vs one-way",
     "motif_census mean_w_reciprocal and mean_w_nonreciprocal", "synapses", "larger change of the two means"),
    ("subthreshold_fixed", "Weak connections untouched", "the 3–5-synapse connections keep their count and target",
     "count", "connections changed"),
    ("frozen_fixed", "Autapse untouched", "the self-connection D2L→D2L keeps its count and target", "count",
     "connections changed"),
]
INV_IDS = [x[0] for x in INVARIANTS]
INV_UNIT = {x[0]: x[3] for x in INVARIANTS}

# What each method keeps, from the code (plan section 1 as amended by plan v2). Anything not listed is
# "unconstrained": the method makes no promise, and the exporter reports how often it changed.
_FIXED_SUPPORT = "support_eff degree_eff mutual_dyads ff_triangles subthreshold_fixed"
_STRENGTHS = "out_strength_raw in_strength_raw out_strength_eff in_strength_eff"
_MCMC6 = f"{_FIXED_SUPPORT} total_mass block_total {_STRENGTHS} frozen_fixed"
_REWIRE = (f"multiset_global multiset_stratum total_mass block_total {_STRENGTHS} degree_eff node_weight_multiset "
           "subthreshold_fixed frozen_fixed")
CLAIMS = {
    "strength": {"exact": "total_mass block_total out_strength_raw in_strength_raw frozen_fixed"},
    "histogram": {"exact": "multiset_global multiset_stratum total_mass block_total frozen_fixed"},
    "global": {"exact": f"{_FIXED_SUPPORT} multiset_global total_mass"},
    "binary": {"exact": _FIXED_SUPPORT, "approx": "total_mass"},
    "typemean": {"exact": f"{_FIXED_SUPPORT} total_mass block_total typepair_total"},
    "variability": {"exact": "subthreshold_fixed",
                    "approx": f"total_mass block_total typepair_total motif_class_total {_STRENGTHS} recip_weight_means"},
    "strength6": {"exact": _MCMC6},
    "typepair": {"exact": f"{_MCMC6} typepair_total"},
    "motif": {"exact": f"{_MCMC6} motif_class_total recip_weight_means"},
    "rewire": {"exact": _REWIRE},
    "rewirerecip": {"exact": f"{_REWIRE} mutual_dyads recip_weight_means"},
}
CLAIM_NOTES = {
    ("strength", "support_eff"): "lower bound 3: weight can cross the w ≥ 6 gate in either direction",
    ("strength", "out_strength_eff"): "only the w ≥ 3 totals are fixed; mass crosses the gate",
    ("strength", "in_strength_eff"): "only the w ≥ 3 totals are fixed; mass crosses the gate",
    ("strength", "subthreshold_fixed"): "3–5 edges are on the chain; they move whenever they lie on a cycle",
    ("histogram", "support_eff"): "a 3–5 count can swap with a count ≥ 6 in the same stratum",
    ("histogram", "subthreshold_fixed"): "a 3–5 count can swap with a count ≥ 6 in the same stratum",
    ("global", "frozen_fixed"): "the autapse is an ordinary effective edge here and is permuted",
    ("binary", "total_mass"): "every effective edge gets max(6, round(mean)): exact up to rounding",
    ("typemean", "support_eff"): "group means of edges ≥ 6 are ≥ 6",
    ("typemean", "block_total"): "follows from exact type-pair totals because every toy type lies in one superclass",
    ("typepair", "block_total"): "follows from exact type-pair totals because every toy type lies in one superclass",
    ("variability", "subthreshold_fixed"): "only effective edges get a factor",
    ("variability", "total_mass"): "one mean-one lognormal factor per type pair; no deterministic error bound",
    ("variability", "typepair_total"): "one mean-one lognormal factor per type pair; no deterministic error bound",
    ("variability", "support_eff"): "edges can fall below 6, and below 3: the floor is 1",
    ("motif", "recip_weight_means"): "fixed support fixes the edge count per class, and exact class totals fix "
                                     "the reciprocal and one-way totals",
    ("rewirerecip", "recip_weight_means"): "reciprocal edges never move and no new mutual pair forms, so the "
                                           "reciprocal edge set is unchanged",
    ("rewire", "support_eff"): "who connects to whom changes by design",
    ("rewirerecip", "support_eff"): "who connects to whom changes by design",
}


def toy_facts(t, runner):
    """Structural facts of the toy that explain an unconstrained quantity staying put (checked, not assumed)."""
    eff = t.live
    one_type = all(len(set(t.ntype[t.src[eff & (t.super_st == s)]].tolist())) <= 1 for s in set(t.super_st.tolist()))
    labels = strata_labels(t)["super"]
    mixed = [labels[s] for s in sorted(set(t.super_st.tolist()))
             if len(set(t.ntype[t.src[eff & (t.super_st == s)]].tolist())) >= 2
             and len(set(t.ntype[t.dst[eff & (t.super_st == s)]].tolist())) >= 2]
    on_cycle = set()
    for key in enumerate_cycles(t, runner, "strength"):
        on_cycle |= set(key)
    sub_on_cycle = any(e in on_cycle for e in np.flatnonzero(~t.live).tolist())
    auto = np.flatnonzero(t.autapse)
    auto_alone = all(int((eff & (t.type_st == t.type_st[e])).sum()) == 1 for e in auto)
    a = adjacency(t, t.dst, eff)
    # a within-stratum weight swap changes the two-way count only if a 3-5 count can land on a two-way edge, or a
    # count >= 6 can land on a 3-5 edge whose reverse is effective
    recip_strata = {int(t.st04[e]) for e in np.flatnonzero(eff) if a[t.dst[e], t.src[e]] and t.src[e] != t.dst[e]}
    eff_strata = {int(t.st04[e]) for e in np.flatnonzero(eff)}
    inert = np.flatnonzero(~eff)
    inert_isolated = (not any(int(t.st04[e]) in recip_strata for e in inert)
                      and not any(a[t.dst[e], t.src[e]] and int(t.st04[e]) in eff_strata for e in inert))
    return {"single_source_type": one_type, "strata_mixing_types": mixed, "subthreshold_on_cycle": sub_on_cycle,
            "autapse_alone_in_type_pair": auto_alone, "inert_edges_away_from_two_way_pairs": inert_isolated}


TOY_NOTES = [  # (methods, invariant, fact that must hold, note shown when the quantity never changed)
    (("strength", "strength6", "motif", "rewire", "rewirerecip"), "typepair_total", ("single_source_type", True),
     "every (sign, superclass) stratum of this toy has a single source cell type, so moves inside a stratum cannot "
     "shift synapses between type pairs"),
    (("strength",), "subthreshold_fixed", ("subthreshold_on_cycle", False),
     "no 3–5 edge of this toy lies on a cycle of its stratum"),
    (("histogram",), "mutual_dyads", ("inert_edges_away_from_two_way_pairs", True),
     "no 3–5 count can reach a two-way edge, and the 3–5 edges with an effective reverse (G→A1 on each side) share "
     "their stratum only with each other, so a within-stratum swap cannot make or break a two-way pair here"),
    (("typemean",), "frozen_fixed", ("autapse_alone_in_type_pair", True),
     "the autapse is the only edge of its type pair, so its group mean is itself"),
]


def claim_of(claims, mid, inv):
    c = claims[mid]
    for kind in ("exact", "approx", "na"):
        if inv in c.get(kind, "").split():
            return kind
    return "unconstrained"


# ------------------------------------------------------------------ running the real methods
class Runner:
    """Calls every method the way scripts 04 and 09 call it, on the toy."""

    def __init__(self, toy, sweeps=16, rewire_sweeps=8):
        t = self.t = toy
        self.sweeps, self.rewire_sweeps = sweeps, rewire_sweeps
        self.e = np.flatnonzero(t.live)
        self.sampler04 = StrengthSampler(t.src, t.dst, t.st04, export04.LOWER)
        self.v2_strata = {"strength6": t.super_st, "typepair": t.type_st, "motif": t.motif_st}
        self.sub = {}
        for mid, st in self.v2_strata.items():          # the sub-problem script 09's mcmc() builds
            st_e = st[self.e].copy()
            st_e[t.src[self.e] == t.dst[self.e]] = -1
            self.sub[mid] = (StrengthSampler(t.src[self.e], t.dst[self.e], st_e, MIN_EFFECTIVE), st_e)
        self.rw_st = t.super_st[self.e].copy()          # script 09's rewire input: effective edges only
        self.rw_st[t.src[self.e] == t.dst[self.e]] = -1
        self.rr_live = t.live & (t.src != t.dst)        # script 09's rewire_reciprocity mask
        self.rewire_steps = int(rewire_sweeps * t.live.sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.sigma_default = homologue_sigma(t.src, t.dst, t.w, t.live, t.ntype, t.ntype, t.side)
            self.sigma, self.pairs = homologue_sigma(t.src, t.dst, t.w, t.live, t.ntype, t.ntype, t.side,
                                                     min_syn=HOMOLOGUE_MIN_SYN)

    def stratum_label(self, mid, e):
        if not hasattr(self, "_labels"):
            self._labels = strata_labels(self.t)
        kind = SPEC[mid]["strata"]
        st = {"super": self.t.super_st, "type": self.t.type_st, "motif": self.t.motif_st}[kind]
        return self._labels[kind][st[e]]

    def chain_strata(self, mid):
        """Per full edge: the stratum the chain uses (-1 = not on the chain), and the lower bound."""
        t = self.t
        if mid == "strength":
            return t.st04, export04.LOWER
        full = np.full(len(t.w), -1, np.int64)
        if mid in self.sub:
            full[self.e] = self.sub[mid][1]
            return full, MIN_EFFECTIVE
        if mid == "rewire":
            full[self.e] = self.rw_st
            return full, None
        full[self.rr_live] = t.super_st[self.rr_live]
        return full, None

    def draw(self, mid, seed):
        """One null from native, as the export scripts make it. Returns (dst, weight, stats)."""
        t = self.t
        src, dst, w, live = t.src, t.dst, t.w, t.live
        rng = np.random.default_rng(seed)
        if mid == "strength":        # 04: StrengthSampler(src, dst, stratum, 3).run(...)
            w2, st = self.sampler04.run(w, int(self.sweeps * len(w)), seed=seed)
            return dst, w2, st
        if mid == "histogram":       # 04: histogram_shuffle(w, stratum, default_rng(seed))
            return dst, histogram_shuffle(w, t.st04, rng), {}
        if mid == "global":
            return dst, global_permutation(w, live, rng), {}
        if mid == "binary":
            return dst, binary_equal(w, live), {}
        if mid == "typemean":
            return dst, type_mean(w, live, t.type_st, rng), {}
        if mid == "variability":
            return dst, type_pair_factors(w, live, t.type_st, self.sigma, rng), {}
        if mid in self.v2_strata:    # 09: mcmc(src, dst, w, live, st, sweeps, seed)
            w2, st = export09.mcmc(src, dst, w, live, self.v2_strata[mid], self.sweeps, seed)
            return dst, w2, st
        if mid == "rewire":          # 09: rewire_equal_weight on the effective edges, autapse frozen
            sub, st = rewire_equal_weight(src[self.e], dst[self.e], w[self.e], self.rw_st, self.rewire_steps, seed)
            d2 = dst.copy()
            d2[self.e] = sub
            return d2, w, st
        if mid == "rewirerecip":     # 09: rewire_reciprocity(src, dst, w, super_st, live & (src != dst), ...)
            d2, st = rewire_reciprocity(src, dst, w, t.super_st, self.rr_live, t.n, self.rewire_steps, seed)
            return d2, w, dict(zip(["tried", "skipped_reciprocal", "swapped"], st.tolist()))
        raise ValueError(mid)

    def step(self, mid, state, seed):
        """One proposal of chain `mid` from `state` (weights for MCMC, targets for rewires)."""
        t = self.t
        if mid == "strength":
            return self.sampler04.run(state, 1, seed=seed)
        if mid in self.sub:
            sub, st = self.sub[mid][0].run(state[self.e], 1, seed)
            out = state.copy()
            out[self.e] = sub
            return out, st
        if mid == "rewire":
            sub, st = rewire_equal_weight(t.src[self.e], state[self.e], t.w[self.e], self.rw_st, 1, seed)
            out = state.copy()
            out[self.e] = sub
            return out, st
        if mid == "rewirerecip":
            d2, st = rewire_reciprocity(t.src, state, t.w, t.super_st, self.rr_live, t.n, 1, seed)
            return d2, dict(zip(["tried", "skipped_reciprocal", "swapped"], st.tolist()))
        raise ValueError(mid)


# ------------------------------------------------------------------ invariants
def _totals(keys, weights):
    out = defaultdict(int)
    for k, x in zip(keys.tolist(), weights.tolist()):
        out[k] += x
    return dict(out)


def _rel_totals(a, b):
    keys = set(a) | set(b)
    ok = all(a.get(k, 0) == b.get(k, 0) for k in keys)
    err = 0.0
    for k in keys:
        x, y = a.get(k, 0), b.get(k, 0)
        err = max(err, abs(y - x) / x if x > 0 else (1.0 if y else 0.0))
    return ok, err


def _sorted_l1(a, b):
    n = max(len(a), len(b))
    pa = np.pad(np.sort(a), (n - len(a), 0))
    pb = np.pad(np.sort(b), (n - len(b), 0))
    return int(np.abs(pa - pb).sum())


def adjacency(t, d, live):
    a = np.zeros((t.n, t.n), np.int64)
    a[t.src[live], d[live]] = 1
    return a


def motif_oracle(t, d, live):
    """Brute force on the adjacency matrix: the code's definitions and the distinct-neuron versions."""
    a = adjacency(t, d, live)
    s, dd = t.src[live], d[live]
    aa = a @ a
    code_ff = int(aa[s, dd].sum())                                  # k ranges over all neurons, as _edge_motifs
    code_mutual = int(a[dd, s].sum()) // 2                          # recip flag includes the autapse
    distinct_ff = 0
    for x, y in zip(s.tolist(), dd.tolist()):
        if x != y:
            distinct_ff += int(sum(a[x, k] and a[k, y] for k in range(t.n) if k not in (x, y)))
    distinct_mutual = int(sum(a[i, j] and a[j, i] for i in range(t.n) for j in range(i + 1, t.n)))
    return {"ff_triangles": code_ff, "mutual_dyads": code_mutual, "ff_triangles_distinct": distinct_ff,
            "mutual_dyads_distinct": distinct_mutual, "recip_flagged_edges": int(a[dd, s].sum())}


def profile(t, d, w):
    """Everything the invariants compare, for one (targets, weights) state."""
    s = t.src
    live = w >= MIN_EFFECTIVE
    sg = t.sign[s]
    nb = len(SUPERCLASSES)
    st = (sg * nb + t.sc[s]) * nb + t.sc[d]
    st_frozen = np.where(s == d, -1, st)
    p = {"live": live}
    p["support_eff"] = frozenset(zip(s[live].tolist(), d[live].tolist()))
    p["multiset_global"] = np.sort(w)
    ms = defaultdict(list)
    for k, x in zip(st_frozen.tolist(), w.tolist()):
        ms[k].append(x)
    p["multiset_stratum"] = {k: np.array(sorted(v)) for k, v in ms.items()}
    p["total_mass"] = int(w.sum())
    p["block_total"] = _totals(st, w)
    nt = len(TYPES)
    p["typepair_total"] = _totals((sg * nt + t.ntype[s]) * nt + t.ntype[d], w)
    recip, ff = edge_motifs(s, d, live, t.n)
    mc = motif_class(recip, ff)
    p["motif_class_total"] = _totals((st * 8 + mc)[live], w[live])
    p["out_strength_raw"] = np.bincount(s * 2 + sg, w, 2 * t.n)
    p["in_strength_raw"] = np.bincount(d * 2 + sg, w, 2 * t.n)
    p["out_strength_eff"] = np.bincount((s * 2 + sg)[live], w[live], 2 * t.n)
    p["in_strength_eff"] = np.bincount((d * 2 + sg)[live], w[live], 2 * t.n)
    p["degree_eff"] = (np.bincount(s[live], minlength=t.n), np.bincount(d[live], minlength=t.n))
    out_l, in_l = defaultdict(list), defaultdict(list)
    for a, b, k, x in zip(s.tolist(), d.tolist(), st_frozen.tolist(), w.tolist()):
        out_l[a].append((k, x))
        in_l[b].append((k, x))
    p["node_weight_multiset"] = [(sorted(out_l[i]), sorted(in_l[i])) for i in range(t.n)]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        census = motif_census(s, d, w, live, t.n)
    p["census"] = census
    p["mutual_dyads"] = census["mutual_dyads"]
    p["ff_triangles"] = census["ff_triangles"]
    r = recip[live]
    wl = w[live]
    p["recip_weight_means"] = (Fraction(int(wl[r].sum()), int(r.sum())) if r.any() else Fraction(0),
                               Fraction(int(wl[~r].sum()), int((~r).sum())) if (~r).any() else Fraction(0))
    return p


def compare(t, nat, p, d, w):
    """(held exactly, error) for every invariant, null state against native."""
    res = {}
    res["support_eff"] = (nat["support_eff"] == p["support_eff"], len(nat["support_eff"] ^ p["support_eff"]))
    e = _sorted_l1(nat["multiset_global"], p["multiset_global"])
    res["multiset_global"] = (e == 0, e)
    keys = set(nat["multiset_stratum"]) | set(p["multiset_stratum"])
    e = sum(_sorted_l1(nat["multiset_stratum"].get(k, np.zeros(0, np.int64)),
                       p["multiset_stratum"].get(k, np.zeros(0, np.int64))) for k in keys)
    res["multiset_stratum"] = (e == 0, e)
    a, b = nat["total_mass"], p["total_mass"]
    res["total_mass"] = (a == b, abs(b - a) / a)
    for k in ("block_total", "typepair_total", "motif_class_total"):
        res[k] = _rel_totals(nat[k], p[k])
    for k in ("out_strength_raw", "in_strength_raw", "out_strength_eff", "in_strength_eff"):
        e = int(np.abs(nat[k] - p[k]).max())
        res[k] = (e == 0, e)
    (o0, i0), (o1, i1) = nat["degree_eff"], p["degree_eff"]
    e = int(((o0 != o1) | (i0 != i1)).sum())
    res["degree_eff"] = (e == 0, e)
    e = sum(x != y for x, y in zip(nat["node_weight_multiset"], p["node_weight_multiset"]))
    res["node_weight_multiset"] = (e == 0, e)
    for k in ("mutual_dyads", "ff_triangles"):
        e = abs(p[k] - nat[k])
        res[k] = (e == 0, e)
    (r0, n0), (r1, n1) = nat["recip_weight_means"], p["recip_weight_means"]
    res["recip_weight_means"] = (r0 == r1 and n0 == n1, max(abs(float(r1 - r0)), abs(float(n1 - n0))))
    sub = ~t.live
    e = int(((w[sub] != t.w[sub]) | (d[sub] != t.dst[sub])).sum())
    res["subthreshold_fixed"] = (e == 0, e)
    e = int(((w[t.autapse] != t.w[t.autapse]) | (d[t.autapse] != t.dst[t.autapse])).sum())
    res["frozen_fixed"] = (e == 0, e)
    return res


def collisions(t, d, w):
    """Effective edges that landed on the (src, dst) pair of a native inert (3-5) edge."""
    inert = set(zip(t.src[~t.live].tolist(), t.dst[~t.live].tolist()))
    live = w >= MIN_EFFECTIVE
    return [int(e) for e in np.flatnonzero(live) if (int(t.src[e]), int(d[e])) in inert and d[e] != t.dst[e]]


# ------------------------------------------------------------------ moves: structure, enumeration, traces
def mcmc_outcome(stats):
    if stats["frozen_pick"]:
        return "frozen_pick", None
    for k in range(2, K_MAX + 1):
        if stats.get(f"c{2 * k}_tried"):
            if not stats[f"c{2 * k}_closed"]:
                return "not_closed", k
            return ("moved" if stats[f"c{2 * k}_moved"] else "delta_zero"), k
    raise CheckError(f"single MCMC step reported no proposal: {stats}")


def walk_order(t, edges, start):
    """Order a set of edges into the sampler's alternating walk: e0 (+), share target (-), share source (+), ..."""
    by_src, by_dst = defaultdict(list), defaultdict(list)
    for e in edges:
        by_src[int(t.src[e])].append(int(e))
        by_dst[int(t.dst[e])].append(int(e))
    if any(len(v) != 2 for v in by_src.values()) or any(len(v) != 2 for v in by_dst.values()):
        return None
    walk, cur, via_dst = [int(start)], int(start), True
    while True:
        pair = by_dst[int(t.dst[cur])] if via_dst else by_src[int(t.src[cur])]
        nxt = pair[0] if pair[1] == cur else pair[1]
        via_dst = not via_dst
        if nxt == start:
            break
        walk.append(nxt)
        cur = nxt
        if len(walk) > len(edges):
            return None
    return walk if len(walk) == len(edges) else None


def cycle_range(w, walk, lower):
    plus, minus = walk[0::2], walk[1::2]
    return int(max(lower - w[e] for e in plus)), int(min(w[e] - lower for e in minus))


def mcmc_move(t, pre, post, strat, lower):
    """Structural check of one accepted MCMC move. Returns (record, problems)."""
    diff = post - pre
    ch = np.flatnonzero(diff)
    probs = []
    if len(ch) < 4 or len(ch) % 2 or len(ch) > 2 * K_MAX:
        return None, [f"{len(ch)} edges changed"]
    if (strat[ch] < 0).any() or len(set(strat[ch].tolist())) != 1:
        probs.append("changed edges not inside one stratum")
    if len(set(np.abs(diff[ch]).tolist())) != 1:
        probs.append("unequal step sizes")
    walk = walk_order(t, ch, ch[0])
    if walk is None:
        return None, probs + ["changed edges do not form one alternating cycle"]
    delta = int(diff[walk[0]])
    if any(int(diff[e]) != delta * (-1) ** i for i, e in enumerate(walk)):
        probs.append("signs do not alternate along the cycle")
    lo, hi = cycle_range(pre, walk, lower)
    if not (lo <= delta <= hi) or delta == 0:
        probs.append(f"delta {delta} outside feasible range [{lo}, {hi}]")
    on = strat >= 0
    if post[on].min() < lower:
        probs.append("lower bound violated")
    probs += margin_problems(t, pre, post, strat)
    rec = {"k": len(ch) // 2, "delta": delta, "cycle": [{"edge": int(e), "delta": int(diff[e])} for e in walk],
           "range": [lo, hi]}
    return rec, probs


def margin_problems(t, w0, w1, strat):
    on = strat >= 0
    probs = []
    for name, node in (("out", t.src), ("in", t.dst)):
        key = node[on] * (int(strat.max()) + 1) + strat[on]
        if np.bincount(key, w0[on]).tolist() != np.bincount(key, w1[on], len(np.bincount(key, w0[on]))).tolist():
            probs.append(f"{name}-margin per (neuron, stratum) changed")
    return probs


def swap_move(t, mid, runner, pre, post):
    """Structural check of one accepted swap. Returns (record, problems)."""
    ch = np.flatnonzero(pre != post)
    if len(ch) != 2:
        return None, [f"{len(ch)} targets changed"]
    e1, e2 = (int(x) for x in ch)
    strat, _ = runner.chain_strata(mid)
    probs = []
    if strat[e1] < 0 or strat[e2] < 0 or strat[e1] != strat[e2] or t.w[e1] != t.w[e2]:
        probs.append("edges not in one (stratum, weight) group")
    if post[e1] != pre[e2] or post[e2] != pre[e1]:
        probs.append("targets were not exchanged")
    if t.src[e1] == post[e1] or t.src[e2] == post[e2]:
        probs.append("autapse created")
    live = t.live
    pairs = list(zip(t.src[live].tolist(), post[live].tolist()))
    if len(set(pairs)) != len(pairs):
        probs.append("duplicate effective pair created")
    if mid == "rewirerecip":
        eff = set(pairs)
        for e in (e1, e2):
            if (int(post[e]), int(t.src[e])) in eff:
                probs.append("mutual pair created")
        if not np.array_equal(post[runner.native_recip], t.dst[runner.native_recip]):
            probs.append("a reciprocal edge moved")
    hit = collisions(t, post, t.w)
    rec = {"edges": [e1, e2], "old_dst": [int(pre[e1]), int(pre[e2])], "new_dst": [int(post[e1]), int(post[e2])]}
    new_hits = [e for e in hit if e in (e1, e2)]
    if new_hits:
        rec["collision"] = [ename(t, e, post[e]) for e in new_hits]
    return rec, probs


def alternating_cycles(t, edges, max_len=2 * K_MAX):
    """All simple alternating cycles (simple cycles of the source/target bipartite graph) on `edges`.
    Returns {frozenset(edges): walk}, the walk starting at the smallest edge id and leaving via its target."""
    adj = defaultdict(list)
    for e in edges:
        a, b = ("s", int(t.src[e])), ("t", int(t.dst[e]))
        adj[a].append((b, int(e)))
        adj[b].append((a, int(e)))
    found = {}
    for e0 in sorted(int(x) for x in edges):
        start, first = ("s", int(t.src[e0])), ("t", int(t.dst[e0]))
        stack = [(first, [e0], {start, first})]
        while stack:
            v, path, seen = stack.pop()
            for u, e in adj[v]:
                if e <= e0 or e in path:
                    continue
                if u == start and len(path) + 1 >= 4:
                    found.setdefault(frozenset(path + [e]), path + [e])
                elif u not in seen and len(path) + 1 < max_len:
                    stack.append((u, path + [e], seen | {u}))
    return found


def enumerate_cycles(t, runner, mid):
    strat, lower = runner.chain_strata(mid)
    out = {}
    for s in sorted(set(strat[strat >= 0].tolist())):
        for key, walk in alternating_cycles(t, np.flatnonzero(strat == s)).items():
            lo, hi = cycle_range(t.w, walk, lower)
            out[key] = {"walk": walk, "range": (lo, hi), "stratum": s}
    return out


def enumerate_pairs(t, runner, mid):
    """Every ordered pair of distinct indexed edges with the outcome the code would give from native.
    Returns {(e1, e2): (reason, stage)}; reason "valid" for a swap the code would accept."""
    strat, _ = runner.chain_strata(mid)
    if mid == "rewire":
        idx = np.flatnonzero(strat >= 0)
        exists = set(zip(t.src[runner.e].tolist(), t.dst[runner.e].tolist()))   # every supplied edge
        cand = set(idx.tolist())
    else:
        idx = np.flatnonzero(runner.rr_live)
        exists = set(zip(t.src[idx].tolist(), t.dst[idx].tolist()))
        cand = {int(e) for e in idx if (int(t.dst[e]), int(t.src[e])) not in exists}
    out = {}
    for e1 in idx.tolist():
        for e2 in idx.tolist():
            if e1 == e2:
                continue
            a, b, c, d = (int(x) for x in (t.src[e1], t.dst[e1], t.src[e2], t.dst[e2]))
            if e1 not in cand or e2 not in cand:
                out[(e1, e2)] = ("reciprocal_edge", "excluded")
            elif strat[e1] != strat[e2] or t.w[e1] != t.w[e2]:
                out[(e1, e2)] = ("different_group", "excluded")
            elif a == c or b == d:
                out[(e1, e2)] = ("shared_endpoint", "rejected")
            elif a == d or c == b:
                out[(e1, e2)] = ("autapse", "rejected")
            elif (a, d) in exists or (c, b) in exists:
                out[(e1, e2)] = ("duplicate", "rejected")
            elif mid == "rewirerecip" and ((d, a) in exists or (b, c) in exists):
                out[(e1, e2)] = ("creates_mutual", "rejected")
            else:
                out[(e1, e2)] = ("valid", None)
    return out


def chain_trace(runner, mid, cap, need=6):
    """Consecutive single-step chain from native until >= need accepted and >= need rejected proposals."""
    t = runner.t
    mc = mid in MCMC
    strat, lower = runner.chain_strata(mid)
    state = (t.w if mc else t.dst).copy()
    steps, acc, rej = [], 0, 0
    for i in range(cap):
        seed = TRACE_SEED + i
        new, stats = runner.step(mid, state, seed)
        if mc:
            outcome, k = mcmc_outcome(stats)
            rec = {"seed": seed, "outcome": outcome}
            if k:
                rec["k"] = k
            if outcome == "moved":
                mv, probs = mcmc_move(t, state, new, strat, lower)
                if probs or mv["k"] != k:
                    raise CheckError(f"{mid} trace step {i}: {probs or 'cycle length mismatch'}")
                rec.update(mv)
        else:
            if stats.get("skipped_reciprocal"):
                raise CheckError(f"{mid} trace step {i}: skipped_reciprocal > 0")
            rec = {"seed": seed, "outcome": "swapped" if stats["swapped"] else "rejected"}
            if stats["swapped"]:
                mv, probs = swap_move(t, mid, runner, state, new)
                if probs:
                    raise CheckError(f"{mid} trace step {i}: {probs}")
                rec.update(mv)
            elif stats.get("group_singleton"):
                rec["reason"] = "group_singleton"
        moved = rec["outcome"] in ("moved", "swapped")
        if not moved and not np.array_equal(new, state):
            raise CheckError(f"{mid} trace step {i}: state changed on a rejected proposal")
        acc += moved
        rej += not moved
        steps.append(rec)
        state = new
        if acc >= need and rej >= need:
            break
    else:
        raise CheckError(f"{mid}: trace cap {cap} reached with {acc} accepted and {rej} rejected proposals "
                         f"(need {need} of each)")
    return {"kind": "cycle" if mc else "swap", "n_proposals": len(steps), "accepted": acc, "rejected": rej,
            "seed0": TRACE_SEED, "steps": steps,
            "final_w": state.tolist() if mc else t.w.tolist(), "final_dst": None if mc else state.tolist()}


def replay_trace(t, runner, mid, trace):
    """V11: replaying the recorded steps on native reproduces the final state; every move is well formed."""
    strat, lower = runner.chain_strata(mid)
    w, d = t.w.copy(), t.dst.copy()
    probs = []
    for i, s in enumerate(trace["steps"]):
        if s["outcome"] == "moved":
            delta = s["delta"]
            lo, hi = s["range"]
            if not lo <= delta <= hi:
                probs.append(f"step {i}: delta outside range")
            if any(c["delta"] != delta * (-1) ** j for j, c in enumerate(s["cycle"])):
                probs.append(f"step {i}: signs do not alternate")
            w0 = w.copy()
            for c in s["cycle"]:
                w[c["edge"]] += c["delta"]
            probs += [f"step {i}: {p}" for p in margin_problems(t, w0, w, strat)]
            if w[strat >= 0].min() < lower:
                probs.append(f"step {i}: lower bound violated")
        elif s["outcome"] == "swapped":
            for e, old, new in zip(s["edges"], s["old_dst"], s["new_dst"]):
                if d[e] != old:
                    probs.append(f"step {i}: old target mismatch")
                d[e] = new
    if w.tolist() != trace["final_w"]:
        probs.append("replayed weights differ from final_w")
    if trace["final_dst"] is not None and d.tolist() != trace["final_dst"]:
        probs.append("replayed targets differ from final_dst")
    return probs


def coverage(runner, mid, n_steps):
    """Single proposals from native: every accepted move is structurally valid and in the enumerated set.
    Reports how many distinct enumerated moves were seen (not a gate)."""
    t = runner.t
    mc = mid in MCMC
    strat, lower = runner.chain_strata(mid)
    native = t.w if mc else t.dst
    probs = []
    seen = Counter()
    example_long = None
    if mc:
        enum = enumerate_cycles(t, runner, mid)
        valid = {k for k, v in enum.items() if v["range"][0] < v["range"][1]}
    else:
        pairs = enumerate_pairs(t, runner, mid)
        valid = {frozenset(p) for p, (r, _) in pairs.items() if r == "valid"}
    accepted = 0
    for i in range(n_steps):
        seed = COVERAGE_SEED + i
        new, stats = runner.step(mid, native, seed)
        if np.array_equal(new, native):
            continue
        accepted += 1
        if mc:
            rec, p = mcmc_move(t, native, new, strat, lower)
            key = frozenset(np.flatnonzero(new != native).tolist())
            if rec and rec["k"] >= 3 and example_long is None:
                example_long = {"seed": seed, "outcome": "moved", **rec}
        else:
            rec, p = swap_move(t, mid, runner, native, new)
            key = frozenset(np.flatnonzero(new != native).tolist())
        probs += [f"{mid} coverage seed {seed}: {x}" for x in p]
        if key not in valid:
            probs.append(f"{mid} coverage seed {seed}: move not in the enumerated valid set")
        seen[key] += 1
    if mc:
        by_len = defaultdict(lambda: {"enumerated": 0, "valid": 0, "observed": 0, "lower_bound": 0})
        for k, v in enum.items():
            row = by_len[len(k)]
            row["enumerated"] += 1
            row["valid"] += k in valid
            row["observed"] += k in seen
            row["lower_bound"] += v["range"] == (0, 0)
        cov = {"from": "native", "proposals": n_steps, "accepted": accepted, "valid": len(valid),
               "observed": len(set(seen) & valid),
               "by_length": [{"edges": L, **by_len[L]} for L in sorted(by_len)]}
        if example_long:
            cov["example_long"] = example_long
    else:
        hits = sum(1 for p in valid if len(collisions_for_pair(t, p)) > 0)
        eff = set(zip(t.src[t.live].tolist(), t.dst[t.live].tolist()))
        mutual = [sorted(p) for p in valid if creates_mutual(t, sorted(p), eff)]
        cov = {"from": "native", "proposals": n_steps, "accepted": accepted, "valid": len(valid),
               "observed": len(set(seen) & valid), "valid_with_collision": hits,
               "valid_creating_mutual": len(mutual),
               "outcomes": dict(sorted(Counter(r for r, _ in pairs.values()).items()))}
    return cov, probs


def creates_mutual(t, pair, eff):
    e1, e2 = pair
    a, b, c, d = (int(x) for x in (t.src[e1], t.dst[e1], t.src[e2], t.dst[e2]))
    return (d, a) in eff or (b, c) in eff


def collisions_for_pair(t, pair):
    e1, e2 = sorted(pair)
    d = t.dst.copy()
    d[e1], d[e2] = t.dst[e2], t.dst[e1]
    return [e for e in collisions(t, d, t.w) if e in (e1, e2)]


# ------------------------------------------------------------------ rejection gallery
def mcmc_gallery(t, runner, mid):
    strat, lower = runner.chain_strata(mid)
    out = []
    enum = enumerate_cycles(t, runner, mid)
    stuck = sorted((v for v in enum.values() if v["range"] == (0, 0)), key=lambda v: (len(v["walk"]), v["walk"]))
    if stuck:
        walk = stuck[0]["walk"]
        at = [ename(t, e) for e in walk if t.w[e] == lower]
        out.append({"reason": "lower_bound", "stage": "rejected", "edges": walk,
                    "cycle": [{"edge": e, "sign": 1 if i % 2 == 0 else -1} for i, e in enumerate(walk)],
                    "range": [0, 0],
                    "text": f"this cycle is proposed, but {' and '.join(at)} sit at the lower bound {lower} on "
                            f"opposite sides of the cycle, so the only feasible δ is 0"})
    on = np.flatnonzero(strat >= 0)
    mixed = [w_ for k, w_ in sorted(alternating_cycles(t, on, max_len=4).items(), key=lambda kv: kv[1])
             if len(set(strat[list(k)].tolist())) > 1]
    if mixed:
        walk = mixed[0]
        labels = sorted(set(runner.stratum_label(mid, e) for e in walk))
        out.append({"reason": "different_group", "stage": "excluded", "edges": walk,
                    "cycle": [{"edge": e, "sign": 1 if i % 2 == 0 else -1} for i, e in enumerate(walk)],
                    "text": f"these four edges form a rectangle, but it spans {len(labels)} strata "
                            f"({'; '.join(labels)}); the walk stays inside one stratum, so it is never proposed"})
    return out


def swap_gallery(t, runner, mid):
    pairs = enumerate_pairs(t, runner, mid)
    out = []
    order = ["different_group", "shared_endpoint", "autapse", "duplicate"]
    if mid == "rewirerecip":
        order = ["reciprocal_edge", "different_group", "shared_endpoint", "autapse", "duplicate", "creates_mutual"]
    exists = set(zip(t.src[t.live].tolist(), t.dst[t.live].tolist()))
    strat, _ = runner.chain_strata(mid)
    full = runner.chain_strata("rewire")[0]
    rw_pairs = enumerate_pairs(t, runner, "rewire") if mid == "rewirerecip" else {}

    def disjoint(p):
        return len({int(t.src[p[0]]), int(t.dst[p[0]]), int(t.src[p[1]]), int(t.dst[p[1]])}) == 4

    for reason in order:
        cands = sorted(p for p, (r, _) in pairs.items() if r == reason)
        if reason == "different_group":      # prefer the instructive case: same stratum, unequal weight
            cands = ([p for p in cands if strat[p[0]] == strat[p[1]] and disjoint(p)] or
                     [p for p in cands if strat[p[0]] == strat[p[1]]] or cands)
        if reason == "reciprocal_edge":      # prefer a pair the plain rewire would accept
            same = [p for p in cands if full[p[0]] == full[p[1]] >= 0 and t.w[p[0]] == t.w[p[1]]]
            cands = [p for p in same if rw_pairs.get(p, ("",))[0] == "valid"] or same or cands
        if not cands:
            continue
        e1, e2 = cands[0]
        a, b, c, d = (int(x) for x in (t.src[e1], t.dst[e1], t.src[e2], t.dst[e2]))
        nm = t.names
        new1, new2 = f"{nm[a]}→{nm[d]}", f"{nm[c]}→{nm[b]}"
        if reason == "reciprocal_edge":
            r = e1 if (b, a) in exists else e2
            text = (f"{ename(t, r)} is half of a two-way pair ({nm[t.dst[r]]}→{nm[t.src[r]]} exists), so this "
                    f"shuffle never picks it")
            if rw_pairs.get((e1, e2), ("",))[0] == "valid":
                text += "; the plain rewire accepts this swap"
                if creates_mutual(t, (e1, e2), exists):
                    text += (f" and so creates the new two-way pair "
                             f"{f'{nm[a]}↔{nm[d]}' if (d, a) in exists else f'{nm[c]}↔{nm[b]}'}")
        elif reason == "different_group":
            text = (f"weights differ ({t.w[e1]} vs {t.w[e2]})" if t.w[e1] != t.w[e2] else "different strata") + \
                   ": only equal-weight edges of one stratum are ever paired"
        elif reason == "shared_endpoint":
            text = f"both edges leave {nm[a]}" if a == c else f"both edges end at {nm[b]}"
            text += ": swapping targets would change nothing or create a duplicate"
        elif reason == "autapse":
            text = f"the swap would create the self-connection {new1 if a == d else new2}"
        elif reason == "duplicate":
            text = f"{new1 if (a, d) in exists else new2} already exists"
        else:
            text = (f"the swap would create {new1 if (d, a) in exists else new2}, whose reverse already exists: "
                    f"a new two-way pair")
        out.append({"reason": reason, "stage": pairs[(e1, e2)][1], "edges": [e1, e2],
                    "old_dst": [b, d], "new_dst": [d, b], "text": text})
    return out


# ------------------------------------------------------------------ per-method evaluation
def summary_stats(xs, native):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if native is not None and isinstance(native, float) and math.isnan(native):
        native = None
    if not xs:
        return {"native": native, "mean": None, "min": None, "max": None}
    r = lambda x: round(float(x), 6) if isinstance(x, float) else x
    return {"native": r(native), "mean": round(float(np.mean(xs)), 6), "min": r(min(xs)), "max": r(max(xs))}


CENSUS_KEYS = ["mutual_dyads", "mutual_dyads_distinct", "ff_triangles", "ff_triangles_distinct",
               "mean_w_reciprocal", "mean_w_nonreciprocal", "w_ff_corr", "effective_edges"]


def evaluate(runner, mid, n_draws, seed, claims, nat, fails):
    t = runner.t
    spec = SPEC[mid]
    det = spec["kind"] == "deterministic"
    seeds = [seed * 1000 + i for i in range(1 if det else n_draws)]
    recs = []
    for s in seeds:
        d2, w2, st = runner.draw(mid, s)
        d2 = np.asarray(d2, np.int64)
        w2 = np.asarray(w2, np.int64)
        p = profile(t, d2, w2)
        recs.append(SimpleNamespace(seed=s, d=d2, w=w2, stats=dict(st), p=p, cmp=compare(t, nat, p, d2, w2),
                                    oracle=motif_oracle(t, d2, p["live"])))
    if det:   # binary: confirm that another seed gives the identical outcome
        d2, w2, _ = runner.draw(mid, seed * 1000 + 1)
        if not (np.array_equal(d2, recs[0].d) and np.array_equal(w2, recs[0].w)):
            fails.append(f"{mid}: deterministic method gave two different outcomes")
    total = len(recs)

    # V1: claim vs measurement
    checks = []
    for inv in INV_IDS:
        claim = claim_of(claims, mid, inv)
        oks = [r.cmp[inv][0] for r in recs]
        errs = [float(r.cmp[inv][1]) for r in recs]
        passed = int(sum(oks))
        c = {"inv": inv, "claim": claim, "passed": passed, "total": total, "changed": total - passed,
             "err": {"median": float(np.median(errs)), "max": float(max(errs)), "unit": INV_UNIT[inv]}}
        if claim == "unconstrained":
            c["demonstrated"] = passed < total
            if not c["demonstrated"]:
                for mids, i, (fact, value), text in TOY_NOTES:
                    if mid in mids and inv == i and runner.facts[fact] == value:
                        c["toy_note"] = text
        note = CLAIM_NOTES.get((mid, inv))
        if note:
            c["note"] = note
        if claim == "exact" and passed < total:
            bad = next(r for r in recs if not r.cmp[inv][0])
            fails.append(f"V1 {mid}/{inv}: claimed exact but held in {passed}/{total} draws "
                         f"(seed {bad.seed}, error {bad.cmp[inv][1]})")
        checks.append(c)

    # V2-V6: method-specific gates
    demos = {}
    live = t.live
    if mid == "strength":
        for r in recs:
            inv = check_invariants(t.src, t.dst, t.st04, t.w, r.w, t.sign, t.sc, export04.LOWER)
            bad = {k: v for k, v in inv.items() if k.endswith("max_err") and v != 0}
            if bad or not inv["lower_bound_ok"] or inv["frozen_changed"]:
                fails.append(f"V3 strength seed {r.seed}: check_invariants {bad or inv}")
        demos["effective_in_strength_changed"] = sum(not r.cmp["in_strength_eff"][0] for r in recs)
    if mid in V2_MCMC:
        e = runner.e
        st_e = runner.sub[mid][1]
        for r in recs:
            if r.w[live].min() < MIN_EFFECTIVE:
                fails.append(f"V2 {mid} seed {r.seed}: effective edge below {MIN_EFFECTIVE}")
            inv = check_invariants(t.src[e], t.dst[e], st_e, t.w[e], r.w[e], t.sign, t.sc, MIN_EFFECTIVE)
            bad = {k: v for k, v in inv.items() if k.endswith("max_err") and v != 0}
            if bad or not inv["lower_bound_ok"] or inv["frozen_changed"]:
                fails.append(f"V3 {mid} seed {r.seed}: check_invariants on the effective sub-graph {bad or inv}")
    if mid == "histogram":
        n_err = 0
        for r in recs:
            inv = check_invariants(t.src, t.dst, t.st04, t.w, r.w, t.sign, t.sc, export04.LOWER)
            if inv["block_budget_max_err"] != 0:
                fails.append(f"V3 histogram seed {r.seed}: block budget changed")
            n_err += any(v > 0 for k, v in inv.items() if "strength" in k)
        demos["strength_error_positive"] = n_err
    if mid == "typemean":
        g = t.type_st
        for r in recs:
            for k in np.unique(g[live]):
                x = r.w[live & (g == k)]
                if x.max() - x.min() > 1:
                    fails.append(f"V4 typemean seed {r.seed}: group {k} spread {x.max() - x.min()} > 1")
    if mid == "binary":
        want = max(MIN_EFFECTIVE, int(round(t.w[live].mean())))
        vals = set(recs[0].w[live].tolist())
        if vals != {want}:
            fails.append(f"V5 binary: effective values {vals}, expected {{{want}}}")
        demos["value"] = want
    if mid == "variability":
        for r in recs:
            if r.w[live].min() < 1:
                fails.append(f"V2 variability seed {r.seed}: indexed edge below 1")
        demos["draws_with_edge_below_6"] = sum(bool((r.w[live] < MIN_EFFECTIVE).any()) for r in recs)
        demos["mean_edges_below_6"] = float(np.mean([(r.w[live] < MIN_EFFECTIVE).sum() for r in recs]))
        demos["draws_with_edge_below_3"] = sum(bool((r.w[live] < 3).any()) for r in recs)
    if mid in WIRING:
        native_auto = int(t.autapse[live].sum())
        for r in recs:
            if not np.array_equal(r.w, t.w):
                fails.append(f"V6 {mid} seed {r.seed}: weights changed")
            pairs = list(zip(t.src[live].tolist(), r.d[live].tolist()))
            if len(set(pairs)) != len(pairs):
                fails.append(f"V6 {mid} seed {r.seed}: duplicate effective pair")
            if int((t.src[live] == r.d[live]).sum()) != native_auto:
                fails.append(f"V6 {mid} seed {r.seed}: autapse created")
            r.stats["collisions"] = len(collisions(t, r.d, r.w))
        if mid == "rewirerecip":
            for r in recs:
                if not np.array_equal(r.d[runner.native_recip], t.dst[runner.native_recip]):
                    fails.append(f"V6 rewirerecip seed {r.seed}: a native reciprocal edge moved")
                if r.stats["skipped_reciprocal"] != 0:
                    fails.append(f"V6 rewirerecip seed {r.seed}: skipped_reciprocal = {r.stats['skipped_reciprocal']}")
        demos["draws_with_collision"] = sum(r.stats["collisions"] > 0 for r in recs)
    if mid in MCMC:
        demos["moves_per_draw"] = float(np.mean([sum(v for k, v in r.stats.items() if k.endswith("_moved"))
                                                 for r in recs]))

    # V7: motif code against the brute-force oracle
    for r in recs:
        for k in ("ff_triangles", "mutual_dyads"):
            if r.oracle[k] != r.p["census"][k]:
                fails.append(f"V7 {mid} seed {r.seed}: {k} code {r.p['census'][k]} vs oracle {r.oracle[k]}")

    # V10: variety
    shown = recs[:N_SHOW]
    if not det and len({(tuple(r.d), tuple(r.w)) for r in shown}) < 2:
        fails.append(f"V10 {mid}: fewer than 2 distinct results in {len(shown)} draws")

    changed = np.zeros(len(t.w), bool)
    for r in recs:
        changed |= (r.w != t.w) | (r.d != t.dst)
    census = {}
    for k in CENSUS_KEYS:
        xs = [r.oracle[k] if k in r.oracle else r.p["census"][k] for r in recs]
        census[k] = summary_stats(xs, nat["census_full"][k])
    census["edges_changed_frac"] = summary_stats([float(((r.w != t.w) | (r.d != t.dst)).mean()) for r in recs], 0.0)
    draws = []
    for r in shown:
        pe = r.p
        draws.append({"seed": r.seed, "w": r.w.tolist(), "dst": r.d.tolist() if mid in WIRING else None,
                      "stats": r.stats,
                      "strength": {"in_eff": np.bincount(r.d[pe["live"]], r.w[pe["live"]], t.n).astype(int).tolist(),
                                   "out_eff": np.bincount(t.src[pe["live"]], r.w[pe["live"]], t.n).astype(int).tolist()}})
    return {"checks": checks, "census": census, "changed_in_draws": changed.tolist(), "draws": draws,
            "demos": demos, "n_draws": total}, recs


# ------------------------------------------------------------------ diagnostics (illustrative, not gates)
def enumerate_tables(src, dst, w0, lower, upper):
    """Brute force: every integer weighting on the support with the same row and column sums, each entry in
    [lower, upper] (upper is also capped by what the entry's row leaves after the other entries' lower bounds)."""
    rows, cols = np.bincount(src, w0), np.bincount(dst, w0)
    deg = np.bincount(src)
    caps = [min(upper, int(rows[s] - lower * (deg[s] - 1))) for s in src]
    out = []
    for cand in product(*(range(lower, c + 1) for c in caps)):
        c = np.array(cand)
        if np.array_equal(np.bincount(src, c, len(rows)), rows) and np.array_equal(np.bincount(dst, c, len(cols)), cols):
            out.append(tuple(cand))
    return sorted(out)


def chi2_row(counts, expected, df):
    counts, expected = np.asarray(counts, float), np.asarray(expected, float)
    return {"chi2": float(((counts - expected) ** 2 / expected).sum()), "df": df,
            "crit_999": round(float(chi2_dist.ppf(0.999, df)), 2), "gate": False}


def exhaustive(runner, diag_runs):
    t = runner.t
    out = {}
    # toy block: the left A->B block under typepair, independent 16-sweep runs from native
    names = [("A1L", "B1L"), ("A1L", "B2L"), ("A2L", "B1L"), ("A2L", "B2L")]
    eids = [int(np.flatnonzero((t.src == t.idx[a]) & (t.dst == t.idx[b]))[0]) for a, b in names]
    ls = np.array([0, 0, 1, 1])
    ld = np.array([0, 1, 0, 1])
    states = enumerate_tables(ls, ld, t.w[eids], MIN_EFFECTIVE, int(t.w[eids].sum()))
    n = int(diag_runs)
    counts = Counter()
    for i in range(n):
        w2, _ = export09.mcmc(t.src, t.dst, t.w, t.live, t.type_st, runner.sweeps, DIAG_SEED + i)
        counts[tuple(w2[eids].tolist())] += 1
    c = [counts.get(s, 0) for s in states]
    out["toy_block"] = {"method": "typepair", "edges": eids, "states": [list(s) for s in states], "counts": c, "n": n,
                        "visited": sum(x > 0 for x in c), "sweeps": runner.sweeps,
                        "runs": "independent 16-sweep runs from native (script 09 mcmc, typepair strata)",
                        **(chi2_row(c, [n / len(states)] * len(states), len(states) - 1) if n else
                           {"chi2": None, "df": len(states) - 1, "crit_999": None, "gate": False}),
                        "unexpected_states": sum(v for k, v in counts.items() if k not in set(states))}
    # 2x3 complete table (tests/test_nulls.py test_uniform_on_small_transportation_polytope)
    src = np.array([0, 0, 0, 1, 1, 1], np.int32)
    dst = np.array([2, 3, 4, 2, 3, 4], np.int32)
    w0 = np.array([1, 2, 3, 3, 2, 1], np.int32)
    states = enumerate_tables(src, dst, w0, 1, 6)
    sampler = StrengthSampler(src, dst, np.zeros(6, np.int32))
    m = int(round(3.5 * diag_runs))
    for target, key in (("uniform", "table_2x3"), ("hypergeometric", "table_2x3_hyper")):
        w, cnt = w0.copy(), Counter()
        for i in range(m):
            w, _ = sampler.run(w, 10, seed=i, target=target)
            cnt[tuple(w.tolist())] += 1
        c = [cnt.get(s, 0) for s in states]
        if target == "uniform":
            exp = [m / len(states)] * len(states)
        else:
            p = np.array([1 / np.prod([math.factorial(x - 1) for x in s]) for s in states])
            exp = (m * p / p.sum()).tolist()
        row = {"target": target, "states": [list(s) for s in states], "counts": c, "n": m, "thin": 10,
               "visited": sum(x > 0 for x in c), "runs": "one chain, 10 proposals between recorded states",
               **(chi2_row(c, exp, len(states) - 1) if m else {"chi2": None, "df": len(states) - 1, "gate": False})}
        if target != "uniform":
            row["expected"] = [float(x) for x in exp]
        out[key] = row
    out["table_2x3"]["test"] = ("tests/test_nulls.py::test_uniform_on_small_transportation_polytope asserts exactly 7 "
                                "enumerated states, that 14,000 draws (10 proposals apart) visit all of them, and "
                                "chi-square < 22.5")
    out["table_2x3_hyper"]["test"] = ("tests/test_nulls.py::test_hypergeometric_target_matches_enumeration asserts "
                                      "chi-square < 22.5 against prod 1/(w-1)! over the 7 enumerated states")
    # hexagon-only support (tests/test_nulls.py test_hexagon_only_support_is_reachable)
    src = np.array([0, 1, 1, 2, 2, 0], np.int32)
    dst = np.array([10, 10, 11, 11, 12, 12], np.int32)
    w0 = np.array([3, 1, 3, 1, 3, 1], np.int32)
    st = np.zeros(6, np.int32)
    states = set(enumerate_tables(src, dst, w0, 1, 4))
    sampler = StrengthSampler(src, dst, st)
    w, seen, c6 = w0.copy(), set(), 0
    for i in range(int(round(diag_runs / 2))):
        w, s = sampler.run(w, 20, seed=i)
        seen.add(tuple(w.tolist()))
        c6 += s["c6_moved"]
    out["hexagon"] = {"cycle_dim": int(freedom(src, dst, st, w0).cycle_dim.iloc[0]), "states_enumerated": len(states),
                      "states_visited": len(seen & states), "unexpected": len(seen - states), "c6_moved": int(c6),
                      "gate": False,
                      "test": ("tests/test_nulls.py::test_hexagon_only_support_is_reachable asserts cycle-space "
                               "dimension 1 and that 2,000 draws visit exactly the enumerated states")}
    out["note"] = ("Illustrative diagnostics, not gates. The 2×3 counts come from one correlated chain and the toy "
                   "block from finite runs started at native, so the chi-square cut-off is not calibrated; visiting "
                   "every state shows reachability, not uniformity. The exact tests are in tests/test_nulls.py.")
    return out


# ------------------------------------------------------------------ assembly
def source_ref(fn):
    """{file, line} of the `def`/`class` line (not a decorator such as @njit)."""
    fn = getattr(fn, "py_func", fn)
    lines, start = inspect.getsourcelines(fn)
    off = next(i for i, x in enumerate(lines) if x.lstrip().startswith(("def ", "class ")))
    return {"file": os.path.relpath(inspect.getsourcefile(fn), PROJECT), "line": start + off}


def code_refs():
    """file:line of every function the page cites, read from the source so it stays current."""
    def ref(fn):
        return source_ref(fn)

    def site(script, needle):
        lines = (PROJECT / script).read_text().splitlines()
        hits = [i + 1 for i, x in enumerate(lines) if needle in x]
        if not hits:
            raise CheckError(f"code reference '{needle}' not found in {script}")
        return {"file": script, "line": hits[0]}

    s04, s09 = "scripts/04_export_browser_nulls.py", "scripts/09_export_surrogates.py"
    mc = [ref(nulls.StrengthSampler), ref(nulls._run), ref(export09.mcmc)]
    return {
        "strength": [ref(nulls.StrengthSampler), ref(nulls._run), site(s04, "sampler = StrengthSampler(")],
        "histogram": [ref(histogram_shuffle), site(s04, "hist = histogram_shuffle(")],
        "global": [ref(global_permutation), site(s09, 'emit("global"')],
        "binary": [ref(binary_equal), site(s09, 'emit("binary"')],
        "strength6": mc + [site(s09, '("strength6", super_st)')],
        "motif": mc + [ref(motif_class), site(s09, "motif_st = strata(")],
        "typepair": mc + [site(s09, "type_st = strata(")],
        "typemean": [ref(type_mean), site(s09, 'emit("typemean"')],
        "variability": [ref(type_pair_factors), ref(homologue_sigma), site(s09, "sigma, npairs = homologue_sigma(")],
        "rewire": [ref(rewire_equal_weight), ref(nulls._rewire), site(s09, "sub, stats = rewire_equal_weight(")],
        "rewirerecip": [ref(rewire_reciprocity), site(s09, "nd, stats = rewire_reciprocity(")],
    }


def strata_labels(t):
    def lab(e, kind):
        sg = SIGNS[t.sign[t.src[e]]]
        if kind == "type":
            return f"{sg} {TYPES[t.ntype[t.src[e]]]}→{TYPES[t.ntype[t.dst[e]]]}"
        base = f"{sg} {SUPERCLASSES[t.sc[t.src[e]]]}→{SUPERCLASSES[t.sc[t.dst[e]]]}"
        if kind == "motif":
            mc = int(t.mclass[e])
            base += f" · {'two-way' if mc >= 4 else 'one-way'}, {TRIANGLE_BINS[mc % 4]}"
        return base
    out = {}
    for kind, st in (("super", t.super_st), ("type", t.type_st), ("motif", t.motif_st)):
        labels = [""] * (int(st.max()) + 1)
        for e in range(len(st)):
            labels[st[e]] = lab(e, kind)
        out[kind] = labels
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def validate_schema(doc):
    """V14."""
    probs = []
    t = doc["toy"]
    ne = len(t["edges"])
    if [m["id"] for m in doc["methods"]] != METHOD_IDS:
        probs.append("methods are not the 11 COND keys in order")
    inv = {x["id"] for x in doc["invariants"]}
    for m in doc["methods"]:
        for c in m["checks"]:
            if c["inv"] not in inv:
                probs.append(f"{m['id']}: unknown invariant {c['inv']}")
            if c["claim"] not in ("exact", "approx", "unconstrained", "na"):
                probs.append(f"{m['id']}: bad claim {c['claim']}")
            if c["claim"] == "unconstrained" and "demonstrated" not in c:
                probs.append(f"{m['id']}/{c['inv']}: unconstrained without demonstrated")
        arrays = [m["changed_in_draws"]] + [d["w"] for d in m["draws"]] + [d["dst"] for d in m["draws"] if d["dst"]]
        if m["trace"]:
            arrays += [m["trace"]["final_w"]] + ([m["trace"]["final_dst"]] if m["trace"]["final_dst"] else [])
        if any(len(a) != ne for a in arrays):
            probs.append(f"{m['id']}: a per-edge array is not {ne} long")
        if m["kind"] == "chain" and not m["trace"]:
            probs.append(f"{m['id']}: chain without trace")
        for r in m["rejections"]:
            if r["stage"] not in ("excluded", "rejected"):
                probs.append(f"{m['id']}: rejection without stage")
    size = len(json.dumps(doc, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode())
    if size >= SIZE_LIMIT:
        probs.append(f"JSON is {size} bytes (limit {SIZE_LIMIT})")
    return probs, size


def build(n_draws=200, trace_cap=2000, diag_runs=4000, coverage_steps=20_000, seed=7, sweeps=16, rewire_sweeps=8,
          claims=None, log=print):
    """Run everything in memory; return the JSON document. Raises CheckError listing every failed check."""
    claims = CLAIMS if claims is None else claims
    t0 = time.time()
    t = build_toy()
    runner = Runner(t, sweeps, rewire_sweeps)
    fails = []

    # V10: toy constants
    a = adjacency(t, t.dst, t.live)
    recip_distinct = np.array([bool(a[d_, s_]) and s_ != d_ for s_, d_ in zip(t.src, t.dst)]) & t.live
    runner.native_recip = recip_distinct
    runner.facts = toy_facts(t, runner)
    nat = profile(t, t.dst, t.w)
    nat_oracle = motif_oracle(t, t.dst, t.live)
    nat["census_full"] = {**nat["census"], **nat_oracle}
    checks_toy = {"edges": (len(t.w), 52), "effective": (int(t.live.sum()), 45),
                  "mutual_dyads": (nat["census"]["mutual_dyads"], 9),
                  "mutual_dyads_distinct": (nat_oracle["mutual_dyads_distinct"], 9),
                  "subthreshold": (int((~t.live).sum()), 7), "autapses": (int(t.autapse.sum()), 1)}
    for k, (got, want) in checks_toy.items():
        if got != want:
            fails.append(f"V10 toy {k}: {got}, expected {want}")
    if not (math.isfinite(runner.sigma) and runner.sigma > 0):
        fails.append(f"V10 sigma {runner.sigma} not finite and > 0")
    for k in ("ff_triangles", "mutual_dyads"):     # V7 on native
        if nat_oracle[k] != nat["census"][k]:
            fails.append(f"V7 native {k}: code {nat['census'][k]} vs oracle {nat_oracle[k]}")
    # the cached sub-samplers used for traces reproduce script 09's mcmc() wrapper
    for mid in V2_MCMC:
        for s in (seed * 1000, seed * 1000 + 1):
            ref, _ = export09.mcmc(t.src, t.dst, t.w, t.live, runner.v2_strata[mid], sweeps, s)
            sub, _ = runner.sub[mid][0].run(t.w[runner.e], int(sweeps * len(runner.e)), s)
            if not np.array_equal(ref[runner.e], sub) or not np.array_equal(ref[~t.live], t.w[~t.live]):
                fails.append(f"{mid}: cached sampler differs from script 09 mcmc() at seed {s}")

    methods, recs_by = [], {}
    refs = code_refs()
    timings = {}
    for spec in METHODS:
        mid = spec["id"]
        ts = time.time()
        res, recs = evaluate(runner, mid, n_draws, seed, claims, nat, fails)
        recs_by[mid] = recs
        strat_name = spec["strata"]
        lower = {"strength": export04.LOWER}.get(mid, MIN_EFFECTIVE if mid in V2_MCMC else None)
        params = {}
        if mid == "strength":
            params = {"sweeps": sweeps, "steps": int(sweeps * len(t.w)), "lower": export04.LOWER}
        elif mid in V2_MCMC:
            params = {"sweeps": sweeps, "steps": int(sweeps * len(runner.e)), "lower": MIN_EFFECTIVE}
        elif mid in WIRING:
            params = {"rewire_sweeps": rewire_sweeps, "steps": runner.rewire_steps}
        elif mid == "variability":
            params = {"sigma": runner.sigma, "homologue_pairs": runner.pairs, "min_syn": HOMOLOGUE_MIN_SYN,
                      "sigma_at_default_min_syn": runner.sigma_default[0], "pairs_at_default_min_syn": runner.sigma_default[1]}
        m = {"id": mid, "family": spec["family"], "kind": spec["kind"], "fn": spec["fn"], "code": refs[mid],
             "scope": spec["scope"], "lower": lower, "strata": strat_name, "params": params,
             "n_draws": res["n_draws"], "changed_in_draws": res["changed_in_draws"], "draws": res["draws"],
             "checks": res["checks"], "census": res["census"], "demos": res["demos"],
             "trace": None, "coverage": None, "rejections": [],
             "real": {"file": "summary.json", "key": mid} if spec["family"] == "original" else
                     {"file": "surrogates.json", "key": mid,
                      "omit": ["type_pair_total_max_rel_err", "motif_class_block_total_max_rel_err"] if mid in WIRING else []}}
        if spec["kind"] == "chain":
            try:
                m["trace"] = chain_trace(runner, mid, trace_cap)
                fails += [f"V11 {mid}: {p}" for p in replay_trace(t, runner, mid, m["trace"])]
            except CheckError as exc:
                fails.append(f"V10 {str(exc)}")
            cov, probs = coverage(runner, mid, coverage_steps)
            fails += [f"V9 {p}" for p in probs]
            m["coverage"] = cov
            m["rejections"] = mcmc_gallery(t, runner, mid) if mid in MCMC else swap_gallery(t, runner, mid)
            m["rejections_from"] = "enumerated from the native toy"
        if mid in WIRING:
            m["collisions"] = {"draws_with": res["demos"]["draws_with_collision"], "total": res["n_draws"],
                               "max_per_draw": max(r.stats["collisions"] for r in recs)}
        if mid in ("typepair", "motif"):
            ch = res["changed_in_draws"]
            if all(ch) or not any(ch):
                fails.append(f"V10 {mid}: changed_in_draws is all {ch[0]}")
        timings[mid] = time.time() - ts
        methods.append(m)

    # V10: at least one valid tied-weight swap
    rw = next(m for m in methods if m["id"] == "rewire")
    if not rw["coverage"]["valid"]:
        fails.append("V10 no valid tied-weight swap on the toy")

    # V13: the alpha dose is linear interpolation
    null_w = recs_by["strength6"][0].w
    dose_err = max(float(np.abs(interpolate(t.w, null_w, al) - ((1 - al) * t.w + al * null_w)).max())
                   for al in (0.0, 0.25, 1.0))
    if dose_err != 0 or not np.array_equal(interpolate(t.w, null_w, 1.0), null_w) or \
            not np.array_equal(interpolate(t.w, null_w, 0.0), t.w):
        fails.append(f"V13 interpolate deviates from (1-a)*native + a*null by {dose_err}")

    ts = time.time()
    exh = exhaustive(runner, diag_runs)
    timings["exhaustive"] = time.time() - ts

    doc = {
        "schema": 1,
        "generated": {"script": "scripts/16_export_methods.py", "seed": seed, "n_draws": n_draws, "sweeps": sweeps,
                      "rewire_sweeps": rewire_sweeps, "trace_cap": trace_cap, "diag_runs": diag_runs,
                      "coverage_steps": coverage_steps, "draw_seeds": f"seed*1000 + i, i < n_draws",
                      "trace_seeds": f"{TRACE_SEED} + step", "numpy": np.__version__, "numba": numba.__version__,
                      "python": platform.python_version()},
        "toy": toy_json(t, nat, recip_distinct),
        "invariants": [{"id": i, "label": lab, "help": h, "unit": u, "err_help": eh} for i, lab, h, u, eh in INVARIANTS],
        "methods": methods,
        "exhaustive": exh,
        "dose": {"fn": "nulls.interpolate", "code": code_refs_dose(), "alphas": [0, 0.25, 1], "max_abs_err": dose_err,
                 "formula": "(1 − α)·native + α·null"},
        "caveats": caveats(t, runner, nat, nat_oracle, recs_by, methods),
    }
    doc = jsonable(doc)
    probs, size = validate_schema(doc)
    fails += [f"V14 {p}" for p in probs]
    if fails:
        raise CheckError(f"{len(fails)} check(s) failed:\n  " + "\n  ".join(fails))
    doc["_meta"] = {"bytes": size, "seconds": round(time.time() - t0, 1), "timings": timings}
    return doc


def code_refs_dose():
    return [source_ref(interpolate)]


def toy_json(t, nat, recip_distinct):
    a = adjacency(t, t.dst, t.live)
    nodes = [{"id": i, "name": t.names[i], "type": int(t.ntype[i]), "superclass": int(t.sc[i]), "sign": int(t.sign[i]),
              "side": "L" if t.side[i] == 1 else "R", "x": t.xy[i][0], "y": t.xy[i][1]} for i in range(t.n)]
    edges = []
    for e in range(len(t.w)):
        s, d = int(t.src[e]), int(t.dst[e])
        ffd = int(sum(a[s, k] and a[k, d] for k in range(t.n) if k not in (s, d))) if t.live[e] and s != d else 0
        edges.append({"id": e, "src": s, "dst": d, "name": ename(t, e), "w": int(t.w[e]), "effective": bool(t.live[e]),
                      "autapse": bool(t.autapse[e]), "recip": bool(t.recip[e]), "recip_distinct": bool(recip_distinct[e]),
                      "ff": int(t.ff[e]), "ff_distinct": ffd, "motif_class": int(t.mclass[e]),
                      "strata": {"super": int(t.super_st[e]), "type": int(t.type_st[e]), "motif": int(t.motif_st[e])}})
    live = t.live
    return {"min_effective": MIN_EFFECTIVE, "lower_w3": export04.LOWER, "signs": SIGNS, "superclasses": SUPERCLASSES,
            "types": TYPES, "nodes": nodes, "edges": edges, "strata_labels": strata_labels(t),
            "census": nat["census_full"],
            "strength": {"in_raw": np.bincount(t.dst, t.w, t.n).astype(int).tolist(),
                         "out_raw": np.bincount(t.src, t.w, t.n).astype(int).tolist(),
                         "in_eff": np.bincount(t.dst[live], t.w[live], t.n).astype(int).tolist(),
                         "out_eff": np.bincount(t.src[live], t.w[live], t.n).astype(int).tolist()}}


def caveats(t, runner, nat, nat_oracle, recs_by, methods):
    out = []
    by = {m["id"]: m for m in methods}
    # 1. rewire collisions with inert edges
    ex = []
    for mid in WIRING:
        pairs = enumerate_pairs(t, runner, mid)
        for p, (r, _) in sorted(pairs.items()):
            if r == "valid" and p[0] < p[1] and collisions_for_pair(t, p):
                e1, e2 = p
                ex.append({"method": mid, "edges": [e1, e2], "swap": f"{ename(t, e1)} × {ename(t, e2)}",
                           "lands_on": [ename(t, e, t.dst[[e1, e2][1 - i]]) for i, e in enumerate((e1, e2))
                                        if e in collisions_for_pair(t, p)]})
    out.append({"id": "rewire_inert_collision",
                "text": "Script 09 gives rewire_equal_weight only the effective (w ≥ 6) edges, and "
                        "rewire_reciprocity indexes only effective edges, so the duplicate check never sees the "
                        "inert 3–5-synapse connections. A swap can put an effective connection on a pair that "
                        "already has an inert one, leaving two edges between the same neurons.",
                "evidence": {"draws_with_collision": {mid: f"{by[mid]['collisions']['draws_with']}/"
                                                           f"{by[mid]['collisions']['total']}" for mid in WIRING},
                             "examples": ex[:4], "real_brain": "not measured"}})
    # 2. autapse in the motif census
    out.append({"id": "autapse_census",
                "text": "edge_motifs flags the autapse D2L→D2L as reciprocal (it is its own reverse), and "
                        "motif_census counts closures through the self-loop as feed-forward triangles. "
                        "mutual_dyads = flagged edges // 2 happens to equal the true pair count only because "
                        "there is one autapse.",
                "evidence": {"ff_triangles_code": nat_oracle["ff_triangles"],
                             "ff_triangles_distinct": nat_oracle["ff_triangles_distinct"],
                             "recip_flagged_edges": nat_oracle["recip_flagged_edges"],
                             "edges_in_distinct_mutual_pairs": 2 * nat_oracle["mutual_dyads_distinct"],
                             "mutual_dyads_code": nat_oracle["mutual_dyads"],
                             "mutual_dyads_distinct": nat_oracle["mutual_dyads_distinct"]}})
    # 3. script 09's rewire group-total artefact
    groups = {"superclass_block": t.super_st, "type_pair": t.type_st, "motif_class_block": t.motif_st}
    ev = {}
    for mid in WIRING:
        s09, mine = [], []
        for r in recs_by[mid]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                inv = export09.invariants(t.src, t.dst, t.w, t.live, r.d, r.w, t.sign, t.n, groups)
            s09.append((inv["type_pair_total_max_rel_err"], inv["motif_class_block_total_max_rel_err"]))
            mine.append((r.cmp["typepair_total"][1], r.cmp["motif_class_total"][1]))
        ev[mid] = {"script09_type_pair_max": max(x[0] for x in s09), "script09_motif_class_max": max(x[1] for x in s09),
                   "recomputed_type_pair_max": max(x[0] for x in mine),
                   "recomputed_motif_class_max": max(x[1] for x in mine),
                   "draws_recomputed_type_pair_changed": sum(x[0] > 0 for x in mine)}
    real = {}
    try:
        sj = json.loads((NULLS_DATA / "surrogates.json").read_text())
        real = {mid: {k: sj["conditions"][mid]["invariants"][k] for k in
                      ("type_pair_total_max_rel_err", "motif_class_block_total_max_rel_err")} for mid in WIRING}
    except (OSError, KeyError, ValueError):
        real = "surrogates.json not readable"
    out.append({"id": "script09_rewire_group_artefact",
                "text": "surrogates.json reports 0 for type_pair_total_max_rel_err and "
                        "motif_class_block_total_max_rel_err on rewire and rewirerecip. invariants() in script 09 "
                        "labels each edge with its native group and never recomputes it from the new target, so "
                        "these two numbers are 0 by construction. Run on the toy draws, the same function reports 0 "
                        "while groups recomputed from the new endpoints change.",
                "evidence": {"toy": ev, "real_brain_reported": real}})
    # 3b. type-pair totals: unconstrained inside a superclass stratum, measured on the toy
    tp_methods = ("strength", "strength6", "motif", "rewire", "rewirerecip")
    changed = {mid: next(c["changed"] for c in by[mid]["checks"] if c["inv"] == "typepair_total") for mid in tp_methods}
    real_tp = {}
    try:
        sj = json.loads((NULLS_DATA / "surrogates.json").read_text())
        real_tp = {mid: sj["conditions"][mid]["invariants"]["type_pair_total_max_rel_err"]
                   for mid in ("strength6", "motif")}
    except (OSError, KeyError, ValueError):
        real_tp = "surrogates.json not readable"
    still = [mid for mid, k in changed.items() if k == 0]
    mixed = runner.facts["strata_mixing_types"]
    text = ("Type-pair totals change only inside a stratum that has at least two source types and two target types; "
            f"on the toy that is {', '.join(mixed) or 'no stratum'}. ")
    if still:
        text += (f"{', '.join(still)} never changed a type-pair total in these draws, although the method does not "
                 "constrain them.")
    else:
        kept = [m["id"] for m in methods if next(c for c in m["checks"] if c["inv"] == "typepair_total")["changed"] == 0]
        text += (f"{', '.join(tp_methods)} change type-pair totals in these draws, although none of them is built "
                 f"to; of all 11 methods only {' and '.join(kept)} kept every type-pair total in every draw.")
    out.append({"id": "toy_type_pair_change", "text": text,
                "evidence": {"strata_mixing_types": mixed,
                             "draws_with_type_pair_change": {k: f"{v}/{by[k]['n_draws']}" for k, v in changed.items()},
                             "max_rel_err": {mid: next(c["err"]["max"] for c in by[mid]["checks"]
                                                       if c["inv"] == "typepair_total") for mid in tp_methods},
                             "real_brain_type_pair_total_max_rel_err": real_tp}})
    # 3c. rewirerecip's mutual-pair rejection is never reached on the toy
    rw = enumerate_pairs(t, runner, "rewire")
    rr = enumerate_pairs(t, runner, "rewirerecip")
    eff = set(zip(t.src[t.live].tolist(), t.dst[t.live].tolist()))
    mut = [p for p, (r, _) in sorted(rw.items()) if r == "valid" and p[0] < p[1] and creates_mutual(t, p, eff)]
    reach = 0
    for r in recs_by["rewirerecip"]:
        ex = set(zip(t.src[runner.rr_live].tolist(), r.d[runner.rr_live].tolist()))
        cand = [int(e) for e in np.flatnonzero(runner.rr_live) if (int(r.d[e]), int(t.src[e])) not in ex]
        for e1 in cand:
            for e2 in cand:
                if e1 == e2 or t.super_st[e1] != t.super_st[e2] or t.w[e1] != t.w[e2]:
                    continue
                a, b, c, d = (int(x) for x in (t.src[e1], r.d[e1], t.src[e2], r.d[e2]))
                if a == c or b == d or a == d or c == b or (a, d) in ex or (c, b) in ex:
                    continue
                reach += (d, a) in ex or (b, c) in ex
    out.append({"id": "rewirerecip_mutual_check_unused",
                "text": "rewire_reciprocity rejects a swap that would create a new two-way pair, but on the toy that "
                        "check never fires: every swap the plain rewire accepts that creates a two-way pair moves an "
                        "edge that is already reciprocated, and rewire_reciprocity never picks those edges.",
                "evidence": {"rewire_valid_swaps_creating_mutual": [f"{ename(t, a_)} × {ename(t, b_)}" for a_, b_ in mut],
                             "all_involve_reciprocal_edge": all(rr[p][0] == "reciprocal_edge" for p in mut),
                             "creates_mutual_proposals_from_native": sum(r_ == "creates_mutual" for r_, _ in rr.values()),
                             "creates_mutual_proposals_in_draw_states": reach,
                             "draw_states_checked": len(recs_by["rewirerecip"])}})
    # 4. homologue_sigma cut-off
    out.append({"id": "homologue_min_syn",
                "text": f"homologue_sigma's default min_syn=50 finds no type pair on the toy and returns "
                        f"(nan, 0); the toy uses min_syn={HOMOLOGUE_MIN_SYN}.",
                "evidence": {"default": {"sigma": runner.sigma_default[0], "pairs": runner.sigma_default[1]},
                             "toy": {"min_syn": HOMOLOGUE_MIN_SYN, "sigma": runner.sigma, "pairs": runner.pairs}}})
    # 5. stale summary.json trace keys
    try:
        sm = json.loads((NULLS_DATA / "summary.json").read_text())
        keys = sorted({k for row in sm["strength"]["trace"] for k in row})
    except (OSError, KeyError, ValueError):
        keys = []
    sampler_keys = sorted(recs_by["strength"][0].stats)
    stale = sorted(k for k in keys if k.startswith(("rect_", "hex_")))
    out.append({"id": "summary_trace_stale",
                "text": "summary.json's strength trace uses rect_*/hex_* move counters; the current sampler reports "
                        "c4_*, c6_*, … c16_*. The file predates the code, so the page does not show that trace.",
                "evidence": {"summary_trace_keys": stale, "sampler_keys": [k for k in sampler_keys if k.startswith("c")][:6]}})
    return out


# ------------------------------------------------------------------ main
def summary_line(m):
    cs = m["checks"]
    ex = [c for c in cs if c["claim"] == "exact"]
    un = [c for c in cs if c["claim"] == "unconstrained"]
    ap = [c for c in cs if c["claim"] == "approx"]
    s = (f"{m['id']:<12} {m['kind']:<13} exact {sum(c['passed'] == c['total'] for c in ex)}/{len(ex)} held "
         f"{m['n_draws']}/{m['n_draws']} | approx {len(ap)} | unconstrained {len(un)} "
         f"({sum(c['demonstrated'] for c in un)} changed on toy)")
    if m["trace"]:
        tr = m["trace"]
        s += f" | trace {tr['n_proposals']} proposals ({tr['accepted']} accepted)"
        cov = m["coverage"]
        s += f" | coverage {cov['observed']}/{cov['valid']}"
    if m.get("collisions"):
        s += f" | collisions in {m['collisions']['draws_with']}/{m['collisions']['total']} draws"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--trace-cap", type=int, default=2000)
    ap.add_argument("--diag-runs", type=int, default=4000,
                    help="toy-block runs; the 2x3 tables use 3.5x, the hexagon 0.5x this many draws")
    ap.add_argument("--coverage-steps", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    doc = build(args.draws, args.trace_cap, args.diag_runs, args.coverage_steps, args.seed)
    meta = doc.pop("_meta")
    for m in doc["methods"]:
        print(summary_line(m), flush=True)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    os.replace(tmp, out)
    print(f"wrote {os.path.relpath(out, PROJECT)}: {os.path.getsize(out)} bytes, {meta['seconds']} s "
          f"({', '.join(f'{k} {v:.1f}' for k, v in meta['timings'].items())})", flush=True)


if __name__ == "__main__":
    main()
