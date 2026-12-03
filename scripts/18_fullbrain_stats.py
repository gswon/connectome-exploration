#!/usr/bin/env python
"""Full-brain shuffle experiments: scores, tests and page files.

Protocol: .conn-agents/tasks/fullbrain-plan-v2.md §2-§3, §7.1 and its metric amendment fullbrain-plan-v2-metric.md:
T_cont is the confirmatory E1 statistic, T_rank is descriptive. T is computed here only; runners write raw counts.
In:  --results DIR (all *.ndjson[.gz] below), --panel, --draws DIR (sidecars), --maps DIR (.f32), --e4 DIR (fb_record
     JSON per condition), --manifest FILE, --legacy FILE (J1 legacy_collisions.json). Out: --out DIR: summary.json,
     regions.json, maps/<stim>.<cond>.u8, closedloop.json. Runner-output check: hpc/fullbrain/check_records.py.
Exit 0 = complete; 2 = confirmatory set incomplete (no p-values); 3 = only descriptive runs (E2, E3, gain grid) incomplete.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict, namedtuple
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

DELTA = 1.0                                   # Hz; minimum correct-direction response and normalisation floor
SEEDS = (1101, 1102, 1103)                    # every graph's score, native included
BAND_SEEDS = tuple(range(1101, 1121))         # native only, descriptive seed band
B_DRAWS = 199
ALPHA = Fraction(1, 20)
CONFIRMATORY = ("global", "histogram", "strength", "strength6", "motif", "typepair", "rewire2", "rewirerecip2")
DESCRIPTIVE = {"variability": 19, "binary": 1, "typemean": 1, "ablate_lplc2gf": 1}
GAINS = (0.5, 0.7)                            # fixed gain grid, native + spokes 0..GRID_N-1
GRID_N = 19
MAP_CONDS = ("native",) + CONFIRMATORY + ("variability", "binary", "typemean")
MAP_XMAX = 200.0                              # Hz at the ends of the signed log scale of the u8 maps
STEER = "steer"
VOLATILE = ("wall_ms", "prefix_wall_ms", "prefix_shared", "setup_ms", "loop_ms")
DROP = ("graph", "top_types", "dn_types", "musclegroup", "wing", "rhythm")

# ---------------------------------------------------------------- panel
Row = namedtuple("Row", "id family P Q primary driven")
class Panel:
    """E1 rows of the panel file, validated; comparator sets C_k by the frozen rule of v2 §3 step 4."""
    def __init__(self, d: dict, sha: str = ""):
        self.sha = sha
        self.pools = {k: frozenset(v) for k, v in d["pools"].items()}
        self.rows = [Row(s["id"], s["family"], s["P"], s["Q"], bool(s.get("in_primary")), frozenset(s.get("driven", ())))
                     for s in d["stimuli"] if s.get("P") and s.get("Q") and s.get("exp", "E1") == "E1"]
        self.by_id = {r.id: r for r in self.rows}
        self.steer = [r for r in self.rows if r.family == STEER]
        self.ranked = [r for r in self.rows if r.family != STEER]
        validate_panel(self)
        self.comps = {r.id: [j.id for j in self.rows if j.family != r.family and not j.driven & self.span(r)]
                      for r in self.ranked}
        if empty := [k for k, c in self.comps.items() if not c]:
            raise ValueError(f"rows without comparators: {empty}")
        e3 = d.get("e3") or {}
        self.e3_U = e3.get("U")
        self.e3_stims = e3.get("share_stimuli") or [r.id for r in self.rows if r.family in ("walk", "back")]
        self.e3_extra = [s["id"] for s in d["stimuli"] if s.get("exp") == "E3"]       # long and dose runs (J3)
        win = (d.get("windows_ms") or {}).get("drive")
        self.e1_drive_ms = win[1] - win[0] if win else 1000

    def span(self, r: Row) -> frozenset:
        return self.pools[r.P] | self.pools[r.Q]

    @classmethod
    def load(cls, path) -> "Panel":
        raw = Path(path).read_bytes()
        return cls(json.loads(raw), hashlib.sha256(raw).hexdigest())

def validate_panel(p: Panel) -> None:
    """The builder assertions of v2 §3, repeated here so a bad panel cannot be scored."""
    if len(p.by_id) != len(p.rows) or (p.steer and len(p.steer) != 2):
        raise ValueError("duplicate stimulus ids, or a steering row without exactly two stimuli")
    for r in p.rows:
        if not (p.pools.get(r.P) and p.pools.get(r.Q)):
            raise ValueError(f"row {r.id}: pool {r.P!r} or {r.Q!r} missing or empty")
        if p.pools[r.P] & p.pools[r.Q]:
            raise ValueError(f"row {r.id}: P and Q overlap")
        if r.driven & p.span(r):
            raise ValueError(f"row {r.id}: its own driven set touches its P or Q")

# ---------------------------------------------------------------- records
def read_ndjson(path) -> tuple[list, int]:
    """Records of one file; a torn line (killed task, then resumed) is skipped and counted."""
    out, bad = [], 0
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
        try:
            for line in filter(str.strip, f):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        except EOFError:                               # truncated gzip member: keep what was read
            bad += 1
    return out, bad

def graph_key(r: dict) -> tuple:
    i = r.get("index", r.get("draw"))
    return r["method"], 0 if i is None else int(i)

def win_s(r: dict, w: str) -> float:
    """Length of window w ("rest" or "drive") in seconds, from the record itself."""
    a, b = (0, r[f"{w}_ms"]) if f"{w}_ms" in r else r["windows_ms"][w]
    return (b - a) / 1000

def group_rate(g: dict, r: dict):
    """Evoked Hz (drive minus rest rate, mean per neuron) of one {n, rest_spikes, drive_spikes} group; None if fully driven."""
    ok = g is not None and g.get("n") and g.get("rest_spikes") is not None and g.get("drive_spikes") is not None
    return g["drive_spikes"] / g["n"] / win_s(r, "drive") - g["rest_spikes"] / g["n"] / win_s(r, "rest") if ok else None

class Store:
    """Records by graph: e1[g][(stim, seed, gain)], e3[g][(stim, seed, gain, rate, drive_ms)], e2[g][(seed, gain)]."""
    def __init__(self, panel: Panel):
        self.panel, self.bad = panel, 0
        self.e1, self.e3, self.e2 = defaultdict(dict), defaultdict(dict), defaultdict(dict)

    def add(self, r: dict) -> None:
        for k in DROP:
            r.pop(k, None)
        g, gain = graph_key(r), float(r.get("gain", 1))
        if r.get("exp") == "E2" or "looms" in r:
            tab, key = self.e2, (r["seed"], gain)
        elif (r.get("exp", "E1") == "E1" and r["stim"] in self.panel.by_id and not r.get("tag")
              and not r.get("protocol_override") and round(win_s(r, "drive") * 1000) == self.panel.e1_drive_ms):
            tab, key = self.e1, (r["stim"], r["seed"], gain)
        else:
            tab, key = self.e3, (r["stim"], r["seed"], gain, r.get("rate_hz"), round(win_s(r, "drive") * 1000))
        old = tab[g].get(key)
        stable = lambda x: {k: v for k, v in x.items() if k not in VOLATILE}
        if old is not None and stable(old) != stable(r):
            raise ValueError(f"conflicting records for {g} {key}")
        tab[g][key] = r

    def load(self, root) -> "Store":
        for f in (f for f in sorted(Path(root).rglob("*.ndjson*")) if f.name.endswith((".ndjson", ".ndjson.gz"))):
            recs, bad = read_ndjson(f)
            self.bad += bad
            for r in recs:
                self.add(r)
        return self

# ---------------------------------------------------------------- E1 metric
def pool_rate(rec: dict, name: str):
    """a(A, j, s): evoked Hz of pool A in one run; None if fully driven."""
    return group_rate(rec["pools"][name], rec)

def seed_mean(recs: list, name: str):
    """ā: mean over seeds of a; None if the pool is missing in any seed."""
    v = [pool_rate(r, name) for r in recs]
    return None if any(x is None for x in v) else math.fsum(v) / len(v)

@dataclass(frozen=True)
class Resp:
    """Row k's pools under one stimulus j, seeds averaged: p = ā(P_k, j), r = ā(Q_k, j); c contrast, u selectivity."""
    p: float | None
    r: float | None
    ok = property(lambda s: s.p is not None and s.r is not None)
    c = property(lambda s: s.p - s.r)
    u = property(lambda s: 0.0 if abs(s.p) + abs(s.r) < DELTA else s.c / (abs(s.p) + abs(s.r)))

def passes(x: Resp) -> bool:
    """g_k: minimum correct-direction response (a null pool fails)."""
    return x.ok and x.c >= DELTA and x.p >= DELTA

# The per-row score functions and steering rules. row_* get the own response and the comparator responses
# (C_k order); steer_* get the two sides' own responses. T_cont decides; T_rank is descriptive (exact Fractions).
def row_cont(own: Resp, comps: list) -> float:
    if not passes(own):
        return 0.0
    b = math.fsum(max(x.u, 0.0) for x in comps) / len(comps)          # B_k: competing positive selectivity
    return (1.0 + own.u - b) / 2.0

def steer_cont(sides: list) -> float:
    h = sum(passes(x) for x in sides)
    return 0.0 if h == 0 else 0.5 if h == 1 else 0.5 + math.fsum(x.u for x in sides) / 4.0

def row_rank(own: Resp, comps: list) -> Fraction:
    if not passes(own):
        return Fraction(0)
    return Fraction(sum(2 if own.u > x.u else 1 if own.u == x.u else 0 for x in comps), 2 * len(comps))

def steer_rank(sides: list) -> Fraction:
    return Fraction(sum(passes(x) for x in sides), len(sides))

STATS = {"cont": (row_cont, steer_cont), "rank": (row_rank, steer_rank)}

def responses(panel: Panel, tab: dict, seeds=SEEDS, gain: float = 1.0) -> dict:
    """{row: (own Resp, [comparator Resp])}; raises on a missing record or a masked comparator pool."""
    if miss := next(((j.id, s) for j in panel.rows for s in seeds if (j.id, s, gain) not in tab), None):
        raise ValueError(f"missing record: stimulus {miss[0]}, seed {miss[1]}, gain {gain}")
    recs = {j.id: [tab[(j.id, s, gain)] for s in seeds] for j in panel.rows}
    full = defaultdict(int)                            # unmasked pool size = largest n seen
    for k, p in ((k, p) for r in itertools.chain(*recs.values()) for k, p in r["pools"].items()):
        full[k] = max(full[k], (p or {}).get("n") or 0)
    out = {}
    for k in panel.rows:
        def resp(j, k=k):
            return Resp(seed_mean(recs[j], k.P), seed_mean(recs[j], k.Q))
        comps = []
        for j in panel.comps.get(k.id, []):
            x = resp(j)
            masked = any((r["pools"][n] or {}).get("n") != full[n] for r in recs[j] for n in (k.P, k.Q))
            if not x.ok or masked:
                raise ValueError(f"row {k.id}: comparator {j} has P or Q masked; the panel's comparator rule is broken")
            comps.append(x)
        out[k.id] = (resp(k.id), comps)
    return out

def score(panel: Panel, resp: dict, stat: str = "cont") -> dict:
    """T, T_all and row scores of one statistic from responses()."""
    row_fn, steer_fn = STATS[stat]
    rows = {k.id: row_fn(*resp[k.id]) for k in panel.ranked}
    prim = [k.id for k in panel.ranked if k.primary]
    if panel.steer:
        rows[STEER] = steer_fn([resp[k.id][0] for k in panel.steer])
        if any(k.primary for k in panel.steer):
            prim.append(STEER)
    return {"T": sum(rows[i] for i in prim) / len(prim), "T_all": sum(rows.values()) / len(rows), "rows": rows}

def score_graph(panel: Panel, tab: dict, seeds=SEEDS, gain: float = 1.0) -> dict:
    """Both statistics plus the own contrasts c_k(k) and gates; T is T_cont."""
    resp = responses(panel, tab, seeds, gain)
    cont, rank = score(panel, resp, "cont"), score(panel, resp, "rank")
    own = {k: v[0] for k, v in resp.items()}
    return {"T": cont["T"], "T_all": cont["T_all"], "rows": cont["rows"], "T_rank": rank["T"],
            "T_all_rank": rank["T_all"], "rows_rank": rank["rows"],
            "c": {k: x.c if x.ok else None for k, x in own.items()}, "pass": {k: passes(x) for k, x in own.items()}}

# ---------------------------------------------------------------- tests
def p_value(t_native, t_draws) -> tuple[int, Fraction]:
    """Upper-tail Monte Carlo p; ties count against native."""
    c = sum(t >= t_native for t in t_draws)
    return c, Fraction(1 + c, len(t_draws) + 1)

def holm(p: dict, alpha: Fraction = ALPHA) -> dict:
    """{name: (adjusted p, rejected)}; exact rational comparisons."""
    order, m = sorted(p, key=lambda k: p[k]), len(p)
    out, run, go = {}, Fraction(0), True
    for i, k in enumerate(order):
        run = max(run, min(Fraction(1), (m - i) * p[k]))
        go = go and (m - i) * p[k] <= alpha
        out[k] = (run, go)
    return out

# ---------------------------------------------------------------- E3 share, E2 loom
def run_excess(r: dict) -> tuple:
    """(pos_U, pos_E, neg_U, neg_E) of one run: the runner's sums over neurons of max(±x_n, 0), Hz (U ⊂ E)."""
    return r["pos_excess"]["U"], r["pos_excess"]["E"], r["neg_excess"]["U"], r["neg_excess"]["E"]

def e3_share(panel: Panel, tab: dict, seeds=SEEDS) -> dict:
    """Share of increased activity in the walking circuit, mean over s1-s4; suppression reported separately."""
    ex = np.array([[run_excess(tab[(j, s, 1.0)]) for s in seeds] for j in panel.e3_stims], float)  # stim x seed x 4
    a, b = ex[:, :, 0].sum(1), ex[:, :, 1].sum(1)
    shares = [float(x / y) if y > 0 else 0.0 for x, y in zip(a, b)]          # Σ_seeds A / Σ_seeds B; 0 if B = 0
    return {"share": float(np.mean(shares)), "share_by_stim": dict(zip(panel.e3_stims, shares)),
            "zero_denominator": [j for j, y in zip(panel.e3_stims, b) if y <= 0],
            "suppression_U": float(ex[:, :, 2].mean()), "suppression_outside_U": float((ex[:, :, 3] - ex[:, :, 2]).mean())}

def loom_graph(tab: dict, seeds=SEEDS, gain: float = 1.0) -> dict:
    """E2 readouts of one graph over the given seeds (escapes out of all looms; means over looms)."""
    rs = [tab[(s, gain)] for s in seeds]
    lm = [x for r in rs for x in r["looms"]]
    mean = lambda f: float(np.mean(v)) if (v := [y for y in map(f, lm) if y is not None]) else None
    return {"escapes": sum(r["escapes"] for r in rs), "of": sum(r["n_looms"] for r in rs),
            "false_alarms": sum(r["false_alarms"] for r in rs), "gf_max": mean(lambda x: x["gf_max"]),
            **{c: {w: mean(lambda x: (x.get(c) or {}).get(w)) for w in ("pre", "loom")} for c in ("lplc2", "lc4")}}

# ---------------------------------------------------------------- regions.json, maps, closedloop.json
def _evoked(r, field):
    g = r.get(field)
    return None if g is None else [np.nan if (x := group_rate(k, r)) is None else x for k in g]

def _tcourse(r):
    tc, ar = r.get("timecourse"), r.get("area")
    if not tc or ar is None:
        return None
    return [[np.nan if not a.get("n") else c / a["n"] / (tc["bin_ms"] / 1000) for c in row] for row, a in zip(tc["area"], ar)]

VECTORS = {"area": lambda r: _evoked(r, "area"), "superclass": lambda r: _evoked(r, "superclass"),
           "legpool": lambda r: _evoked(r, "legpool"), "timecourse": _tcourse}

def graph_vectors(recs: list) -> dict:
    """Seed-mean evoked Hz per area, superclass and leg pool, and Hz per neuron per bin per area, of one graph."""
    out = {}
    for name, f in VECTORS.items():
        v = [f(r) for r in recs]
        if all(x is not None for x in v):
            out[name] = np.nanmean(np.array(v, dtype=float), axis=0)
    return out

def _jl(a, nd=3):
    a = np.round(np.asarray(a, float), nd)
    return np.where(np.isnan(a), None, a).tolist()

def region_stats(vecs: list, native: bool) -> dict:
    """native: vecs[0] = 3-seed mean, then one vector per seed -> mean + per-seed min/max; draws: 5/50/95 %."""
    out = {}
    for name in [k for k in VECTORS if vecs and all(k in v for v in vecs)]:     # fixed order (a set's is per-run)
        st = np.array([v[name] for v in vecs])
        if native:
            out[name] = {"mean": _jl(st[0]), "lo": _jl(np.nanmin(st[1:], 0)), "hi": _jl(np.nanmax(st[1:], 0))}
        else:
            q = np.nanquantile(st, [0.05, 0.5, 0.95], axis=0)
            out[name] = {"q05": _jl(q[0]), "q50": _jl(q[1]), "q95": _jl(q[2]), "n": len(vecs)}
    return out

def build_regions(store: Store) -> dict:
    """{E1: {stim: {cond: stats}}, E3: {stim@rateHz/drive_ms: {cond: stats}}}, gain 1 only."""
    out = {"E1": defaultdict(dict), "E3": defaultdict(dict)}
    for exp, tabs in (("E1", store.e1), ("E3", store.e3)):
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # group -> cond -> graph -> [rec]
        for (m, i), tab in tabs.items():
            for key, r in tab.items():
                if key[2] == 1.0:
                    grp = key[0] if exp == "E1" else f"{key[0]}@{key[3]}Hz/{key[4]}ms"
                    groups[grp][m][(i, key[1]) if m == "native" else i].append(r)
        for grp, conds in groups.items():
            for m, graphs in conds.items():
                if m == "native":                 # 3-seed mean only when all three seeds are present
                    main = [r for (i, s), rs in graphs.items() for r in rs if s in SEEDS]
                    vecs = [graph_vectors(main)] + [graph_vectors(rs) for rs in graphs.values()]
                    out[exp][grp][m] = region_stats(vecs, True) if len(main) == len(SEEDS) else {}
                else:                             # a draw with a missing seed is excluded, never pooled
                    full = {i: rs for i, rs in graphs.items() if sorted(r["seed"] for r in rs) == sorted(SEEDS)}
                    out[exp][grp][m] = {**region_stats([graph_vectors(rs) for rs in full.values()], False),
                                        "excluded_partial": sorted(set(graphs) - set(full))}
    return out

def encode_map(x: np.ndarray, xmax: float = MAP_XMAX) -> np.ndarray:
    """Evoked Hz -> uint8: 0 = driven (NaN), 128 = 0 Hz, 1..255 = signed log1p scale reaching ±xmax."""
    s = np.clip(np.sign(x) * np.log1p(np.abs(x)) / np.log1p(xmax), -1, 1)
    return np.where(np.isnan(x), 0, 128 + np.rint(127 * np.nan_to_num(s))).astype(np.uint8)

def write_maps(maps_dir, out_dir, panel: Panel) -> list:
    """maps/<stim>.<cond>.u8 = encoded mean over seeds 1101-1103 of index 0 of each condition (gain 1)."""
    done = []
    for cond in MAP_CONDS:
        for row in panel.rows:
            fs = [Path(maps_dir) / f"{cond}.0.{row.id}.s{s}.f32" for s in SEEDS]
            if all(f.exists() for f in fs):
                x = np.mean([np.fromfile(f, np.float32).astype(float) for f in fs], axis=0)
                encode_map(x).tofile(Path(out_dir) / "maps" / f"{row.id}.{cond}.u8")
                done.append(f"{row.id}.{cond}")
    return done

def merge_closedloop(e4_dir) -> dict:
    """closedloop.json: the per-condition fb_record files merged (one run length for all)."""
    out = {}
    for f in sorted(Path(e4_dir).glob("*.json")):
        d = json.loads(f.read_text())
        if out and (d["secs"], d["window"]) != (out["secs"], out["window"]):
            raise ValueError(f"{f}: run length differs from the other E4 files")
        out = out or {**d, "runs": {}, "meta": {}}
        out["runs"].update(d["runs"]), out["meta"].update(d.get("meta", {}))
    return out

# ---------------------------------------------------------------- summary.json
def _try(f, *a, **k):
    try:
        return f(*a, **k)
    except (KeyError, ValueError, TypeError) as e:
        return e

def _desc(sc) -> dict:
    fl = lambda d: {k: float(v) for k, v in d.items()}
    return {"T": float(sc["T"]), "T_all": float(sc["T_all"]), "T_rank": float(sc["T_rank"]), "T_all_rank": float(sc["T_all_rank"]),
            "rows": fl(sc["rows"]), "rows_rank": fl(sc["rows_rank"]), "c": sc["c"], "pass": sc["pass"]}

def native_band(panel: Panel, tab: dict) -> dict:
    """T over every 3-seed subset of the native band seeds present (descriptive simulation noise)."""
    have = [s for s in BAND_SEEDS if all((r.id, s, 1.0) in tab for r in panel.rows)]
    sc = [score_graph(panel, tab, sub) for sub in itertools.combinations(have, 3)]
    q = lambda v: [float(x) for x in np.quantile(np.array(v, float), [0.05, 0.5, 0.95])] if v else None
    return {"seeds": have, "n_subsets": len(sc), "T": sorted(float(s["T"]) for s in sc), "T_q": q([s["T"] for s in sc]),
            "T_all_q": q([s["T_all"] for s in sc]), "T_rank_q": q([s["T_rank"] for s in sc]),
            "rows_q": {k: q([s["rows"][k] for s in sc]) for k in (sc[0]["rows"] if sc else ())}}

def method_block(panel: Panel, store: Store, m: str, n: int, nat) -> dict:
    scores = [_try(score_graph, panel, store.e1.get((m, i), {})) for i in range(n)]
    missing = [i for i, s in enumerate(scores) if isinstance(s, Exception)]
    ok = [s for s in scores if not isinstance(s, Exception)]
    blk = {"n": n, "complete": not missing, "missing": missing[:50], "n_missing": len(missing),
           "errors": {i: str(scores[i]) for i in missing[:5]},
           "T": [float(s["T"]) for s in ok], "T_rank": [float(s["T_rank"]) for s in ok], "T_all": [float(s["T_all"]) for s in ok],
           "rows": {k: [float(s["rows"][k]) for s in ok] for k in (ok[0]["rows"] if ok else ())}}
    if nat is not None and not missing:
        blk["exceed"], blk["p_exact"] = p_value(nat["T"], [s["T"] for s in ok])
        blk["exceed_rank"] = p_value(nat["T_rank"], [s["T_rank"] for s in ok])[0]
    blk["e3_share"] = [None if isinstance(x, Exception) else x["share"]
                       for x in (_try(e3_share, panel, store.e1.get((m, i), {})) for i in range(n))]
    blk["e2"] = [{"index": i, **x} for i in range(min(n, GRID_N))      # complete graphs only; see descriptive_coverage
                 if not isinstance(x := _try(loom_graph, store.e2.get((m, i), {})), Exception)]
    return blk

def desc_graphs() -> list:
    """Graphs of the descriptive J3/J4 runs: native, spokes 0..GRID_N-1 of each method, the descriptive graphs."""
    return ([("native", 0)] + [(m, i) for m in CONFIRMATORY for i in range(GRID_N)]
            + [(m, i) for m, n in DESCRIPTIVE.items() for i in range(n)])

def coverage(expected: dict, have: set) -> dict:
    """Expected {graph: [key]} against observed {(graph, key)}; graphs with any key missing are listed."""
    miss = {f"{m}.{i}": [k for k in ks if ((m, i), k) not in have] for (m, i), ks in expected.items()}
    miss = {g: {"n": len(ks), "first": ks[:6]} for g, ks in miss.items() if ks}
    return {"expected_graphs": len(expected), "complete_graphs": len(expected) - len(miss), "missing": miss}

def descriptive_coverage(panel: Panel, store: Store) -> dict:
    """E2 (seeds; native also its band), E3 long/dose (stimulus, seed) and gain grid (stimulus, seed, gain) coverage."""
    g0, graphs = ("native", 0), desc_graphs()
    return {"E2": coverage({g: list(SEEDS if g != g0 else BAND_SEEDS) for g in graphs},
                           {(g, k[0]) for g, t in store.e2.items() for k in t if k[1] == 1.0}),
            "E3": coverage({g: [(j, s) for j in panel.e3_extra for s in SEEDS] for g in graphs},
                           {(g, k[:2]) for g, t in store.e3.items() for k in t if k[2] == 1.0}),
            "gain_grid": coverage({g: [(r.id, s, x) for x in GAINS for r in panel.rows for s in SEEDS]
                                   for g in graphs if g[0] in ("native",) + CONFIRMATORY},
                                  {(g, k) for g, t in store.e1.items() for k in t})}

def build_summary(panel: Panel, store: Store, sidecars: dict, manifest: dict, B: int = B_DRAWS) -> dict:
    nat_tab = store.e1.get(("native", 0), {})
    nat = score_graph(panel, nat_tab)
    e1 = {"native": {**_desc(nat), "T_le_half": float(nat["T"]) <= 0.5, "band20": native_band(panel, nat_tab),
                     "rest_rate": float(np.mean([r["all"]["rest_spikes"] / r["all"]["n"] / win_s(r, "rest")
                                                 for k, r in nat_tab.items() if k[1] in SEEDS and k[2] == 1.0])),
                     "n_pos": {r.id: float(np.mean([nat_tab[(r.id, s, 1.0)].get("n_pos", np.nan) for s in SEEDS]))
                               for r in panel.rows}},
          "statistic": "T_cont (confirmatory); T_rank descriptive", "methods": {}, "descriptive": {}}
    for m in CONFIRMATORY:
        blk = method_block(panel, store, m, B, nat)
        ec = [sidecars[(m, i)]["edges_changed_frac"] for i in range(B) if (m, i) in sidecars]
        blk["edges_changed_frac"] = {"median": float(np.median(ec)), "min": float(min(ec)), "max": float(max(ec)), "n": len(ec)} if ec else None
        T_of = lambda s: None if isinstance(s, Exception) else float(s["T"])
        blk["gain_grid"] = {str(g): {"native_T": T_of(_try(score_graph, panel, nat_tab, gain=g)),
                                     "T": [T_of(_try(score_graph, panel, store.e1.get((m, i), {}), gain=g)) for i in range(GRID_N)]}
                            for g in GAINS}
        e1["methods"][m] = blk
    complete = all(e1["methods"][m]["complete"] for m in CONFIRMATORY)     # Holm only over the planned family
    h = holm({m: e1["methods"][m]["p_exact"] for m in CONFIRMATORY}) if complete else {}
    for m in CONFIRMATORY:
        p, (padj, rej) = e1["methods"][m].pop("p_exact", None), h.get(m, (None, None))
        e1["methods"][m].update(p=p if complete else None, p_holm=padj, rejected=rej)   # no p before the set is complete
    e1["holm"] = "run over all eight methods at alpha 0.05" if complete else "not run: a confirmatory method is incomplete"
    for m, n in DESCRIPTIVE.items():
        e1["descriptive"][m] = blk = method_block(panel, store, m, n, None)
        if n == 1:
            sc = _try(score_graph, panel, store.e1.get((m, 0), {}))
            blk["score"] = None if isinstance(sc, Exception) else _desc(sc)
    e2n, cov = store.e2.get(("native", 0), {}), descriptive_coverage(panel, store)
    return {"descriptive_incomplete": any(c["missing"] for c in cov.values()), "descriptive_coverage": cov,
            "protocol": {"plan_sha256": manifest.get("plan_sha256"), "panel_sha256": panel.sha, "seeds": list(SEEDS),
                         "band_seeds": list(BAND_SEEDS), "B": B, "delta_hz": DELTA, "alpha": float(ALPHA),
                         "maps": {"encoding": "u8: 0 driven; 128 + round(127*sign(x)*log1p|x|/log1p(xmax))", "xmax": MAP_XMAX}},
            "E1": e1, "E3": {"native": _try(e3_share, panel, nat_tab)},
            "E2": {"native": _try(loom_graph, e2n) if e2n else None,
                   "native_band": {s: {"escapes": e2n[(s, 1.0)]["escapes"], "of": e2n[(s, 1.0)]["n_looms"]}
                                   for s in BAND_SEEDS if (s, 1.0) in e2n}},
            "torn_lines": store.bad, "manifest": manifest}

def legacy_counts(path) -> dict:
    """Plan v2 §5: legacy (scripts/09, seed 11) rewire draws regenerated in J1; edges landing on an inert w 3-5 pair."""
    d, keep = json.loads(Path(path).read_text()), ("seed", "sweeps", "edges_rewired", "inert_collisions", "duplicates_w3")
    return {"edges_w3": d["inputs"]["edges"], "source": "J1 task 6: scripts/17_fullbrain_draws.py --legacy-collisions",
            "draws": {k: {**{f: v[f] for f in keep}, "inert_per_rewired_edge": v["inert_collisions"] / v["edges_rewired"]}
                      for k, v in d["draws"].items()}}

def dump(obj) -> str:
    """Compact JSON; exact Fractions -> float, numpy ints -> int, a failed computation (exception) -> null."""
    return json.dumps(obj, separators=(",", ":"), default=lambda o: None if isinstance(o, Exception)
                      else float(o) if isinstance(o, Fraction) else int(o))

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", default="config/fullbrain_panel.json")
    for k in ("--results", "--out", "--draws", "--maps", "--e4", "--manifest", "--legacy"):
        ap.add_argument(k)
    a = ap.parse_args(argv)
    panel = Panel.load(a.panel)
    store = Store(panel).load(a.results)
    sides = (json.loads(f.read_text()) for f in Path(a.draws).glob("*.json")) if a.draws else ()
    sidecars = {(d["method"], int(d["index"])): d for d in sides if d.get("role") != "hub" and d.get("index") is not None}
    (out := Path(a.out)).joinpath("maps").mkdir(parents=True, exist_ok=True)
    summary = build_summary(panel, store, sidecars, json.loads(Path(a.manifest).read_text()) if a.manifest else {})
    summary["maps_written"] = write_maps(a.maps, out, panel) if a.maps else []
    if a.legacy:
        summary["legacy_collisions"] = legacy_counts(a.legacy)
    (out / "summary.json").write_text(dump(summary))
    (out / "regions.json").write_text(dump(build_regions(store)))
    if a.e4:
        (out / "closedloop.json").write_text(dump(merge_closedloop(a.e4)))
    inc, desc = [m for m in CONFIRMATORY if not summary["E1"]["methods"][m]["complete"]], summary["descriptive_incomplete"]
    print(json.dumps({"native_T": summary["E1"]["native"]["T"], "incomplete": inc, "descriptive_incomplete": desc,
                      "descriptive_missing_graphs": {k: len(c["missing"]) for k, c in summary["descriptive_coverage"].items()},
                      "torn_lines": store.bad, "rejected": {m: summary["E1"]["methods"][m]["rejected"] for m in CONFIRMATORY}}))
    return 2 if inc else 3 if desc else 0

if __name__ == "__main__":
    sys.exit(main())
