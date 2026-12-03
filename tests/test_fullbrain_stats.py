"""Synthetic cases for scripts/18_fullbrain_stats.py (plan v2 §3 as amended by fullbrain-plan-v2-metric.md).

Records are hand-built in the fb_openloop format (pool rates in Hz per non-driven neuron; a fully driven
pool reads n = 0). Rank-one fixtures use power-of-two amplitudes and zero rest rates, so pool means scale
exactly and the exact-equality ties that T_rank depends on are guaranteed.
"""
import functools
import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

def _load(name, path):
    sys.dont_write_bytecode = True   # no __pycache__ next to scripts/18 or hpc/fullbrain (hashed by the manifest)
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod

fs = _load("fullbrain_stats", "scripts/18_fullbrain_stats.py")
approx = lambda x: pytest.approx(x, abs=1e-12)

# ---------------------------------------------------------------- toy brain and panel (mirrors the §3 table)
ATOMS = [("T1L", 1), ("T1R", 2), ("T2L", 1), ("T2R", 1), ("T3L", 2), ("T3R", 1),          # leg MNs (T3/T1 asymmetric)
         ("TTMn", 1), ("DLMn", 1), ("ampUp", 1), ("ampDown", 1), ("unfold", 1), ("wingOther", 10),
         ("MN9", 1), ("feedOther", 10),
         ("DNg100", 1), ("DNg97", 1), ("DNp09", 1), ("MDN", 1), ("DNa02L", 1), ("DNa02R", 1), ("DNp01", 1),
         ("pIP10", 1), ("DNother", 3), ("LPLC2", 2), ("LB3", 2), ("cordIN", 4), ("brainIN", 4)]
IDS, _n = {}, 0
for _a, _k in ATOMS:
    IDS[_a] = list(range(_n, _n + _k))
    _n += _k
N = _n
ids = lambda *atoms: sorted(i for a in atoms for i in IDS[a])
LEG = ["T1L", "T1R", "T2L", "T2R", "T3L", "T3R"]
MM = LEG + ["TTMn", "DLMn", "ampUp", "ampDown", "unfold", "wingOther", "MN9", "feedOther"]
minus = lambda *x: [a for a in MM if a not in x]
POOLS = {"leg": ids(*LEG), "legT1": ids("T1L", "T1R"), "legT3": ids("T3L", "T3R"),
         "legL": ids("T1L", "T2L", "T3L"), "legR": ids("T1R", "T2R", "T3R"), "MM_leg": ids(*minus(*LEG)),
         "escMN": ids("TTMn", "DLMn"), "MM_esc": ids(*minus("TTMn", "DLMn")),
         "wingP": ids("ampUp", "ampDown", "unfold"), "MM_wing": ids(*minus("ampUp", "ampDown", "unfold")),
         "MN9": ids("MN9"), "MM_mn9": ids(*minus("MN9")), "DNp01": ids("DNp01"), "DN_other": ids("DNother"),
         "walkCircuit": ids(*LEG, "cordIN")}
PANEL_E_EXCL = ids("DNg100", "DNg97", "DNp09", "MDN")
STIMS = [("s1", "walk", "DNg100", "leg", "MM_leg", False), ("s2", "walk", "DNg97", "leg", "MM_leg", False),
         ("s3", "walk", "DNp09", "leg", "MM_leg", False), ("s4", "back", "MDN", "legT3", "legT1", True),
         ("s5", "steer", "DNa02L", "legL", "legR", True), ("s6", "steer", "DNa02R", "legR", "legL", True),
         ("s7", "escape", "DNp01", "escMN", "MM_esc", True), ("s8", "loom", "LPLC2", "DNp01", "DN_other", False),
         ("s9", "feed", "LB3", "MN9", "MM_mn9", False), ("s10", "song", "pIP10", "wingP", "MM_wing", True)]
SIDS = [s[0] for s in STIMS]

def panel_dict(**over):
    st = [{"id": i, "exp": "E1", "family": f, "driven": IDS[d], "P": p, "Q": q, "in_primary": pr}
          for i, f, d, p, q, pr in STIMS] + [{"id": "e3_s1", "exp": "E3", "driven": IDS["DNg100"], "drive_ms": 2000}]
    d = {"rate_hz": 100, "windows_ms": {"rest": [100, 500], "drive": [500, 1500]}, "pools": POOLS, "stimuli": st,
         "e3": {"U": "walkCircuit", "share_stimuli": ["s1", "s2", "s3", "s4"],
                "E_excluded": ids("DNg100", "DNg97", "DNp09", "MDN")}}
    d.update(over)
    return d

PANEL = fs.Panel(panel_dict())
PRIMARY = ["s4", "steer", "s7", "s10"]
K = ["s1", "s2", "s3", "s4", "s7", "s8", "s9", "s10"]
DRIVEN = {s[0]: IDS[s[2]] for s in STIMS}
GROUPS = [ids(*LEG), ids(*MM[6:]), ids("cordIN"), ids("brainIN")]          # stand-ins for areas / superclasses

def rec(stim, ev, seed=1101, method="native", index=0, gain=1.0, rest=None, null_as_none=False):
    """One fb_openloop record (plan §7.1 layout) from per-neuron evoked Hz; rest window 0.4 s, drive 1 s."""
    rest = np.zeros(N) if rest is None else rest
    mask = np.zeros(N, bool)
    mask[DRIVEN[stim]] = True
    rs, ds = rest * 0.4, (rest + ev) * 1.0                                 # spikes per neuron in each window

    def counts(ix):
        ok = [i for i in ix if not mask[i]]
        if not ok:
            return None if null_as_none else {"n": 0, "rest_spikes": None, "drive_spikes": None}
        return {"n": len(ok), "rest_spikes": float(rs[ok].sum()), "drive_spikes": float(ds[ok].sum())}
    e = np.ones(N, bool)
    e[PANEL_E_EXCL] = False
    E, U = ~mask & e, np.zeros(N, bool)
    U[POOLS["walkCircuit"]] = True
    U &= ~mask
    tc = [[float(ds[[i for i in g if not mask[i]]].sum()) * 0.05] * 2 for g in GROUPS]   # two 50 ms bins
    return {"exp": "E1", "method": method, "index": index, "stim": stim, "seed": seed, "gain": gain, "rate_hz": 100,
            "windows_ms": {"settle": [0, 100], "rest": [100, 500], "drive": [500, 1500]},
            "pools": {k: counts(ix) for k, ix in POOLS.items()}, "all": counts(range(N)),
            "pos_excess": {"U": float(np.maximum(ev[U], 0).sum()), "E": float(np.maximum(ev[E], 0).sum())},
            "neg_excess": {"U": float(np.maximum(-ev[U], 0).sum()), "E": float(np.maximum(-ev[E], 0).sum())},
            "n_pos": int((ev[~mask] > 0).sum()), "area": [counts(g) for g in GROUPS],
            "superclass": [counts(g) for g in GROUPS], "legpool": [counts(IDS[a]) for a in LEG],
            "timecourse": {"bin_ms": 50, "rest_bins": 1, "drive_bins": 1, "area": tc}}

def table(evs, seeds=fs.SEEDS, **kw):
    """evs: {stim: per-neuron evoked Hz} -> the Store.e1 table of one graph."""
    out = {}
    for s in seeds:
        for j in SIDS:
            out[(j, s, kw.get("gain", 1.0))] = rec(j, evs[j], seed=s, **kw)
    return out

def vec(**atoms):
    v = np.zeros(N)
    for a, x in atoms.items():
        v[IDS[a]] = x
    return v

def own_p_20(scale=1.0, **change):
    """Literal neuron-level fixture: each stimulus raises only its own P by 20 Hz."""
    out = {}
    for i, f, d, p, q, _ in STIMS:
        v = np.zeros(N)
        v[POOLS[change.get(i, p)]] = 20.0 * scale
        out[i] = v
    return out

V1 = vec(T1L=4, T1R=2, T2L=4, T2R=2, T3L=8, T3R=6, TTMn=10, DLMn=10, ampUp=9, ampDown=9, unfold=9, MN9=12,
         DNp01=6, DNother=1, DNg100=1, DNg97=1, DNp09=1, MDN=1, DNa02L=1, DNa02R=1, pIP10=1, LPLC2=1, LB3=1,
         cordIN=1, brainIN=1)      # rank-one spatial pattern: every row's P mean above its Q mean, left > right

def rank_one(amps):
    return {j: V1 * a for j, a in zip(SIDS, amps)}

def u_of(row, v=V1):
    """Independent u_k of a rank-one pattern: (P̄ − Q̄)/(P̄ + Q̄) over all pool members."""
    p, q = (float(np.mean(v[POOLS[n]])) for n in (PANEL.by_id[row].P, PANEL.by_id[row].Q))
    return (p - q) / (p + q)

def scored(evs, **kw):
    return fs.score_graph(PANEL, table(evs, **kw))

# ---------------------------------------------------------------- synthetic cases
def test_ideal_pool_level_fixture():
    """u_kk = 1, every comparator u_kj <= 0, u_55 = u_66 = 1: every q = 1, T = T_all = 1."""
    t = {}
    for s in fs.SEEDS:
        for j, f, d, p, q, _ in STIMS:
            r = rec(j, np.zeros(N), seed=s)
            for name, pool in r["pools"].items():
                if pool is not None and pool["n"]:
                    pool["drive_spikes"] = 20.0 * pool["n"] if name == p else 0.0   # 20 Hz over the 1 s drive
            t[(j, s, 1.0)] = r
    sc = fs.score_graph(PANEL, t)
    assert all(x == 1 for x in sc["rows"].values()) and sc["T"] == 1 and sc["T_all"] == 1
    assert sc["T_rank"] == 1 and sc["T_all_rank"] == 1

def test_literal_own_p_fixture_formula():
    sc = scored(own_p_20())
    b = {k: 0.0 for k in K}                     # hand-derived comparator penalties B_k
    b.update(s1=3 / 7, s2=3 / 7, s3=3 / 7, s4=(1 / 3) / 9)   # s4,s5,s6 hit all legs; s5 gives T3>T1 at 2:1 sizes
    assert sc["T"] == approx(1 - (b["s4"] + b["s7"] + b["s10"]) / 8)
    assert sc["T_all"] == approx(1 - sum(b.values()) / 18)
    assert sc["T_all"] < 1 and sc["rows"]["steer"] == 1
    for k in K:
        assert sc["rows"][k] == approx(1 - b[k] / 2)

@pytest.mark.parametrize("evs", [{j: np.zeros(N) for j in SIDS}, {j: np.full(N, 50.0) for j in SIDS}],
                         ids=["silence", "saturation"])
def test_silence_and_saturation(evs):
    sc = scored(evs)
    assert all(v == 0 for v in sc["rows"].values()) and sc["T"] == 0 and sc["T_all"] == 0
    assert sc["T_rank"] == 0 and not any(sc["pass"].values())

def test_rank_one_all_active():
    sc = scored(rank_one([8, 16, 8, 32, 16, 8, 64, 16, 8, 32]))
    assert sc["pass"] == {j: j != "s6" for j in SIDS}            # fixture precondition: gates as intended
    for k in K:
        assert sc["rows"][k] == approx(0.5) and sc["rows_rank"][k] == Fraction(1, 2)
    assert sc["rows"]["steer"] == 0.5 and sc["T"] == approx(0.5) and sc["T_all"] == approx(0.5)
    assert sc["T_rank"] == Fraction(1, 2)

def test_rank_one_with_s6_silent():
    sc = scored(rank_one([2, 2, 2, 16, 8, 0, 8, 2, 2, 8]))
    assert sc["pass"] == {j: j != "s6" for j in SIDS}
    for k in K:
        assert sc["rows"][k] == approx(0.5 + u_of(k) / (2 * len(PANEL.comps[k])))
    for k in ("s4", "s7", "s10"):
        assert len(PANEL.comps[k]) == 9
    assert sc["rows"]["steer"] == 0.5
    T = 0.5 + (u_of("s4") + u_of("s7") + u_of("s10")) / 72
    assert sc["T"] == approx(T) and 0.5 < sc["T"] <= 13 / 24
    assert sc["T_all"] == approx(0.5 + sum(u_of(k) / len(PANEL.comps[k]) for k in K) / 18)
    assert sc["T_rank"] == Fraction(13, 24)

def test_bilateral_steering():
    evs = own_p_20(s5="leg", s6="leg")
    assert scored(evs)["rows"]["steer"] == 0

def test_scaling():
    base = scored(own_p_20())
    up = scored(own_p_20(scale=10))
    for key in ("T", "T_all", "T_rank", "T_all_rank"):
        assert up[key] == approx(base[key])
    down = scored(own_p_20(scale=1e-12))
    assert all(v == 0 for v in down["rows"].values()) and down["T"] == 0

def test_wrong_direction():
    sc = scored(own_p_20(s4="legT1"))
    assert sc["rows"]["s4"] == 0 and not sc["pass"]["s4"]

def test_row8_rule_and_builder_error():
    assert "s7" not in PANEL.comps["s8"] and len(PANEL.comps["s8"]) == 8
    evs = own_p_20()
    hard = scored({**evs, "s7": evs["s7"] + vec(DNp01=500.0)})   # s7's own run drives DNp01: no effect on row s8
    assert hard["rows"]["s8"] == scored(evs)["rows"]["s8"]
    bad = panel_dict()
    bad["stimuli"][7]["driven"] = IDS["LPLC2"] + IDS["DNp01"]      # row s8 drive touches its own P
    with pytest.raises(ValueError, match="own driven set"):
        fs.Panel(bad)
    bad = panel_dict(pools={**POOLS, "legT1": POOLS["legT1"] + POOLS["legT3"][:1]})
    with pytest.raises(ValueError, match="overlap"):
        fs.Panel(bad)

def test_ties_each_contribute_half():
    own = fs.Resp(16.0, 4.0)                                    # u = 0.6
    comps = [fs.Resp(16.0, 4.0), fs.Resp(8.0, 2.0), fs.Resp(4.0, 6.0)]   # 0.6, 0.6, -0.2
    assert fs.row_cont(own, comps) == approx((0.5 + 0.5 + (1 + 0.6) / 2) / 3)
    assert fs.row_rank(own, comps) == Fraction(1 + 1 + 2, 6)

def test_p_value_and_holm():
    others = [0.1] * 199
    assert fs.p_value(0.7, others) == (0, Fraction(1, 200))
    for d in (1, 2, 5):
        assert fs.p_value(0.7, [0.7] * d + others[d:]) == (d, Fraction(1 + d, 200))
    p = {f"m{i}": Fraction(50, 200) for i in range(8)}
    p["m0"] = Fraction(1, 200)
    h = fs.holm(p)
    assert h["m0"][1] and not any(h[f"m{i}"][1] for i in range(1, 8)) and h["m0"][0] == Fraction(8, 200)
    ex = dict(zip(range(8), [Fraction(1, 200)] * 3 + [Fraction(2, 200)] * 5))   # the amendment's 8-value example
    assert all(rej for _, rej in fs.holm(ex).values())
    none = {i: Fraction(2 + i, 200) for i in range(8)}                      # no method with C = 0
    assert not any(rej for _, rej in fs.holm(none).values())

def test_seed_symmetry():
    evs = own_p_20()
    t = table(evs, seeds=fs.BAND_SEEDS)
    junk = table(rank_one([8] * 10), seeds=fs.BAND_SEEDS[3:])
    t.update(junk)                                              # 17 extra seeds with a different pattern
    assert fs.score_graph(PANEL, t)["T"] == scored(evs)["T"]
    del t[("s4", 1102, 1.0)]
    with pytest.raises(ValueError, match="missing record: stimulus s4, seed 1102"):
        fs.score_graph(PANEL, t)

# ---------------------------------------------------------------- robustness rules
@pytest.mark.parametrize("null_as_none", [False, True])
def test_null_own_pool_fails_and_masked_comparator_raises(null_as_none):
    t = table(own_p_20(), null_as_none=null_as_none)
    t[("s9", 1101, 1.0)]["pools"]["MN9"] = None                 # own P missing in one seed -> row fails
    sc = fs.score_graph(PANEL, t)
    assert sc["rows"]["s9"] == 0 and not sc["pass"]["s9"]
    t = table(own_p_20(), null_as_none=null_as_none)
    t[("s1", 1101, 1.0)]["pools"]["escMN"]["n"] = 1             # a comparator run with part of row s7's P masked
    with pytest.raises(ValueError, match="comparator s1"):
        fs.score_graph(PANEL, t)

def test_steer_cont_branches():
    one, two = fs.Resp(10.0, 0.0), fs.Resp(6.0, 2.0)            # u = 1 and 0.5
    fail = fs.Resp(0.5, 0.0)
    assert fs.steer_cont([fail, fail]) == 0
    assert fs.steer_cont([one, fail]) == 0.5
    assert fs.steer_cont([one, two]) == approx(0.5 + 1.5 / 4)

# ---------------------------------------------------------------- E3 share
def test_e3_share_and_zero_denominator():
    evs = {j: np.zeros(N) for j in SIDS}
    for j in ("s1", "s2", "s3", "s4"):
        evs[j] = vec(**{a: 10.0 for a in LEG}, cordIN=5.0, brainIN=5.0, DNg100=100.0, DNg97=100.0, DNp09=100.0,
                     MDN=100.0, wingOther=-2.0)
    out = fs.e3_share(PANEL, table(evs))
    # U: 8 leg x 10 + 4 cord x 5 = 100; E adds 4 brain x 5 = 20 (drivers of s1-s4 are not in E)
    assert out["share"] == approx(100 / 120) and out["zero_denominator"] == []
    assert out["suppression_U"] == approx(0) and out["suppression_outside_U"] == approx(20.0)
    silent = fs.e3_share(PANEL, table({j: np.zeros(N) for j in SIDS}))
    assert silent["share"] == 0 and silent["zero_denominator"] == ["s1", "s2", "s3", "s4"]

# ---------------------------------------------------------------- files, store, summary
def _write(path, recs, torn=False):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        if torn:
            f.write('{"method": "native", "stim"')

def test_store_reads_gz_skips_torn_lines_and_rejects_conflicts(tmp_path):
    t = table(own_p_20())
    _write(tmp_path / "a.ndjson.gz", list(t.values())[:15], torn=True)
    _write(tmp_path / "b.ndjson", list(t.values())[10:] + [{**t[("s1", 1101, 1.0)], "wall_ms": 5}])
    st = fs.Store(PANEL).load(tmp_path)
    assert st.bad == 1 and len(st.e1[("native", 0)]) == 30
    assert fs.score_graph(PANEL, st.e1[("native", 0)])["T"] == scored(own_p_20())["T"]
    clash = {**t[("s1", 1101, 1.0)], "n_pos": 99}
    with pytest.raises(ValueError, match="conflicting"):
        st.add(clash)
    long = {**t[("s1", 1101, 1.0)], "exp": "E3", "windows_ms": {"rest": [100, 500], "drive": [500, 2500]}}
    st.add(long)                                                # an E3 long run goes to the other table
    assert len(st.e3[("native", 0)]) == 1

def test_build_summary_end_to_end(tmp_path):
    st = fs.Store(PANEL)
    for r in table(own_p_20(), seeds=fs.BAND_SEEDS).values():
        st.add(r)
    for m in fs.CONFIRMATORY:
        for i in range(3):
            for r in table(rank_one([8] * 10), method=m, index=i).values():
                st.add(r)
    for s, m, esc in [(s, "native", 1) for s in fs.BAND_SEEDS] + [(s, "global", 0) for s in fs.SEEDS]:
        lm = [{"at_ms": t, "escaped": bool(esc), "gf_max": 100.0, "lplc2": {"pre": None, "loom": 50.0}} for t in (2000, 5000)]
        st.add({"exp": "E2", "method": m, "index": 0, "gain": 1, "seed": s, "n_looms": 2, "escapes": 2 * esc,
                "looms": lm, "false_alarms": 0})
    s = fs.build_summary(PANEL, st, {}, {"plan_sha256": "x"}, B=3)
    assert s["E2"]["native"]["escapes"] == 6 and s["E2"]["native"]["of"] == 6 and len(s["E2"]["native_band"]) == 20
    assert s["E2"]["native"]["lplc2"] == {"pre": None, "loom": 50.0}
    assert s["E1"]["methods"]["global"]["e2"][0]["escapes"] == 0
    meth = s["E1"]["methods"]
    assert all(meth[m]["exceed"] == 0 and meth[m]["p"] == 0.25 for m in fs.CONFIRMATORY)
    assert not any(meth[m]["rejected"] for m in fs.CONFIRMATORY) and meth["global"]["p_holm"] == 1.0
    assert s["E1"]["native"]["band20"]["n_subsets"] == 1140
    assert s["E1"]["descriptive"]["binary"]["n_missing"] == 1
    json.loads(fs.dump(s))
    del st.e1[("typepair", 2)]
    s = fs.build_summary(PANEL, st, {}, {}, B=3)
    assert s["E1"]["methods"]["typepair"]["missing"] == [2] and s["E1"]["methods"]["global"]["p"] is None
    reg = json.loads(fs.dump(fs.build_regions(st)))
    nat, glob = reg["E1"]["s1"]["native"], reg["E1"]["s1"]["global"]
    assert set(reg["E1"]) == set(SIDS) and len(nat["area"]["mean"]) == len(GROUPS) and glob["area"]["n"] == 3
    assert nat["area"]["mean"][0] == approx(20.0) and nat["timecourse"]["mean"][0] == approx([20.0, 20.0])
    assert nat["area"]["mean"][1] == approx(0.0) and len(nat["legpool"]["lo"]) == 6

def test_check_file(tmp_path):
    good = list(table(own_p_20()).values())
    _write(tmp_path / "g.ndjson", good)
    chk = _load("fullbrain_check", "hpc/fullbrain/check_records.py")
    assert chk.check_file(tmp_path / "g.ndjson", PANEL) == []
    bad = [{k: v for k, v in good[0].items() if k != "pos_excess"}]
    _write(tmp_path / "b.ndjson", bad)
    assert "pos_excess" in chk.check_file(tmp_path / "b.ndjson", PANEL)[0]

def test_map_encoding_roundtrip():
    x = np.array([np.nan, 0.0, 0.3, -0.3, 5.0, -40.0, 199.0, 1e4])
    c = fs.encode_map(x)
    assert c[0] == 0 and c[1] == 128 and c[-1] == 255 and c.dtype == np.uint8
    s = (c.astype(float) - 128) / 127                         # the decoding the page uses (summary.protocol.maps)
    y = np.where(c == 0, np.nan, np.sign(s) * np.expm1(np.abs(s) * np.log1p(fs.MAP_XMAX)))
    assert np.isnan(y[0]) and y[1] == 0
    np.testing.assert_allclose(y[2:7], x[2:7], rtol=0.03, atol=0.03)

def test_hpc_task_tables_match_the_stats_constants():
    tasks = _load("fullbrain_tasks", "hpc/fullbrain/tasks.py")
    assert tuple(tasks.CONFIRMATORY) == fs.CONFIRMATORY and tasks.DESCRIPTIVE == fs.DESCRIPTIVE
    j2 = tasks.table("j2")
    graphs = [g for t in j2 for g in t]
    assert len(graphs) == len(set(graphs)) == 8 * 199 + sum(fs.DESCRIPTIVE.values())
    assert all(len(t) <= 8 and len({m for m, _, _ in t}) == 1 for t in j2)
    j3 = {(m, i) for t in tasks.table("j3") for m, i, _ in t}
    assert len(j3) == 1 + 8 * 19 + sum(fs.DESCRIPTIVE.values())
    j4 = [g for t in tasks.table("j4") for g in t]
    band = sorted(s for m, i, seeds in j4 if m == "native" for s in seeds.split(","))
    assert band == sorted(str(s) for s in fs.BAND_SEEDS)
    assert [m for t in tasks.table("j5") for m, _, _ in t] == list(fs.MAP_CONDS)

# ---------------------------------------------------------------- descriptive completeness (Codex finding 4)
def _loom(st, m, i, seeds):
    for sd in seeds:
        st.add({"exp": "E2", "method": m, "index": i, "gain": 1, "seed": sd, "n_looms": 2, "escapes": 1,
                "looms": [{"gf_max": 1.0}, {"gf_max": 3.0}], "false_alarms": 0})

def _e3(st, m, i, seeds):
    for sd in seeds:
        st.add({**rec("s1", own_p_20()["s1"], seed=sd, method=m, index=i), "stim": "e3_s1", "exp": "E3",
                "windows_ms": {"rest": [100, 500], "drive": [500, 2500]}})

def _complete_e1(st, B=3):
    for r in table(own_p_20()).values():
        st.add(r)
    for m in fs.CONFIRMATORY:
        for i in range(B):
            for r in table(rank_one([8] * 10), method=m, index=i).values():
                st.add(r)

def test_partial_descriptive_graphs_are_excluded_and_listed():
    st = fs.Store(PANEL)
    _complete_e1(st)
    _loom(st, "native", 0, fs.BAND_SEEDS), _loom(st, "global", 0, [1101]), _loom(st, "global", 1, fs.SEEDS)
    _e3(st, "native", 0, fs.SEEDS), _e3(st, "global", 0, fs.SEEDS), _e3(st, "global", 1, [1101, 1102])
    s = fs.build_summary(PANEL, st, {}, {}, B=3)
    cov = s["descriptive_coverage"]
    assert s["descriptive_incomplete"] and s["E1"]["methods"]["global"]["p"] == 0.25      # E1 unchanged
    assert cov["E2"]["expected_graphs"] == len(fs.desc_graphs()) == 1 + 8 * 19 + 22
    assert cov["E2"]["missing"]["global.0"] == {"n": 2, "first": [1102, 1103]}
    assert "native.0" not in cov["E2"]["missing"] and "global.1" not in cov["E2"]["missing"]
    assert [x["index"] for x in s["E1"]["methods"]["global"]["e2"]] == [1]                # partial graph not pooled
    assert cov["E3"]["missing"]["global.1"] == {"n": 1, "first": [("e3_s1", 1103)]}
    assert "global.0" not in cov["E3"]["missing"] and cov["gain_grid"]["missing"]["native.0"]["n"] == 60
    reg = fs.build_regions(st)["E3"]["e3_s1@100Hz/2000ms"]
    assert reg["global"]["excluded_partial"] == [1] and reg["global"]["area"]["n"] == 1 and reg["native"]["area"]

def test_stats_exit_status_flags_descriptive_gaps(tmp_path, monkeypatch):
    st = fs.Store(PANEL)
    _complete_e1(st)
    recs = [r for tabs in (st.e1,) for t in tabs.values() for r in t.values()]
    _write(tmp_path / "r.ndjson", recs)
    (tmp_path / "panel.json").write_text(json.dumps(panel_dict()))
    monkeypatch.setattr(fs, "build_summary", functools.partial(fs.build_summary, B=3))
    (tmp_path / "legacy.json").write_text(json.dumps(LEGACY))
    args = ["--panel", str(tmp_path / "panel.json"), "--results", str(tmp_path), "--out", str(tmp_path / "page"),
            "--legacy", str(tmp_path / "legacy.json")]
    assert fs.main(args) == 3                                    # E1 complete, E2/E3/gain grid absent
    out = json.loads((tmp_path / "page/summary.json").read_text())
    assert out["descriptive_incomplete"] is True and out["legacy_collisions"] == fs.legacy_counts(tmp_path / "legacy.json")

LEGACY = {"inputs": {"edges": 1000}, "draws": {
    "rewire": {"seed": 11, "sweeps": 8, "edges_rewired": 400, "inert_collisions": 4, "duplicates_w3": 4, "moves": {}},
    "rewirerecip": {"seed": 11, "sweeps": 8, "edges_rewired": 200, "inert_collisions": 1, "duplicates_w3": 1}}}

def test_legacy_collision_counts(tmp_path):
    (tmp_path / "l.json").write_text(json.dumps(LEGACY))
    out = fs.legacy_counts(tmp_path / "l.json")
    assert out["edges_w3"] == 1000 and set(out["draws"]) == {"rewire", "rewirerecip"}
    assert out["draws"]["rewire"] == {"seed": 11, "sweeps": 8, "edges_rewired": 400, "inert_collisions": 4,
                                      "duplicates_w3": 4, "inert_per_rewired_edge": 0.01}
    assert out["draws"]["rewirerecip"]["inert_per_rewired_edge"] == 0.005

# ---------------------------------------------------------------- job scripts on a mock root (Codex findings 2, 3)
def _find_shell():
    b = os.environ.get("FB_TEST_BASH") or shutil.which("bash")
    try:
        env = {**os.environ, "PATH": f"{Path(b).parent}{os.pathsep}{os.environ['PATH']}"}
        probe = "((BASH_VERSINFO[0] >= 4)) && date -Is >/dev/null && sha256sum /dev/null >/dev/null"
        return b if subprocess.run([b, "-c", probe], env=env, capture_output=True).returncode == 0 else None
    except (OSError, TypeError):
        return None

SHELL = _find_shell()
needs_shell = pytest.mark.skipif(SHELL is None, reason="needs bash >= 4 and GNU coreutils (the cluster has both); "
                                                       "set FB_TEST_BASH elsewhere")

@pytest.fixture
def mock_root(tmp_path):
    root = _load("fullbrain_dryrun", "hpc/fullbrain/dryrun/make_root.py").make_root(tmp_path / "root")
    env = {**os.environ, "FB_ROOT": str(root), "PATH": f"{Path(SHELL).parent}{os.pathsep}{os.environ['PATH']}"}

    def run(script=None, task=None, snippet=None):
        cmd = [SHELL, str(root / "repo/hpc/fullbrain" / script)] if script else \
              [SHELL, "-c", f'set -euo pipefail; source "{root}/repo/hpc/fullbrain/common.sh"; {snippet}']
        e = {**env, "SLURM_ARRAY_TASK_ID": str(task)} if task is not None else env
        return subprocess.run(cmd, env=e, cwd=root / "repo", capture_output=True, text=True)
    return root, run

@needs_shell
def test_j1_band_task_runs_only_the_17_band_seeds(mock_root):
    root, run = mock_root
    p = run("j1_hubs.sbatch", task=7)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    read = lambda f: [json.loads(x) for x in open(root / "results/e1/native" / f)]
    band, main = read("native.0.band.ndjson"), read("native.0.g1.ndjson")
    assert len(band) == 170 and sorted({r["seed"] for r in band}) == list(range(1104, 1121))
    assert len(main) == 30 and sorted({r["seed"] for r in main}) == [1101, 1102, 1103]

@needs_shell
def test_ensure_draws_verifies_existing_draws_every_time(mock_root):
    root, run = mock_root
    ensure = lambda: run(snippet="ensure_draws global 1 2")
    assert ensure().returncode == 0 and (root / "done/sha/global.1").exists()     # generated and pinned
    arr, side = root / "draws/global.1.u16", root / "draws/global.1.json"
    good, meta = arr.read_bytes(), json.loads(side.read_text())
    arr.write_bytes(bytes(len(good)))                    # same length, new content; the draw "exists" (early path)
    p = ensure()
    assert p.returncode != 0 and "its sidecar records" in p.stdout
    side.write_text(json.dumps({**meta, "file_sha256": __import__("hashlib").sha256(bytes(len(good))).hexdigest()}))
    p = ensure()                                         # array and sidecar changed together: the pin catches it
    assert p.returncode != 0 and "the pin records" in p.stdout
    arr.write_bytes(good), side.write_text(json.dumps(meta))
    assert ensure().returncode == 0
