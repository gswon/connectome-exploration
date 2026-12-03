"""scripts/16_export_methods.py: toy constants, schema of the built document, and that a wrong claim aborts.

Tiny budgets only (draws, diagnostics, coverage); the gates exercised here are the deterministic ones.
"""
import copy
import importlib.util
import json

import numpy as np
import pytest

from mcns_nulls.graph import PROJECT

_spec = importlib.util.spec_from_file_location("export16", PROJECT / "scripts/16_export_methods.py")
export16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export16)

TINY = dict(n_draws=12, trace_cap=2000, diag_runs=40, coverage_steps=300, log=lambda *a: None)


@pytest.fixture(scope="module")
def doc():
    return export16.build(**TINY)


def test_toy_constants():
    t = export16.build_toy()
    assert len(t.w) == 52 and int(t.live.sum()) == 45 and int((~t.live).sum()) == 7 and t.n == 16
    assert int(t.autapse.sum()) == 1 and t.names[t.src[t.autapse][0]] == "D2L"
    e = np.flatnonzero((t.src == t.idx["A1L"]) & (t.dst == t.idx["B1R"]))
    assert len(e) == 1 and t.w[e[0]] == 4                                 # plan v2 inert edge
    assert list(t.src) == sorted(t.src) and len(set(zip(t.src, t.dst))) == 52   # (src, dst) sort, no multi-edges
    oracle = export16.motif_oracle(t, t.dst, t.live)
    assert oracle["mutual_dyads"] == oracle["mutual_dyads_distinct"] == 9
    assert oracle["ff_triangles"] == 69 and oracle["ff_triangles_distinct"] == 66   # the autapse adds 3
    facts = export16.toy_facts(t, export16.Runner(t))
    assert facts["strata_mixing_types"] and facts["subthreshold_on_cycle"]   # type pairs and 3-5 edges can move
    runner = export16.Runner(t)
    assert np.isfinite(runner.sigma) and runner.sigma > 0 and runner.pairs > 0
    assert runner.sigma_default[1] == 0                                   # default min_syn=50 finds nothing


def test_build_passes_schema(doc):
    probs, size = export16.validate_schema(doc)
    assert probs == [] and size < export16.SIZE_LIMIT
    json.dumps(doc, allow_nan=False)
    assert [m["id"] for m in doc["methods"]] == export16.METHOD_IDS
    assert len(doc["toy"]["edges"]) == 52
    inv = [x["id"] for x in doc["invariants"]]
    for m in doc["methods"]:
        assert [c["inv"] for c in m["checks"]] == inv
        for c in m["checks"]:
            if c["claim"] == "exact":
                assert c["passed"] == c["total"], (m["id"], c["inv"])
        if m["kind"] == "chain":
            tr = m["trace"]
            assert tr["accepted"] >= 6 and tr["rejected"] >= 6 and tr["n_proposals"] == len(tr["steps"])
            assert m["rejections"] and all(r["stage"] in ("excluded", "rejected") for r in m["rejections"])


def test_traces_replay(doc):
    t = export16.build_toy()
    runner = export16.Runner(t)
    for m in doc["methods"]:
        if m["trace"]:
            assert export16.replay_trace(t, runner, m["id"], m["trace"]) == [], m["id"]


def test_wrong_exact_claim_aborts():
    claims = copy.deepcopy(export16.CLAIMS)
    claims["histogram"]["exact"] += " in_strength_raw"      # histogram changes neuron strengths
    with pytest.raises(export16.CheckError, match="histogram/in_strength_raw"):
        export16.build(**{**TINY, "claims": claims})


def test_mcmc_move_check_rejects_a_broken_move():
    t = export16.build_toy()
    runner = export16.Runner(t)
    strat, lower = runner.chain_strata("strength6")
    e = np.flatnonzero(strat >= 0)[:2]
    post = t.w.copy()
    post[e[0]] += 1
    post[e[1]] -= 1                                           # two edges only: not an alternating cycle
    rec, probs = export16.mcmc_move(t, t.w, post, strat, lower)
    assert probs


def test_unconstrained_quantities_are_demonstrated(doc):
    by = {m["id"]: {c["inv"]: c for c in m["checks"]} for m in doc["methods"]}
    for mid in ("strength", "strength6", "motif", "rewire", "rewirerecip"):
        assert by[mid]["typepair_total"]["demonstrated"], mid
    assert by["strength"]["subthreshold_fixed"]["demonstrated"]
    assert by["typepair"]["typepair_total"]["changed"] == 0
