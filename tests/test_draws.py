"""Draw generator (fullbrain-plan-v2 §5, §7 row A) on toy graphs: exact one-proposal symmetry of
rewire2 / rewirerecip2 and of the strength kernel, two calls through a hub, candidate-mask
invariance, zero duplicates over w >= 3, seeding, the 17 CLI on a fake browser dataset, and the
untouched default path of rewire_reciprocity."""
import copy
import hashlib
import importlib.util
import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numba
import numpy as np
import pytest
from numba import njit

from mcns_nulls import draws as D
from mcns_nulls.nulls import K_MAX, DEFAULT_K_PROBS, StrengthSampler, rewire_equal_weight
from mcns_nulls.surrogates import rewire_reciprocity

PROJECT = Path(__file__).resolve().parents[1]
# (src, dst, w): reciprocal dyad 1<->6; effective autapse 3->3; inert 0->7 on the swap target of
# 0->5 / 2->7; inert 8->2, the reverse of 2->8 (must not count as mutual); 5->3, which forbids
# 3->5 in rewirerecip2 (it would close a mutual pair).
TOY = [(0, 5, 10), (0, 7, 4), (1, 6, 10), (2, 7, 10), (3, 3, 10), (3, 8, 10), (5, 3, 7), (6, 1, 10), (8, 2, 4)]


def toy_native(edges=TOY, n=10):
    a = np.array(edges, np.int64)
    z = np.zeros(n, np.int64)
    return D.Native(a[:, 0], a[:, 1], a[:, 2], n, z, z, ["t"] * n, z)


def random_native(n=80, p=0.2, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((n, n)) < p
    a[np.arange(0, n, 9), np.arange(0, n, 9)] = True                 # a few autapses
    src, dst = np.nonzero(a)
    w = rng.integers(3, 40, len(src))
    w = np.where(w >= 6, (w // 10) * 10 + 6, w)                       # coarse weights; inert 3..5 kept
    return D.Native(src, dst, w, n, rng.integers(0, 2, n), rng.integers(0, 2, n),
                    [f"T{i // 8}" for i in range(n)], np.arange(n) % 2 + 1)


# ------------------------------------------------------------------ exact rewire kernels
def _restricted(kernel, e1, e2):
    """Same wrapper, same library call, but only the pair (e1, e2) can be proposed; every other edge
    keeps its place in the collision and reciprocity structures."""
    iso = copy.copy(kernel)
    iso.proposals = 1
    if isinstance(kernel, D.RewireKernel):
        iso.stratum = np.full(len(kernel.stratum), -1, np.int64)
        iso.stratum[[e1, e2]] = 0
    else:
        iso.group = np.arange(1, len(kernel.group) + 1, dtype=np.int64)
        iso.group[[e1, e2]] = 0
    return iso


def _move(kernel, x, e1, e2):
    """State after the library applies the swap (e1, e2) at x, or x if it rejects it. The pair is
    drawn with probability 1/2 (rewire2) or 1/m (rewirerecip2, m = 4 candidates on TOY) per seed."""
    iso = _restricted(kernel, e1, e2)
    for seed in range(150):
        y = iso.step(x, seed)[0]
        if not np.array_equal(y, x):
            return y
    return x


def _proposals(kernel, x):
    """Ordered pairs e1 != e2 and their one-proposal probability at state x, from the kernel's
    proposal rule: e1 uniform over the proposable edges, e2 uniform over e1's (group, weight) class."""
    nat = kernel.nat
    if isinstance(kernel, D.RewireKernel):
        pool, grp = np.flatnonzero(kernel.stratum >= 0), kernel.stratum * (nat.w.max() + 1) + nat.w
    else:
        pool = np.flatnonzero(D.recip_candidates(nat.src, x, kernel.live, nat.n))
        grp = kernel.group * (nat.w.max() + 1) + nat.w
    for e1 in pool:
        same = pool[grp[pool] == grp[e1]]
        for e2 in same[same != e1]:
            yield int(e1), int(e2), Fraction(1, len(pool) * len(same))


def exact_matrix(kernel, start):
    """Exact one-proposal transition matrix (Fractions) over the states reachable from `start`."""
    states, idx, rows = [np.asarray(start)], {tuple(start.tolist()): 0}, []
    while len(rows) < len(states):
        x, row, done = states[len(rows)], defaultdict(Fraction), {}
        for e1, e2, p in _proposals(kernel, x):
            key = (min(e1, e2), max(e1, e2))
            if key not in done:
                done[key] = _move(kernel, x, e1, e2)
            t = tuple(done[key].tolist())
            if t not in idx:
                idx[t] = len(states)
                states.append(done[key])
            row[idx[t]] += p
        row[len(rows)] += 1 - sum(row.values())
        rows.append(row)
    return [[r.get(j, Fraction(0)) for j in range(len(states))] for r in rows], states


def matpow(P, k):
    out = P
    for _ in range(k - 1):
        out = [[sum(a * b for a, b in zip(r, c)) for c in zip(*P)] for r in out]
    return out


def chi2(counts, probs, total):
    """Pearson statistic with cells of expected count < 5 pooled; returns (stat, df)."""
    stat, pool_o, pool_e, df = 0.0, 0, 0.0, -1
    for key, p in probs.items():
        e, o = float(p) * total, counts.get(key, 0)
        if e < 5:
            pool_o, pool_e = pool_o + o, pool_e + e
        else:
            stat, df = stat + (o - e) ** 2 / e, df + 1
    if pool_e > 0:
        stat, df = stat + (pool_o - pool_e) ** 2 / pool_e, df + 1
    return stat, max(df, 1)


def chi2_ok(stat, df):
    return stat < df + 6 * np.sqrt(2 * df) + 10          # far tail; seeds are fixed, so this is deterministic


class Blacklisted(D.RewireKernel):
    """The rejected design (Codex finding 4): native pairs stay occupied in every call."""
    def __init__(self, nat, sweeps, proposals=None):
        super().__init__(nat, sweeps, proposals)
        self.phantom = np.flatnonzero(self.stratum >= 0)

    def step(self, d, seed):
        nat, ph = self.nat, self.phantom
        y, s = rewire_equal_weight(np.r_[nat.src, nat.src[ph]], np.r_[d, nat.dst[ph]], np.r_[nat.w, nat.w[ph]],
                                   np.r_[self.stratum, np.full(len(ph), -1)], self.proposals, seed)
        return y[:len(d)], s


@pytest.mark.parametrize("method,n_states", [("rewire2", 64), ("rewirerecip2", 3)])
def test_exact_one_proposal_matrix_is_symmetric(method, n_states):
    nat = toy_native()
    kernel = D.make_kernel(method, nat, proposals=1)
    P, states = exact_matrix(kernel, D.native_state(kernel, nat))
    S = len(states)
    assert S == n_states
    assert all(sum(r) == 1 for r in P)
    assert all(P[i][j] == P[j][i] for i in range(S) for j in range(S))
    for x in states:                                    # (a) every reachable state is simple over w >= 3
        assert D.duplicates(nat.src, x, nat.n) == 0 and not ((nat.src == x) & ~nat.autapse).any()
        assert (x[~kernel.nat.live | nat.autapse] == nat.dst[~nat.live | nat.autapse]).all()
    if method == "rewirerecip2":                        # (d) at every reachable state
        assert all(np.array_equal(D.recip_candidates(nat.src, x, kernel.live, nat.n), nat.recip_cand) for x in states)
        assert any(((nat.src == 2) & (x == 8)).any() for x in states)       # inert reverse 8->2 does not block 2->8
    # the real wrapper's one-proposal frequencies agree with the exact rows
    idx = {tuple(s.tolist()): i for i, s in enumerate(states)}
    for i in range(min(S, 4)):
        c = Counter(idx[tuple(kernel.step(states[i], s)[0].tolist())] for s in range(4000))
        assert chi2_ok(*chi2(c, {j: p for j, p in enumerate(P[i]) if p}, 4000))


@pytest.mark.parametrize("method", ["rewire2", "rewirerecip2"])
def test_two_calls_through_a_hub(method):
    """(c) P(a->h) P(h->b) = P(b->h) P(h->a) for 2-proposal legs, and the real hub call followed by a
    spoke call fed the hub's output has the law M[native, h] M[h, b]."""
    nat, L, N = toy_native(), 2, 20000
    P, states = exact_matrix(D.make_kernel(method, nat, proposals=1), nat.dst)
    M, S = matpow(P, L), len(states)
    assert all(M[a][h] * M[h][b] == M[b][h] * M[h][a] for a, h, b in itertools.product(range(S), repeat=3))
    kernel, idx = D.make_kernel(method, nat, proposals=L), {tuple(s.tolist()): i for i, s in enumerate(states)}
    c = Counter()
    for s in range(N):
        h = kernel.step(nat.dst, s)[0]
        c[(idx[tuple(h.tolist())], idx[tuple(kernel.step(h, 10 ** 6 + s)[0].tolist())])] += 1
    probs = {(h, b): M[0][h] * M[h][b] for h in range(S) for b in range(S) if M[0][h] * M[h][b]}
    assert set(c) <= set(probs) and chi2_ok(*chi2(c, probs, N))


def test_static_native_blacklist_is_detected():
    """The symmetry check above catches the rejected design: from a hub, the move back is illegal."""
    nat = toy_native()
    P, states = exact_matrix(Blacklisted(nat, 8, proposals=1), nat.dst)
    assert any(P[0][j] > 0 and P[j][0] == 0 for j in range(len(states)))


@pytest.mark.parametrize("method", ["rewire2", "rewirerecip2"])
def test_zero_duplicates_over_w3_after_any_number_of_steps(method):
    nat = random_native()
    for steps, seed in itertools.product([1, 10, 100, 1000, 20000], [1, 2]):
        kernel = D.make_kernel(method, nat, proposals=steps)
        h = kernel.step(nat.dst, seed)[0]
        for x in (h, kernel.step(h, seed + 100)[0]):
            inv, bad = D.check_draw(method, nat, nat.w, x)
            assert not bad and inv["duplicates_w3"] == 0 and inv["autapses_new"] == 0, (steps, bad)
    assert inv["edges_changed"] > 0
    legacy = {k: r for k, (_, r) in D.legacy_rewires(nat, seed=11, sweeps=8).items()}
    assert all(r["duplicates_w3"] == r["inert_collisions"] > 0 for r in legacy.values())   # the toy exercises the bug


def test_rewirerecip2_candidate_mask_fixed_at_every_hub():
    nat = random_native(seed=3)
    kernel = D.make_kernel("rewirerecip2", nat, proposals=3000)
    assert nat.recip_cand.sum() < (nat.live & ~nat.autapse).sum()        # reciprocal edges exist and are excluded
    for s in range(30):
        h, st = kernel.step(nat.dst, s)
        b = kernel.step(h, 1000 + s)[0]
        assert st["swapped"] > 0
        for x in (h, b):
            assert np.array_equal(D.recip_candidates(nat.src, x, kernel.live, nat.n), nat.recip_cand)
            assert not ((x != nat.dst) & ~nat.recip_cand).any()
    _, st = rewire_reciprocity(nat.src, nat.dst, nat.w, nat.super_st, np.zeros(len(nat.w), bool), nat.n, 5, 1, True)
    assert st.tolist() == [5, 0, 0, 0]                                     # zero-candidate guard


# ------------------------------------------------------------------ strength kernel, 2 x 2 table
def strength_row(s, w, probs):
    """Exact one-proposal law of nulls._run from state w: its decision tree enumerated on the
    sampler's own index arrays (uniform target)."""
    row, E = defaultdict(Fraction), len(w)

    def seg(o, e):                                       # the segment holding edge e (as nulls._pick sees it)
        order, pos, sid, ptr = o
        k = sid[pos[e]]
        return order[ptr[k]:ptr[k + 1]]

    def walk(k, cur, plus, minus, srcs, dsts, p):
        if len(plus) == k:
            close = [e for e in seg(s.out, plus[0]) if s.dst[e] == dsts[-1]]
            if not close:
                row[tuple(w)] += p
                return
            mi = minus + close[:1]
            lo, hi = max(s.lower - w[e] for e in plus), min(w[e] - s.lower for e in mi)
            for d in range(lo, hi + 1):
                y = w.copy()
                y[plus] += d
                y[mi] -= d
                row[tuple(y)] += p / (hi - lo + 1)
            return
        ins = seg(s.inn, cur)
        for eb in ins:
            if s.src[eb] in srcs:
                row[tuple(w)] += p / len(ins)
                continue
            outs = seg(s.out, eb)
            for ef in outs:
                q = p / len(ins) / len(outs)
                if s.dst[ef] in dsts:
                    row[tuple(w)] += q
                else:
                    walk(k, ef, plus + [ef], minus + [eb], srcs + [s.src[eb]], dsts + [s.dst[ef]], q)

    for e1 in range(E):
        if s.stratum[e1] < 0:
            row[tuple(w)] += Fraction(1, E)
            continue
        for k, pk in probs.items():
            walk(k, e1, [e1], [], [s.src[e1]], [s.dst[e1]], Fraction(1, E) * pk)
    return row


def test_strength_kernel_exactly_symmetric_on_2x2_table():
    src, dst = np.array([0, 0, 1, 1]), np.array([2, 3, 2, 3])
    s = StrengthSampler(src, dst, np.zeros(4, np.int64), 1)
    raw = np.zeros(K_MAX + 1)
    for k, v in DEFAULT_K_PROBS.items():
        raw[k] = v
    cum = np.cumsum(raw / raw.sum())                     # the k law exactly as StrengthSampler.run builds it
    probs = {k: Fraction(cum[k]) - Fraction(cum[k - 1]) for k in DEFAULT_K_PROBS}
    states = [np.array([a, 6 - a, 6 - a, a], np.int64) for a in range(1, 6)]
    rows = [strength_row(s, x, probs) for x in states]
    key = [tuple(x) for x in states]
    assert all(set(r) <= set(key) and sum(r.values()) == 1 for r in rows)
    P = [[r.get(k, Fraction(0)) for k in key] for r in rows]
    assert all(P[i][j] == P[j][i] and P[i][j] > 0 for i in range(5) for j in range(5))
    for i, x in enumerate(states):                       # the real kernel matches the enumerated rows
        c = Counter(key.index(tuple(s.run(x, 1, seed)[0].tolist())) for seed in range(3000))
        assert chi2_ok(*chi2(c, dict(enumerate(P[i])), 3000))


# ------------------------------------------------------------------ seeds and the hub scheme
def test_seed_streams_are_fixed_and_distinct():
    assert D.METHOD_IDS == {"global": 1, "histogram": 2, "strength": 3, "strength6": 4, "motif": 5, "typepair": 6,
                            "rewire2": 7, "rewirerecip2": 8, "variability": 9, "binary": 10, "typemean": 11,
                            "ablate_lplc2gf": 12}
    assert D.seed_entropy(7, "rewire2", D.HUB, 0) == [7, 7, 0, 0]
    assert D.kernel_seed(7, "rewire2", D.SPOKE, 3) == int(np.random.SeedSequence([7, 7, 1, 3]).generate_state(1, np.uint32)[0])
    seeds = {D.kernel_seed(D.DEFAULT_BASE, m, r, i) for m in D.METHOD_IDS for r in (D.HUB, D.SPOKE) for i in range(5)}
    assert len(seeds) == len(D.METHOD_IDS) * 10
    for m, (_, _, b) in D.METHODS.items():                 # no two legs of one method share a 32-bit seed
        legs = [D.kernel_seed(D.DEFAULT_BASE, m, D.HUB, 0)] + [D.kernel_seed(D.DEFAULT_BASE, m, D.SPOKE, i) for i in range(b)]
        assert len(set(legs)) == b + 1


@pytest.mark.parametrize("method", ["strength6", "motif", "typepair", "strength", "rewire2", "rewirerecip2"])
def test_besag_clifford_equals_one_leg_at_a_time(method):
    nat = random_native(seed=5)
    kernel = D.make_kernel(method, nat, proposals=3000)
    h, ss = D.hub_and_spokes(kernel, nat, method, 5, 3)
    assert np.array_equal(h, D.hub(kernel, nat, method, 5)[0])
    for i, x in enumerate(ss):
        assert np.array_equal(x, D.spoke(kernel, h, method, 5, i)[0])
        w2, d2 = (nat.w, x) if method in D.TOPOLOGY else (x, nat.dst)
        inv, bad = D.check_draw(method, nat, w2, d2, h)
        assert not bad and inv["edges_changed"] > 0, bad
    assert not np.array_equal(ss[0], ss[1]) and not np.array_equal(ss[0], h)


# ------------------------------------------------------------------ the 17 CLI on a fake browser dataset
def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"), PROJECT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory):
    """A 60-neuron graph_w3.bin / neurons.bin / meta.json with left/right homologues, LPLC2/LC4 -> DNp01."""
    root, rng, n = tmp_path_factory.mktemp("data"), np.random.default_rng(1), 60
    types = [f"T{(i % 50) // 2}" for i in range(50)] + ["LPLC2"] * 4 + ["LC4"] * 4 + ["DNp01"] * 2
    side = np.array([1, 2] * 30, np.uint8)
    a = rng.random((n, n)) < 0.3
    a[np.arange(0, n, 7), np.arange(0, n, 7)] = True
    a[50:58, 58:60] = True
    src, dst = np.nonzero(a)                                             # sorted by (pre, post)
    w = rng.integers(3, 90, len(src)).astype(np.uint16)
    w[(src >= 50) & (src < 58) & (dst >= 58)] = rng.integers(3, 30, 16)
    indptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n))].astype(np.uint32)
    (root / "graph_w3.bin").write_bytes(np.array([n, len(src)], np.uint32).tobytes() + indptr.tobytes()
                                        + dst.astype(np.int32).tobytes() + w.tobytes())
    nt, sc = rng.integers(0, 8, n).astype(np.uint8), rng.integers(0, 3, n).astype(np.uint8)
    (root / "neurons.bin").write_bytes(bytes(8 + n * 30) + nt.tobytes() + sc.tobytes() + side.tobytes() + bytes(n))
    meta = {"N": n, "minWeight": 3, "edges": int(len(src)), "nts": ["unknown", "acetylcholine", "gaba", "glutamate",
            "dopamine", "serotonin", "octopamine", "histamine"], "superclasses": ["a", "b", "c"], "types": types}
    (root / "meta.json").write_text(json.dumps(meta))
    return root


def test_cli_hub_spokes_and_one_shot(fake_data, tmp_path):
    m17 = load_script("17_fullbrain_draws.py")
    run = lambda *a: m17.main([*a, "--data", str(fake_data), "--out", str(tmp_path)])
    nat, _ = m17.read_native(fake_data, PROJECT / "config/default.json")
    for method, (scheme, _, b) in D.METHODS.items():
        if scheme == "hub":
            assert run("--method", method, "--hub-only") == 0
        assert run("--method", method, "--index", "0-1" if b > 1 else "0") == 0
        for i in ([0, 1] if b > 1 else [0]):
            side = json.loads((tmp_path / f"{method}.{i}.json").read_text())
            ext = "dst.u32" if method in D.TOPOLOGY else "u16"
            data = (tmp_path / f"{method}.{i}.{ext}").read_bytes()
            assert side["file"] == f"{method}.{i}.{ext}" and len(data) == len(nat.w) * (4 if ext == "dst.u32" else 2)
            assert side["invariants_ok"] and side["draw"] == side["index"] == i and side["role"] == "spoke"
            assert side["file_sha256"] == hashlib.sha256(data).hexdigest()
            assert side["seed_entropy"] == [D.DEFAULT_BASE, D.METHOD_IDS[method], 1, i]
            if scheme == "hub":
                hub_bytes = (tmp_path / f"{method}.hub.{ext}").read_bytes()
                assert side["hub_sha256"] == hashlib.sha256(hub_bytes).hexdigest()
                assert side["proposals"] == side["kernel"]["proposals"] > 0
    abl = json.loads((tmp_path / "ablate_lplc2gf.0.json").read_text())["invariants"]["ablated"]
    assert abl["edges"] == abl["zero_in_draw"] == 16 and sum(abl["by_pre_type"].values()) == 16
    side = json.loads((tmp_path / "strength6.0.json").read_text())       # deterministic per (hub, seed)
    other = tmp_path / "again"
    assert m17.main(["--method", "strength6", "--index", "0", "--hub-dir", str(tmp_path), "--out", str(other),
                     "--data", str(fake_data)]) == 0
    assert json.loads((other / "strength6.0.json").read_text())["file_sha256"] == side["file_sha256"]
    (other / "strength6.0.json").write_text("{}")                          # incomplete -> regenerated
    assert m17.main(["--method", "strength6", "--index", "0", "--hub-dir", str(tmp_path), "--out", str(other),
                     "--data", str(fake_data), "--skip-existing"]) == 0 and m17.done(other, "strength6.0")
    hub = tmp_path / "strength6.hub.u16"
    hub.write_bytes(hub.read_bytes()[:-2] + b"\x07\x00")
    with pytest.raises(SystemExit, match="file_sha256"):
        run("--method", "strength6", "--index", "2")
    for bad in (["--method", "strength6", "--index", "199"], ["--method", "global", "--hub-only"]):
        with pytest.raises(SystemExit):
            run(*bad)
    assert run("--legacy-collisions") == 0
    rep = json.loads((tmp_path / "legacy_collisions.json").read_text())["draws"]
    assert all(r["duplicates_w3"] == r["inert_collisions"] for r in rep.values())


def test_reader_and_definitions_match_scripts_04_and_09(fake_data):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    m17, e04, e09 = (load_script(x) for x in ("17_fullbrain_draws.py", "04_export_browser_nulls.py",
                                                "09_export_surrogates.py"))
    e04.DATA = e09.DATA = fake_data
    meta, src, dst, w, nt, sc = e04.read_browser_graph()
    nat, _ = m17.read_native(fake_data, PROJECT / "config/default.json")
    assert all(np.array_equal(a, b) for a, b in [(nat.src, src), (nat.dst, dst), (nat.w, w)])
    tcode, side = e09.read_types(meta, nat.n)
    assert np.array_equal(nat.tcode, tcode) and np.array_equal(nat.side, side)
    assert np.array_equal(nat.super_st, e09.strata(nat.sgn, nat.sc[nat.src], nat.sc[nat.dst]))
    w9, _ = e09.mcmc(nat.src, nat.dst, nat.w, nat.live, nat.super_st, 16, 123)
    assert np.array_equal(D.make_kernel("strength6", nat).step(nat.w, 123)[0], w9)


# ------------------------------------------------------------------ (e) legacy rewire_reciprocity untouched
@njit
def _rr_before_plan_v2(src, dst, weight, group, live, n, n_steps, seed):   # verbatim pre-edit body
    np.random.seed(seed)
    d = dst.copy()
    exists = dict()
    for e in range(len(src)):
        if live[e]:
            exists[src[e] * n + d[e]] = 1
    cand = np.empty(len(src), np.int64)
    m = 0
    for e in range(len(src)):
        if live[e] and (d[e] * n + src[e]) not in exists:
            cand[m] = e
            m += 1
    cand = cand[:m]
    key = group[cand] * (weight.max() + 1) + weight[cand]
    srt = np.argsort(key, kind="mergesort")
    order = cand[srt]
    ks = key[srt]
    gid = np.empty(m, np.int64)
    gptr = [0]
    g = 0
    for i in range(m):
        if i > 0 and ks[i] != ks[i - 1]:
            g += 1
            gptr.append(i)
        gid[i] = g
    gptr.append(m)
    stats = np.zeros(3, np.int64)
    for _ in range(n_steps):
        stats[0] += 1
        i1 = np.random.randint(m)
        e1 = order[i1]
        lo, hi = gptr[gid[i1]], gptr[gid[i1] + 1]
        if hi - lo < 2:
            continue
        e2 = order[lo + np.random.randint(hi - lo)]
        a, b, c, dd = src[e1], d[e1], src[e2], d[e2]
        if e1 == e2 or a == c or b == dd or a == dd or c == b:
            continue
        if (b * n + a) in exists or (dd * n + c) in exists:
            stats[1] += 1
            continue
        if (a * n + dd) in exists or (c * n + b) in exists:
            continue
        if (dd * n + a) in exists or (b * n + c) in exists:
            continue
        del exists[a * n + b]
        del exists[c * n + dd]
        exists[a * n + dd] = 1
        exists[c * n + b] = 1
        d[e1] = dd
        d[e2] = b
        stats[2] += 1
    return d, stats


def formula_toy(n=40):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = ((i * 131 + j * 71 + i * j * 17) % 97) < 16
    a[np.arange(n), np.arange(n)] = (np.arange(n) % 9) == 0
    src, dst = np.nonzero(a)
    w = 3 + ((src * 13 + dst * 29) % 37)
    w = np.where(w >= 6, (w // 10) * 10 + 6, w)
    return src.astype(np.int64), dst.astype(np.int64), w.astype(np.int64), n


# sha256[:16] of (dst, stats) captured from the unedited function (numba 0.62.1, numpy 2.3.5)
CAPTURED = {3: "1b6bda971562f6d4", 11: "ec56835229414554", 12345: "37cb51ab51aa4364"}


def test_default_path_matches_outputs_captured_before_the_edit():
    if numba.__version__ != "0.62.1":
        pytest.skip("digests were captured with numba 0.62.1; the verbatim-copy test covers other versions")
    src, dst, w, n = formula_toy()
    live, group = (w >= 6) & (src != dst), (src % 3).astype(np.int64)
    for seed, want in CAPTURED.items():
        d, st = rewire_reciprocity(src, dst, w, group, live, n, 5000, seed)
        h = hashlib.sha256(d.tobytes() + st.tobytes()).hexdigest()[:16]
        assert h == want


@pytest.mark.parametrize("seed", [3, 11, 12345])
def test_default_path_is_bit_for_bit_the_original(seed):
    for nat in (random_native(seed=7), random_native(n=50, p=0.3, seed=8)):
        for live in (nat.live, nat.live & ~nat.autapse):
            new = rewire_reciprocity(nat.src, nat.dst, nat.w, nat.super_st, live, nat.n, 20000, seed)
            old = _rr_before_plan_v2(nat.src, nat.dst, nat.w, nat.super_st, live, nat.n, 20000, seed)
            assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(new, old))
