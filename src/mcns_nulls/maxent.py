"""Maximum-entropy (canonical) null models on a dense binary subcircuit, after Squartini & Garlaschelli,
New J. Phys. 13:083001 (2011), with analytic motif z-scores and log-likelihood / AIC / BIC.

Binary models, all of the form p_ij = x_i y_j K_ij / (1 + x_i y_j K_ij) (i -> j, i != j):
  ER           one global density
  DCM          K = 1                       expected in/out degrees exact          (ladder rung a)
  RBCM         reciprocal configuration    expected non-reciprocated out, in and reciprocated degrees
  BDCM         K = theta[b_i, b_j]         + expected cell-type block edge counts  (rung c, binary)
  DDCM         K = exp(-d_ij / lam)        DCM + distance kernel, lam by profile ML
  BDDCM        K = theta[b_i b_j] exp(-d_ij/lam)                                (rung d, binary)
Weights given topology (rung b): w_ij - w0 ~ Geometric(q_ij) on the observed support,
  WG (one q), WCM (q = x_i y_j: expected in/out strengths), BWCM (q = x_i y_j theta[b_i b_j]).

Fits are fixed-point iterations of the ML equations (expected constraint = observed). AIC = 2k - 2LL,
BIC = k ln(n_obs) - 2LL with n_obs = n(n-1) ordered pairs (or the number of edges for weight models);
k counts only identifiable parameters (nodes with zero degree and empty blocks are not counted).

Motifs: the 13 connected 3-node motifs (triad census codes). Under any of these models dyads are
independent, so E[count] is exact from the expected dyad-state matrices, and sigma follows from
linear error propagation over dyads (each dyad's state is a 4-way multinomial), as in the paper.
"""
from __future__ import annotations

import itertools

import numpy as np

# ----------------------------------------------------------------- binary fits
def _onehot(b, nb):
    """Sparse one-hot block membership (n x nb)."""
    import scipy.sparse as sps
    return sps.csr_matrix((np.ones(len(b)), (np.arange(len(b)), b)), shape=(len(b), nb))


def block_sum(X, B):
    """B^T X B: sums of X over block pairs, O(n^2) with sparse B."""
    return np.asarray((B.T @ np.asarray(B.T @ np.asarray(X).T).T))


def _fit_xy(A, K, iters=3000, tol=1e-7, theta_blocks=None, z0=None):
    """ML fit of p_ij = x_i y_j K_ij theta_{b_i b_j} / (1 + ...) by L-BFGS on the concave log-likelihood
    in log-parameters (gradient = observed - expected constraint). Nodes with zero out (in) degree get
    x = 0 (y = 0) and empty blocks theta = 0; they are not free parameters. Saturated blocks (every
    allowed pair connected) have their MLE at theta = +inf, so they are pinned at p = 1 and are not free
    parameters either (an unpinned saturated block makes L-BFGS diverge: E10b MB_R, 1,209 such blocks).
    P is computed from log-odds (no overflow). Returns (P, info)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    n = A.shape[0]
    kout, kin = A.sum(1).astype(float), A.sum(0).astype(float)
    K = K.astype(float).copy()
    np.fill_diagonal(K, 0)
    with np.errstate(divide="ignore"):
        logK = np.log(K)
    fo, fi = kout > 0, kin > 0
    sat_pair = np.zeros((n, n), bool)
    if theta_blocks is not None:
        b, nb = theta_blocks
        Bh = _onehot(b, nb)
        Lab = block_sum(A, Bh)
        poss = block_sum((K > 0).astype(float), Bh)
        sat = (Lab >= poss - 0.5) & (poss > 0)
        fb = (Lab > 0) & ~sat
        sat_pair = sat[b][:, b] & (K > 0)
    L = A.sum()
    na, nbv = int(fo.sum()), int(fi.sum())

    def unpack(z):
        al = np.full(n, -np.inf); al[fo] = z[:na]
        be = np.full(n, -np.inf); be[fi] = z[na:na + nbv]
        lt = None
        if theta_blocks is not None:
            lt = np.full((nb, nb), -np.inf); lt[fb] = z[na + nbv:]
            lt[sat] = 0.0          # placeholder; those pairs are overwritten with p = 1 below
        return al, be, lt

    def logodds(z):
        al, be, lt = unpack(z)
        lo = al[:, None] + be[None, :] + logK
        if lt is not None:
            lo = lo + lt[b][:, b]
        return lo

    def P_of(z):
        lo = logodds(z)
        P = expit(lo)
        P[sat_pair] = 1.0
        return lo, P

    free = ~sat_pair

    def f(z):
        lo, P = P_of(z)
        fin = free & np.isfinite(lo)
        # exact Bernoulli log-likelihood over non-pinned pairs (pinned p=0 pairs have A=0, p=1 pairs A=1: 0)
        ll = (A[fin] * lo[fin]).sum() - np.logaddexp(0, lo[fin]).sum()
        g = [kout[fo] - P.sum(1)[fo], kin[fi] - P.sum(0)[fi]]
        if theta_blocks is not None:
            g.append((Lab - block_sum(P, Bh))[fb])
        return -ll, -np.concatenate(g)

    if z0 is None:
        z0 = np.concatenate([np.log(kout[fo] / np.sqrt(L)), np.log(kin[fi] / np.sqrt(L))] + ([np.zeros(int(fb.sum()))] if theta_blocks is not None else []))
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": iters, "gtol": tol, "ftol": 0.0, "maxcor": 30})   # ftol 0: stop on the constraint error (gtol), not on relative f change
    _, P = P_of(r.x)
    np.fill_diagonal(P, 0)
    err = float(np.abs(r.jac).max())
    k = na + nbv + (int(fb.sum() + sat.sum()) if theta_blocks is not None else 0)   # pinned saturated blocks are still fitted (boundary MLE)
    info = {"iters": int(r.nit), "max_constraint_err": err, "k": k, "converged": bool(r.success), "z": r.x}
    if theta_blocks is not None:
        info["saturated_blocks"] = int(sat.sum())
    return P, info


def binary_loglik(A, P):
    m = ~np.eye(A.shape[0], dtype=bool)
    with np.errstate(divide="ignore"):
        lp, lq = np.log(np.clip(P, 1e-300, 1)), np.log(np.clip(1 - P, 1e-300, 1))
    return float((A * lp + (1 - A) * lq)[m].sum())


def fit_er(A):
    n = A.shape[0]
    p = A.sum() / (n * (n - 1))
    P = np.full(A.shape, p)
    np.fill_diagonal(P, 0)
    return P, {"k": 1}


def _noz(r):
    r[1].pop("z", None)
    return r


def fit_dcm(A):
    return _noz(_fit_xy(A, np.ones(A.shape)))


def fit_bdcm(A, blocks):
    _, b = np.unique(blocks, return_inverse=True)
    return _noz(_fit_xy(A, np.ones(A.shape), theta_blocks=(b, b.max() + 1)))


def fit_distance(A, D, blocks=None, lams=None, refine=4):
    """Profile ML over the length constant lam (same units as D): a log grid, then golden-section
    refinement around the best grid point. Each fit warm-starts from the nearest previous lam.
    Returns (P, info) at the best lam; info["profile"] lists (lam, loglik)."""
    if lams is None:
        med = np.median(D[A > 0])
        lams = med * np.logspace(-1.2, 1.2, 7)
    tb = None
    if blocks is not None:
        _, b = np.unique(blocks, return_inverse=True)
        tb = (b, b.max() + 1)
    sols = {}

    def fit(lam):
        near = min(sols, key=lambda l: abs(np.log(l / lam))) if sols else None
        P, info = _fit_xy(A, np.exp(-D / lam), theta_blocks=tb, z0=sols[near] if near else None)
        sols[lam] = info.pop("z")
        return binary_loglik(A, P), P, info

    best, prof = None, []
    for lam in lams:
        ll, P, info = fit(float(lam))
        prof.append((float(lam), ll))
        if best is None or ll > best[0]:
            best = (ll, float(lam), P, info)
    i = int(np.argmax([p[1] for p in prof]))
    lo, hi = np.log(lams[max(i - 1, 0)]), np.log(lams[min(i + 1, len(lams) - 1)])
    for _ in range(refine):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        r = []
        for mm in (m1, m2):
            ll, P, info = fit(float(np.exp(mm)))
            prof.append((float(np.exp(mm)), ll))
            r.append(ll)
            if ll > best[0]:
                best = (ll, float(np.exp(mm)), P, info)
        hi, lo = (m2, lo) if r[0] > r[1] else (hi, m1)
    ll, lam, P, info = best
    return P, dict(info, k=info["k"] + 1, lam=float(lam), profile=sorted(prof))


def fit_rbcm(A, iters=3000, tol=1e-7):
    """Reciprocal binary configuration model (dyad-level exponential family), L-BFGS in log-parameters.
    Returns dyad-state probability matrices (Pm mutual, Pf i->j only, Pb j->i only, P0 none) and info."""
    from scipy.optimize import minimize
    n = A.shape[0]
    M = A * A.T
    F = A * (1 - A.T)
    kr, ko, ki = M.sum(1).astype(float), F.sum(1).astype(float), F.sum(0).astype(float)
    fr, fo, fi = kr > 0, ko > 0, ki > 0
    off = ~np.eye(n, dtype=bool)
    iu = np.triu_indices(n, 1)
    sizes = [int(fo.sum()), int(fi.sum()), int(fr.sum())]

    def unpack(z):
        out = []
        o = 0
        for flag, sz in zip((fo, fi, fr), sizes):
            v = np.full(n, -np.inf); v[flag] = z[o:o + sz]; o += sz
            out.append(v)
        return out

    def parts(z):
        al, be, ga = unpack(z)
        with np.errstate(over="ignore", invalid="ignore"):
            Xf = np.nan_to_num(np.exp(al[:, None] + be[None, :])) * off
            Xm = np.nan_to_num(np.exp(ga[:, None] + ga[None, :])) * off
        D = 1 + Xf + Xf.T + Xm
        return Xf, Xm, D

    def f(z):
        Xf, Xm, D = parts(z)
        al, be, ga = unpack(z)
        ll = (al[fo] * ko[fo]).sum() + (be[fi] * ki[fi]).sum() + (ga[fr] * kr[fr]).sum() - np.log(D[iu]).sum()
        Pf, Pm = Xf / D, Xm / D
        g = np.concatenate([ko[fo] - Pf.sum(1)[fo], ki[fi] - Pf.sum(0)[fi], kr[fr] - Pm.sum(1)[fr]])
        return -ll, -g

    L = max(F.sum(), 1); Lm = max(M.sum(), 1)
    z0 = np.concatenate([np.log(ko[fo] / np.sqrt(L)), np.log(ki[fi] / np.sqrt(L)), np.log(kr[fr] / np.sqrt(Lm))])
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": iters, "gtol": tol, "ftol": 0.0, "maxcor": 30})   # ftol 0: stop on the constraint error (gtol), not on relative f change
    Xf, Xm, D = parts(r.x)
    Pf, Pm = Xf / D, Xm / D
    P0 = np.where(off, 1 / D, 0)
    return (Pm, Pf, Pf.T, P0), {"iters": int(r.nit), "max_constraint_err": float(np.abs(r.jac).max()), "k": sum(sizes), "converged": bool(r.success)}


def rbcm_loglik(A, states):
    Pm, Pf, Pb, P0 = states
    M, F, B = A * A.T, A * (1 - A.T), (1 - A) * A.T
    Z = (1 - A) * (1 - A.T)
    iu = np.triu_indices(A.shape[0], 1)
    L = lambda S, P: (S[iu] * np.log(np.clip(P[iu], 1e-300, 1))).sum()
    return float(L(M, Pm) + L(F, Pf) + L(B, Pb) + L(Z, P0))


def dcm_states(P):
    """Dyad-state probabilities (mutual, i->j only, j->i only, none) for independent directed edges."""
    Q = P.T
    return P * Q, P * (1 - Q), (1 - P) * Q, (1 - P) * (1 - Q)


def info_criteria(ll, k, n_obs):
    return {"loglik": ll, "k": int(k), "AIC": 2 * k - 2 * ll, "BIC": k * np.log(n_obs) - 2 * ll}


# ----------------------------------------------------------------- weights given topology (rung b)
def fit_weights(Wc, A, w0, blocks=None, iters=500, tol=1e-6):
    """Geometric excess-weight models on the observed support: w - w0 ~ Geom(q), P(w) = q^(w-w0) (1-q),
    log q_ij = a_i + b_j (+ t_{b_i b_j}). The log-likelihood is concave; it is maximised by block-
    coordinate Newton steps on a, b, t (each block's coordinates are independent given the others),
    with step halving to keep every q < 1. All sums run over edges only (O(m)).
    Returns {model: info_criteria + max strength error}."""
    e = A > 0
    X = np.where(e, Wc - w0, 0).astype(float)
    m = int(e.sum())
    out = {}
    q = X[e].mean() / (1 + X[e].mean())
    out["WG"] = info_criteria(float((X[e] * np.log(q) + np.log(1 - q)).sum()), 1, m)
    ii, jj = np.nonzero(e)
    xe = X[ii, jj]
    n = A.shape[0]
    groups = [("a", ii, n), ("b", jj, n)]
    if blocks is not None:
        _, bb = np.unique(blocks, return_inverse=True)
        _, pid = np.unique(bb[ii] * (bb.max() + 1) + bb[jj], return_inverse=True)
    for name in ("WCM", "BWCM") if blocks is not None else ("WCM",):
        gs = groups + ([("t", pid, pid.max() + 1)] if name == "BWCM" else [])
        par = {g: np.zeros(size) for g, _, size in gs}
        target = {g: np.bincount(ix, xe, size) for g, ix, size in gs}
        active = {g: target[g] > 0 for g in par}
        for g, ix, size in gs:
            par[g][~active[g]] = -np.inf      # zero strength -> q = 0 on those edges
        par["a"][active["a"]] = par["b"][active["b"]] = 0.5 * np.log(q)
        lq = lambda: sum(par[g][ix] for g, ix, _ in gs)
        keep = np.isfinite(lq())
        for it in range(iters):
            for g, ix, size in gs:
                for _ in range(2):
                    L = lq()
                    qq = np.where(keep, np.exp(np.where(keep, L, -50)), 0.0)
                    ew = qq / (1 - qq)
                    grad = target[g] - np.bincount(ix, ew, size)
                    hess = np.bincount(ix, ew / (1 - qq), size)          # d E[w] / d log q = q/(1-q)^2
                    step = np.where(active[g] & (hess > 0), grad / np.maximum(hess, 1e-300), 0.0)
                    # step halving: keep max log q over each coordinate's edges below 0
                    mx = np.full(size, -np.inf)
                    np.maximum.at(mx, ix[keep], L[keep])
                    lim = np.where(np.isfinite(mx), -mx * 0.9, np.inf)    # stay inside q < 1
                    step = np.where(step > 0, np.minimum(step, np.where(lim > 0, lim, 0)), step)
                    par[g] = np.where(active[g], par[g] + step, par[g])
            L = lq()
            qq = np.where(keep, np.exp(np.where(keep, L, -50)), 0.0)
            ew = qq / (1 - qq)
            err = max(np.abs(target[g] - np.bincount(ix, ew, size))[active[g]].max() for g, ix, size in gs)
            if err < tol * max(1.0, max(t.max() for t in target.values())):
                break
        ll = float((xe[keep] * L[keep]).sum() + np.log1p(-qq[keep]).sum())
        k = int(sum(active[g].sum() for g in par))
        out[name] = dict(info_criteria(ll, k, m), strength_err=float(err), iters=it + 1)
    return out


def _ew(Q, e):
    """Expected excess weight q/(1-q) on the support (0 elsewhere)."""
    Q = np.clip(Q, 0, 1 - 1e-12)
    return np.where(e, Q / (1 - Q), 0.0)


def _bisect_scale(f, target, coef, e, axis, iters=60):
    """Per-node scale v >= 0 with f(v) = target, f monotone increasing; q = v * coef must stay < 1 on
    the support, so v lies in [0, 1 / max coef over the node's edges)."""
    c = np.where(e, coef, 0.0).max(axis=axis)
    hi = np.where(c > 0, (1 - 1e-12) / np.maximum(c, 1e-300), 0.0)
    lo = np.zeros_like(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = f(mid) < target
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return np.where(target > 0, 0.5 * (lo + hi), 0.0)


def _bisect_blocks(base, e, b, nb, Sab, Bh, iters=60):
    mx = np.zeros((nb, nb))
    np.maximum.at(mx, (b[np.nonzero(e)[0]], b[np.nonzero(e)[1]]), base[e])
    hi = np.where(mx > 0, (1 - 1e-12) / np.maximum(mx, 1e-300), 0.0)
    lo = np.zeros_like(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = (block_sum(_ew(base * mid[b][:, b], e), Bh)) < Sab
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return np.where(Sab > 0, 0.5 * (lo + hi), 0.0)


# ----------------------------------------------------------------- motifs
# triad census codes with a representative edge list over nodes a,b,c (networkx convention)
TRIADS = {"021D": ["ba", "bc"], "021U": ["ab", "cb"], "021C": ["ab", "bc"], "111D": ["ac", "ca", "bc"],
          "111U": ["ac", "ca", "cb"], "030T": ["ab", "cb", "ac"], "030C": ["ba", "cb", "ac"],
          "201": ["ab", "ba", "ac", "ca"], "120D": ["bc", "ba", "ac", "ca"], "120U": ["ab", "cb", "ac", "ca"],
          "120C": ["ab", "bc", "ac", "ca"], "210": ["ab", "bc", "cb", "ac", "ca"], "300": ["ab", "ba", "bc", "cb", "ac", "ca"]}
MOTIFS = list(TRIADS)


def _canon(adj):
    return min(tuple(adj[np.ix_(p, p)].ravel()) for p in itertools.permutations(range(3)))


def _combo_table():
    """For ordered node triple (0,1,2) and pair states s01, s12, s20 in {M, F, B, Z} (F: u->v only for
    pair (u,v)), the motif code (or None for disconnected / null triads)."""
    ref = {}
    for code, edges in TRIADS.items():
        a = np.zeros((3, 3), int)
        for e in edges:
            a["abc".index(e[0]), "abc".index(e[1])] = 1
        ref[_canon(a)] = code
    tab = {}
    for s in itertools.product(range(4), repeat=3):    # 0 M, 1 F, 2 B, 3 Z
        a = np.zeros((3, 3), int)
        for (u, v), st in zip(((0, 1), (1, 2), (2, 0)), s):
            if st in (0, 1):
                a[u, v] = 1
            if st in (0, 2):
                a[v, u] = 1
        tab[s] = ref.get(_canon(a))
    return tab


COMBOS = _combo_table()
TRANSPOSE = (0, 2, 1, 3)   # state of pair (v,u) given state of (u,v)


def motif_stats(states, observed=None, need_sigma=True, dtype=np.float64):
    """states: (Pm, Pf, Pb, P0) expected dyad-state matrices (diagonals 0), or 0/1 indicators.
    Returns {code: count} if need_sigma is False, else {code: (E, sigma)}.
    count = (1/6) sum over ordered triples (i,j,k) of S_a[i,j] S_b[j,k] S_c[k,i]."""
    S = [np.asarray(s, dtype) for s in states]
    for s in S:
        np.fill_diagonal(s, 0)
    prods = {(a, b): S[a] @ S[b] for a in range(4) for b in range(4)}
    by_code = {m: [abc for abc, code in COMBOS.items() if code == m] for m in MOTIFS}
    counts = {m: sum(float((prods[(a, b)] * S[c].T).sum()) for a, b, c in by_code[m]) / 6 for m in MOTIFS}
    if not need_sigma:
        return counts
    iu = np.triu_indices(S[0].shape[0], 1)
    pt = [S[t][iu] for t in range(4)]
    out = {}
    for m in MOTIFS:       # one motif's gradient at a time: 4 n x n buffers instead of 13 x 4 (E10b OOM)
        g = [np.zeros_like(S[0]) for _ in range(4)]
        for a, b, c in by_code[m]:
            g[a] += prods[(b, c)].T / 6      # d/dS_a[i,j] of sum_ijk Sa_ij Sb_jk Sc_ki = (Sb Sc)[j,i]
            g[b] += prods[(c, a)].T / 6
            g[c] += prods[(a, b)].T / 6
        # total derivative w.r.t. the state of unordered dyad {i<j}: state t at (i,j) <=> TRANSPOSE[t] at (j,i)
        gt = [g[t][iu] + g[TRANSPOSE[t]].T[iu] for t in range(4)]
        del g
        mean = sum(p * q for p, q in zip(pt, gt))
        var = sum(p * q * q for p, q in zip(pt, gt)) - mean ** 2
        out[m] = (counts[m], float(np.sqrt(max(var.sum(), 0.0))))
    return out


def observed_states(A):
    A = A.astype(np.float64)
    return A * A.T, A * (1 - A.T), (1 - A) * A.T, (1 - A) * (1 - A.T)


def sample_states(states, rng):
    """One graph from independent dyads; returns 0/1 adjacency."""
    Pm, Pf, Pb, P0 = states
    n = Pm.shape[0]
    iu = np.triu_indices(n, 1)
    u = rng.random(len(iu[0]))
    cm, cf, cb = Pm[iu], Pm[iu] + Pf[iu], Pm[iu] + Pf[iu] + Pb[iu]
    A = np.zeros((n, n), np.uint8)
    mut, fwd, bwd = u < cm, (u >= cm) & (u < cf), (u >= cf) & (u < cb)
    A[iu[0][mut | fwd], iu[1][mut | fwd]] = 1
    A[iu[1][mut | bwd], iu[0][mut | bwd]] = 1
    return A
