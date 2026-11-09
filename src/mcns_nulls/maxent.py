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


def _fit_xy(A, K, iters=3000, tol=1e-7, theta_blocks=None):
    """ML fit of p_ij = x_i y_j K_ij theta_{b_i b_j} / (1 + ...) by L-BFGS on the concave log-likelihood
    in log-parameters (gradient = observed - expected constraint). Nodes with zero out (in) degree get
    x = 0 (y = 0) and empty blocks theta = 0; they are not free parameters. Returns (P, info)."""
    from scipy.optimize import minimize
    n = A.shape[0]
    kout, kin = A.sum(1).astype(float), A.sum(0).astype(float)
    K = K.astype(float).copy()
    np.fill_diagonal(K, 0)
    fo, fi = kout > 0, kin > 0
    if theta_blocks is not None:
        b, nb = theta_blocks
        Bh = _onehot(b, nb)
        Lab = block_sum(A, Bh)
        fb = Lab > 0
    L = A.sum()
    na, nbv = int(fo.sum()), int(fi.sum())

    def unpack(z):
        al = np.full(n, -np.inf); al[fo] = z[:na]
        be = np.full(n, -np.inf); be[fi] = z[na:na + nbv]
        lt = None
        if theta_blocks is not None:
            lt = np.full((nb, nb), -np.inf); lt[fb] = z[na + nbv:]
        return al, be, lt

    def P_of(z):
        al, be, lt = unpack(z)
        with np.errstate(over="ignore", invalid="ignore"):
            X = np.exp(al[:, None] + be[None, :]) * K
            if lt is not None:
                X = X * np.exp(lt)[b][:, b]
        X = np.nan_to_num(X)
        return X, X / (1 + X)

    def f(z):
        X, P = P_of(z)
        al, be, lt = unpack(z)
        ll = (z[:na] * kout[fo]).sum() + (z[na:na + nbv] * kin[fi]).sum() - np.log1p(X).sum()
        g = [kout[fo] - P.sum(1)[fo], kin[fi] - P.sum(0)[fi]]
        if lt is not None:
            ll += (lt[fb] * Lab[fb]).sum()
            g.append((Lab - block_sum(P, Bh))[fb])
        return -ll, -np.concatenate(g)

    z0 = np.concatenate([np.log(kout[fo] / np.sqrt(L)), np.log(kin[fi] / np.sqrt(L))] + ([np.zeros(int(fb.sum()))] if theta_blocks is not None else []))
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": iters, "gtol": tol, "ftol": 1e-15, "maxcor": 30})
    _, P = P_of(r.x)
    err = float(np.abs(r.jac).max())
    k = na + nbv + (int(fb.sum()) if theta_blocks is not None else 0)
    return P, {"iters": int(r.nit), "max_constraint_err": err, "k": k, "converged": bool(r.success)}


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


def fit_dcm(A):
    return _fit_xy(A, np.ones(A.shape))


def fit_bdcm(A, blocks):
    _, b = np.unique(blocks, return_inverse=True)
    return _fit_xy(A, np.ones(A.shape), theta_blocks=(b, b.max() + 1))


def fit_distance(A, D, blocks=None, lams=None):
    """Profile ML over the length constant lam (same units as D). Returns (P, info) at the best lam."""
    if lams is None:
        med = np.median(D[A > 0])
        lams = med * np.logspace(-1.3, 1.3, 9)
    best = None
    prof = []
    for lam in lams:
        K = np.exp(-D / lam)
        if blocks is None:
            P, info = _fit_xy(A, K)
        else:
            _, b = np.unique(blocks, return_inverse=True)
            P, info = _fit_xy(A, K, theta_blocks=(b, b.max() + 1))
        ll = binary_loglik(A, P)
        prof.append((float(lam), ll))
        if best is None or ll > best[0]:
            best = (ll, lam, P, info)
    # golden-section refinement around the grid optimum (log scale)
    i = int(np.argmax([p[1] for p in prof]))
    lo, hi = np.log(lams[max(i - 1, 0)]), np.log(lams[min(i + 1, len(lams) - 1)])
    for _ in range(6):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        r = []
        for m in (m1, m2):
            K = np.exp(-D / np.exp(m))
            if blocks is None:
                P, info = _fit_xy(A, K)
            else:
                _, b = np.unique(blocks, return_inverse=True)
                P, info = _fit_xy(A, K, theta_blocks=(b, b.max() + 1))
            ll = binary_loglik(A, P)
            prof.append((float(np.exp(m)), ll))
            r.append(ll)
            if ll > best[0]:
                best = (ll, np.exp(m), P, info)
        if r[0] > r[1]:
            hi = m2
        else:
            lo = m1
    ll, lam, P, info = best
    info = dict(info, k=info["k"] + 1, lam=float(lam), profile=sorted(prof))
    return P, info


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
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": iters, "gtol": tol, "ftol": 1e-15, "maxcor": 30})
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
def fit_weights(Wc, A, w0, blocks=None, iters=3000):
    """Geometric excess-weight models on the observed support: w - w0 ~ Geom(q) with
    P(w) = q^(w-w0) (1-q). Returns {model: info_criteria + fit stats}."""
    e = A > 0
    X = np.where(e, Wc - w0, 0).astype(float)
    m = int(e.sum())
    out = {}
    q = X[e].mean() / (1 + X[e].mean())
    ll = float((X[e] * np.log(q) + np.log(1 - q)).sum())
    out["WG"] = info_criteria(ll, 1, m)
    sout, sin = X.sum(1), X.sum(0)
    if blocks is not None:
        _, b = np.unique(blocks, return_inverse=True)
        nb = b.max() + 1
    if blocks is not None:
        Bh = _onehot(b, nb)
        Sab = block_sum(X, Bh)
    for name in ("WCM", "BWCM") if blocks is not None else ("WCM",):
        x = np.ones(len(sout))
        y = np.ones(len(sin))
        th = np.ones((nb, nb)) if name == "BWCM" else None
        for it in range(60):
            T = th[b][:, b] if th is not None else np.ones(X.shape)
            x = _bisect_scale(lambda v: _ew(v[:, None] * y[None, :] * T, e).sum(1), sout, y[None, :] * T, e, axis=1)
            y = _bisect_scale(lambda v: _ew(x[:, None] * v[None, :] * T, e).sum(0), sin, x[:, None] * T, e, axis=0)
            if th is not None:
                base = np.outer(x, y)
                th = _bisect_blocks(base, e, b, nb, Sab, Bh)
            T = th[b][:, b] if th is not None else np.ones(X.shape)
            EW = _ew(np.outer(x, y) * T, e)
            err = max(np.abs(EW.sum(1) - sout).max(), np.abs(EW.sum(0) - sin).max())
            if err < 1e-6 * max(1.0, sout.max()):
                break
        Q = np.outer(x, y) * T
        ll = float((X[e] * np.log(np.clip(Q[e], 1e-300, 1)) + np.log(np.clip(1 - Q[e], 1e-300, 1))).sum())
        k = int((sout > 0).sum() + (sin > 0).sum() + (int((Sab > 0).sum()) if th is not None else 0))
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
    counts = {m: 0.0 for m in MOTIFS}
    grads = {m: [np.zeros_like(S[0]) for _ in range(4)] for m in MOTIFS} if need_sigma else None
    for (a, b, c), code in COMBOS.items():
        if code is None:
            continue
        counts[code] += float((prods[(a, b)] * S[c].T).sum()) / 6
        if need_sigma:
            g = grads[code]
            g[a] += prods[(b, c)].T / 6      # d/dS_a[i,j] of sum_ijk Sa_ij Sb_jk Sc_ki = (Sb Sc)[j,i]
            g[b] += prods[(c, a)].T / 6
            g[c] += prods[(a, b)].T / 6
    if not need_sigma:
        return counts
    iu = np.triu_indices(S[0].shape[0], 1)
    out = {}
    for m in MOTIFS:
        g = grads[m]
        # total derivative w.r.t. the state of unordered dyad {i<j}: state t at (i,j) <=> TRANSPOSE[t] at (j,i)
        gt = [g[t][iu] + g[TRANSPOSE[t]].T[iu] for t in range(4)]
        pt = [S[t][iu] for t in range(4)]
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
