"""Spectral diagnostics, eigenvector randomisation and the linear input->output map of a subcircuit.

W is the signed effective matrix in the convention dx/dt = -x + W x (W[post, pre]); see subcircuit.py.

  spectrum_summary   dense eigenvalues (n <= ~3k), spectral radius, top-K by scipy.sparse.linalg.eigs
                     (cross-check), circular-law radius R = sigma sqrt(n) of the centred entries and
                     the outliers |lambda| > R, Henrici departure from normality ||T_strict||_F of the
                     complex Schur form W = Z T Z* (relative to ||W||_F)
  slq_density        stochastic Lanczos quadrature density of a symmetric operator (singular values via
                     W^T W, or the symmetric part); scales to the full 165k-neuron graph
  eigvec_randomise   W' = Q B Q^-1 with B the real block-diagonal eigenvalue matrix of W and Q random
                     Gaussian: identical spectrum, random eigenvectors (the spectrum-only ceiling)
  io_map             steady-state linear transfer H = C (I - g W / rho0)^-1 B from input to output
                     neurons, with one fixed gain normalisation rho0 shared by all compared matrices
  wasserstein2       exact W2 between two equal-size eigenvalue clouds (optimal assignment) and the
                     sliced W2 used inside the N7 sampler
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from scipy.optimize import linear_sum_assignment


def circular_radius(W):
    n = W.shape[0]
    return float(np.sqrt(((W - W.mean()) ** 2).sum() / n))


def spectrum_summary(W, k_top=20, eigs_check=True):
    lam = np.linalg.eigvals(W)
    R = circular_radius(W)
    order = np.argsort(-np.abs(lam))
    out = {"n": int(W.shape[0]), "nnz": int((W != 0).sum()), "spectral_radius": float(np.abs(lam).max()),
           "circular_radius": R, "n_outliers": int((np.abs(lam) > R).sum()),
           "top": [[float(z.real), float(z.imag)] for z in lam[order[:k_top]]],
           "mean_field_outlier": float(W.sum() / W.shape[0]),   # n * mean entry: the rank-one mean mode
           "frac_real_part_positive": float((lam.real > 0).mean())}
    if eigs_check:
        import scipy.sparse as sp
        from scipy.sparse.linalg import eigs
        try:
            v = eigs(sp.csr_matrix(W), k=min(k_top, W.shape[0] - 2), which="LM", return_eigenvectors=False, maxiter=5000)
            out["eigs_vs_dense_radius_relerr"] = float(abs(np.abs(v).max() - out["spectral_radius"]) / out["spectral_radius"])
        except Exception as e:   # ARPACK non-convergence is reported, not fatal
            out["eigs_error"] = str(e)[:200]
    T, _ = sla.schur(W.astype(np.complex128), output="complex")
    strict = np.triu(T, 1)
    fro = float(np.linalg.norm(W))
    dep = float(np.linalg.norm(strict))
    out.update(henrici=dep, henrici_rel=dep / fro if fro else 0.0, fro=fro,
               henrici_check=float(np.sqrt(max(fro ** 2 - (np.abs(lam) ** 2).sum(), 0.0))))
    return out, lam


def slq_density(matvec, n, n_probe=20, m=80, seed=0):
    """Stochastic Lanczos quadrature: returns (nodes, weights) whose weighted histogram estimates the
    eigenvalue density of the symmetric operator `matvec` (weights sum to 1)."""
    rng = np.random.default_rng(seed)
    nodes, weights = [], []
    for _ in range(n_probe):
        v = rng.choice([-1.0, 1.0], n)
        v /= np.linalg.norm(v)
        V = np.zeros((m, n))
        a, b = np.zeros(m), np.zeros(m)
        V[0] = v
        w = matvec(v)
        a[0] = w @ v
        w -= a[0] * v
        k = m
        for j in range(1, m):
            b[j] = np.linalg.norm(w)
            if b[j] < 1e-10:
                k = j
                break
            V[j] = w / b[j]
            w = matvec(V[j]) - b[j] * V[j - 1]
            a[j] = w @ V[j]
            w -= a[j] * V[j]
            w -= V[:j + 1].T @ (V[:j + 1] @ w)        # full reorthogonalisation
        th, U = np.linalg.eigh(np.diag(a[:k]) + np.diag(b[1:k], 1) + np.diag(b[1:k], -1))
        nodes.append(th)
        weights.append(U[0] ** 2 / n_probe)
    return np.concatenate(nodes), np.concatenate(weights)


def density_on_grid(nodes, weights, grid, bw):
    return (weights[None, :] * np.exp(-0.5 * ((grid[:, None] - nodes[None, :]) / bw) ** 2)).sum(1) / (bw * np.sqrt(2 * np.pi))


def real_block_form(W):
    """W = V B V^-1 with V, B real: complex pairs a +- ib become 2x2 blocks [[a, b], [-b, a]]."""
    lam, V = np.linalg.eig(W)
    n = len(lam)
    B = np.zeros((n, n))
    Vr = np.zeros((n, n))
    used = np.zeros(n, bool)
    i = 0
    for idx in range(n):
        if used[idx]:
            continue
        z = lam[idx]
        if abs(z.imag) < 1e-10 * max(1, abs(z)):
            B[i, i] = z.real
            Vr[:, i] = V[:, idx].real
            used[idx] = True
            i += 1
        else:
            if z.imag < 0:
                continue
            j = np.argmin(np.abs(lam - np.conj(z)) + used * 1e9 + (np.arange(n) == idx) * 1e9)
            used[idx] = used[j] = True
            B[i, i], B[i, i + 1], B[i + 1, i], B[i + 1, i + 1] = z.real, z.imag, -z.imag, z.real
            Vr[:, i], Vr[:, i + 1] = V[:, idx].real, V[:, idx].imag
            i += 2
    for idx in np.flatnonzero(~used):          # unmatched (negative-imag leftovers): treat as real
        B[i, i] = lam[idx].real
        Vr[:, i] = V[:, idx].real
        i += 1
    return Vr, B, lam


def eigvec_randomise(W, rng, B=None):
    """Same spectrum as W, Gaussian random eigenvector basis. Dense, real, sign-unconstrained."""
    if B is None:
        _, B, _ = real_block_form(W)
    Q = rng.standard_normal(W.shape) / np.sqrt(W.shape[0])
    return Q @ B @ np.linalg.inv(Q)


def io_map(W, inputs, outputs, rho0, g=0.9):
    """Steady-state linear transfer from unit drive on each input neuron to each output neuron for
    dx/dt = -x + (g / rho0) W x + B u. Returns H (n_out, n_in); nan if unstable (Re lambda >= 1)."""
    n = W.shape[0]
    A = np.eye(n) - (g / rho0) * W
    Bm = np.zeros((n, len(inputs)))
    Bm[inputs, np.arange(len(inputs))] = 1
    X = np.linalg.solve(A, Bm)
    return X[outputs]


def io_similarity(H, Href):
    a, b = H.ravel(), Href.ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    rel = float(np.linalg.norm(a[ok] - b[ok]) / np.linalg.norm(b[ok]))
    return {"io_r": r, "io_relerr": rel, "io_norm_ratio": float(np.linalg.norm(a[ok]) / np.linalg.norm(b[ok]))}


def wasserstein2(l1, l2):
    """Exact W2 between equal-size point clouds in the complex plane (uniform weights)."""
    C = np.abs(l1[:, None] - l2[None, :]) ** 2
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


def sliced_w2(l1, l2, n_dir=32, seed=0):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, np.pi, n_dir)
    d = np.exp(1j * ang)
    p1 = np.sort((l1[:, None] * np.conj(d)[None, :]).real, axis=0)
    p2 = np.sort((l2[:, None] * np.conj(d)[None, :]).real, axis=0)
    return float(np.sqrt(((p1 - p2) ** 2).mean()))


def outlier_error(l_new, l_ref, k):
    """Sum |lambda'_k - lambda_k|^2 over the top-k reference outliers, matched by optimal assignment
    to the new spectrum's top-k by magnitude."""
    a = l_ref[np.argsort(-np.abs(l_ref))[:k]]
    b = l_new[np.argsort(-np.abs(l_new))[:k]]
    C = np.abs(a[:, None] - b[None, :]) ** 2
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum())
