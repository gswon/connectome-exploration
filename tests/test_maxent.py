import numpy as np

from mcns_nulls.maxent import (MOTIFS, binary_loglik, dcm_states, fit_bdcm, fit_dcm, fit_distance, fit_er, fit_rbcm,
                               fit_weights, motif_stats, observed_states, rbcm_loglik, sample_states)


def toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 5, n)
    pos = rng.random((n, 3))
    D = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
    act = rng.lognormal(0, 0.7, n)
    P = np.clip(0.03 * np.outer(act, act) * np.exp(-D / 0.4) * (1 + 2 * (blocks[:, None] == blocks[None])), 0, 0.9)
    A = (rng.random((n, n)) < P).astype(np.uint8)
    A[np.arange(n), np.arange(n)] = 0
    A[:10, 10:20] |= (A[10:20, :10].T)      # some extra reciprocity
    return A, blocks, D


def test_dcm_and_rbcm_constraints_and_nesting():
    A, blocks, D = toy()
    P, info = fit_dcm(A)
    assert np.allclose(P.sum(1), A.sum(1), atol=1e-3) and np.allclose(P.sum(0), A.sum(0), atol=1e-3)
    st, _ = fit_rbcm(A)
    Pm, Pf, Pb, P0 = st
    M = A * A.T
    assert np.allclose(Pm.sum(1), M.sum(1), atol=1e-3)
    assert np.allclose((Pm + Pf + Pb + P0)[np.triu_indices(len(A), 1)], 1)
    Pb_, _ = fit_bdcm(A, blocks)
    Pd, di = fit_distance(A, D)
    ll = [binary_loglik(A, fit_er(A)[0]), binary_loglik(A, P), binary_loglik(A, Pb_)]
    assert ll[0] < ll[1] < ll[2]
    assert binary_loglik(A, Pd) > ll[1] and 0.1 < di["lam"] < 2       # true kernel lam = 0.4
    assert rbcm_loglik(A, st) > binary_loglik(A, P)                     # RBCM nests DCM's dyad law


def test_motif_expectation_and_sigma_match_sampling():
    A, _, _ = toy(n=60, seed=3)
    P, _ = fit_dcm(A)
    st = dcm_states(P)
    an = motif_stats(st)
    rng = np.random.default_rng(1)
    samp = np.array([[motif_stats(observed_states(sample_states(st, rng)), need_sigma=False)[m] for m in MOTIFS] for _ in range(300)])
    for i, m in enumerate(MOTIFS):
        E, sd = an[m]
        if E > 5:
            assert abs(samp[:, i].mean() - E) < 4 * sd / np.sqrt(300) + 1e-6, m
            assert 0.6 < sd / samp[:, i].std() < 1.6, (m, sd, samp[:, i].std())
    obs = motif_stats(observed_states(A), need_sigma=False)
    assert obs["300"] >= 0 and sum(obs.values()) > 0


def test_weight_models():
    A, blocks, _ = toy()
    rng = np.random.default_rng(0)
    W = np.where(A > 0, 6 + rng.geometric(0.3, A.shape) - 1, 0)
    r = fit_weights(W, A, 6, blocks)
    assert r["WG"]["loglik"] <= r["WCM"]["loglik"] <= r["BWCM"]["loglik"] + 1e-6
