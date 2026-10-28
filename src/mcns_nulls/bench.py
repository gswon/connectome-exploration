"""Frozen-core benchmark: NeuroGym trials -> fixed recurrent connectome core -> fresh memoryless readout.

Every condition shares: input neurons and input weights, gain (fixed from the native core),
dynamics, trials and noise draws, readout pool, readout learner and budgets. Only the
recurrent matrix differs. Accuracy is per trial: the readout sees the mean core state during
the decision period and must name the correct choice (forced choice; no abstention).
"""
from __future__ import annotations

import time

import neurogym as ngym
import numpy as np
import torch

SIGN_VALUE = {"E": 1.0, "I": -1.0, "M": 0.0, "U": 0.0}
TASKS = {"dms": "DelayMatchSample-v0", "pdm": "PerceptualDecisionMaking-v0", "ctx": "ContextDecisionMaking-v0"}


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------- trials ----------------
def make_trials(task, n, seed, dt=20, **env_kw):
    """Pre-generated trials, padded: obs (n, T, D), decision mask (n, T), label (n,)."""
    env = ngym.make(TASKS[task], dt=dt, **env_kw).unwrapped
    env.seed(seed)
    obs, gts, spans = [], [], []
    for _ in range(n):
        env.new_trial()
        obs.append(env.ob.astype(np.float32))
        gts.append(env.gt.copy())
        spans.append((env.start_ind["decision"], env.end_ind["decision"]))
    T, D = max(len(o) for o in obs), obs[0].shape[1]
    X = np.zeros((n, T, D), np.float32)
    mask = np.zeros((n, T), np.float32)
    label = np.zeros(n, np.int64)
    for i, (o, g, (a, b)) in enumerate(zip(obs, gts, spans)):
        X[i, :len(o)] = o
        mask[i, a:b] = 1
        label[i] = g[a]
    return {"obs": X, "mask": mask, "label": label, "n_actions": env.action_space.n}


# ---------------- core ----------------
def recurrent_matrix(n, src, dst, weight, node_sign, sign_names):
    """Dense W[post, pre] = sign(pre) * count (unscaled)."""
    sv = np.array([SIGN_VALUE[s] for s in sign_names], np.float32)[node_sign]
    W = np.zeros((n, n), np.float32)
    np.add.at(W, (dst, src), sv[src] * weight.astype(np.float32))
    return W


def spectral_radius(W, iters=300, seed=0):
    """Largest |eigenvalue| (dense, exact via numpy for n <= 5000)."""
    return float(np.abs(np.linalg.eigvals(W.astype(np.float64))).max())


class Core:
    def __init__(self, W, gain, in_idx, in_w, cfg, dev):
        self.dev = dev
        self.W = torch.tensor(W * gain, device=dev)
        Win = np.zeros((W.shape[0], len(in_idx)), np.float32)   # channel d drives its own neuron pool
        for d, ix in enumerate(in_idx):
            Win[ix, d] = in_w
        self.Win = torch.tensor(Win, device=dev)
        self.alpha = cfg["dt"] / cfg["tau"]
        self.noise = cfg["rec_noise"]
        self.n = W.shape[0]
        self.bias = cfg.get("bias", 0.0)   # tonic drive: spontaneous activity that inhibition can modulate

    @torch.no_grad()
    def run(self, trials, noise_seed, batch=512, readout_idx=None):
        """Mean rate over each trial's decision period (n_trials, n_readout) + activity stats."""
        obs, mask = trials["obs"], trials["mask"]
        out, sat, act = [], 0.0, 0.0
        g = torch.Generator(device=self.dev).manual_seed(noise_seed)
        for s in range(0, len(obs), batch):
            o = torch.tensor(obs[s:s + batch], device=self.dev)
            m = torch.tensor(mask[s:s + batch], device=self.dev)
            B, T, D = o.shape
            x = torch.full((B, self.n), self.bias, device=self.dev)
            acc = torch.zeros(B, self.n, device=self.dev)
            for t in range(T):
                r = torch.relu(torch.tanh(x))
                drive = r @ self.W.T + o[:, t] @ self.Win[:, :D].T + self.bias
                xi = torch.randn(B, self.n, generator=g, device=self.dev)
                x = x + self.alpha * (-x + drive) + self.noise * np.sqrt(self.alpha) * xi
                r = torch.relu(torch.tanh(x))
                acc += r * m[:, t:t + 1]
                sat += float((r > 0.95).float().mean()) / T
                act += float(r.mean()) / T
            feats = acc / m.sum(1, keepdim=True).clamp(min=1)
            out.append((feats if readout_idx is None else feats[:, readout_idx]).cpu().numpy())
        nb = int(np.ceil(len(obs) / batch))
        return np.concatenate(out), {"mean_rate": act / nb, "frac_saturated": sat / nb}

    @torch.no_grad()
    def trajectory(self, obs, noise_seed, readout_idx):
        """Full readout-pool rate trajectories (B, T, n_readout) for continuous-time tasks."""
        g = torch.Generator(device=self.dev).manual_seed(noise_seed)
        o = torch.tensor(obs, device=self.dev)
        B, T, D = o.shape
        ro = torch.tensor(readout_idx, device=self.dev)
        x = torch.full((B, self.n), self.bias, device=self.dev)
        out = torch.empty(B, T, len(readout_idx), device=self.dev)
        for t in range(T):
            r = torch.relu(torch.tanh(x))
            drive = r @ self.W.T + o[:, t] @ self.Win[:, :D].T + self.bias
            x = x + self.alpha * (-x + drive) + self.noise * np.sqrt(self.alpha) * torch.randn(B, self.n, generator=g, device=self.dev)
            out[:, t] = torch.relu(torch.tanh(x))[:, ro]
        return out.cpu().numpy()


# ---------------- readout ----------------
def _standardize(Xtr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return mu, np.where(sd > 1e-6, sd, np.inf)   # constant features carry nothing; zero them


def ridge_fit_predict(Xtr, ytr, Xte, n_classes, lam):
    mu, sd = _standardize(Xtr)
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    Y = np.eye(n_classes)[ytr]
    if A.shape[0] < A.shape[1]:   # dual form for few trials
        coef = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(len(A)), Y)
    else:
        coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
    scores = np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ coef
    if not (np.isfinite(coef).all() and np.isfinite(scores).all()):
        raise FloatingPointError("non-finite ridge readout")
    return scores.argmax(1)


def cv_lambda(X, y, n_classes, lambdas, folds=4, seed=0):
    """Same rule for every network: lambda with best k-fold accuracy on the training pool."""
    idx = np.random.default_rng(seed).permutation(len(X))
    parts = np.array_split(idx, folds)
    acc = []
    for lam in lambdas:
        a = [np.mean(ridge_fit_predict(X[np.setdiff1d(idx, te)], y[np.setdiff1d(idx, te)], X[te], n_classes, lam) == y[te])
             for te in parts]
        acc.append(np.mean(a))
    return float(lambdas[int(np.argmax(acc))]), [float(a) for a in acc]


def memory_capacity(states, u, washout, n_train, n_val, max_lag, lambdas):
    """Jaeger memory capacity: sum over lags of test r^2 for linear recall of u(t - lag).

    states (B, T, n) from independent input sequences u (B, T). Sequences [0, n_train) fit,
    [n_train, n_train + n_val) choose lambda per lag, the rest test. One SVD serves every lag.
    """
    B, T, n = states.shape
    X = states[:, washout:, :]
    mu, sd = _standardize(X[:n_train].reshape(-1, n))
    Z = np.nan_to_num((X - mu) / sd)
    tr, va, te = Z[:n_train].reshape(-1, n), Z[n_train:n_train + n_val].reshape(-1, n), Z[n_train + n_val:].reshape(-1, n)
    U, sv, Vt = np.linalg.svd(tr, full_matrices=False)
    per_lag = []
    for lag in range(1, max_lag + 1):
        y = u[:, washout - lag:T - lag]
        ytr, yva, yte = y[:n_train].ravel(), y[n_train:n_train + n_val].ravel(), y[n_train + n_val:].ravel()
        m = ytr.mean()
        uty = U.T @ (ytr - m)
        best = None
        for lam in lambdas:
            coef = Vt.T @ (sv / (sv ** 2 + lam) * uty)
            r2 = np.corrcoef(va @ coef + m, yva)[0, 1] ** 2
            if best is None or r2 > best[0]:
                best = (r2, coef)
        pred = te @ best[1] + m
        r2 = np.corrcoef(pred, yte)[0, 1] ** 2 if pred.std() > 0 else 0.0
        per_lag.append(float(np.nan_to_num(r2)))
    return float(sum(per_lag)), per_lag


def learning_curve(F_train, y_train, F_test, y_test, n_classes, grid, seeds, lam):
    """Held-out accuracy vs number of training trials, one row per readout seed."""
    curves = []
    for s in seeds:
        perm = np.random.default_rng(s).permutation(len(F_train))
        curves.append([float((ridge_fit_predict(F_train[perm[:k]], y_train[perm[:k]], F_test, n_classes, lam) == y_test).mean())
                       for k in grid])
    return np.array(curves)


def summarize_curve(curve, grid, criterion):
    mean = curve.mean(0)
    hit = [next((k for k, a in zip(grid, row) if a >= criterion), None) for row in curve]
    return {"auc_log2": float(curve.mean()),            # mean accuracy over the log2-spaced grid
            "final": float(mean[-1]), "final_per_seed": curve[:, -1].tolist(),
            "trials_to_criterion": hit, "censored": int(sum(h is None for h in hit)),
            "curve_mean": mean.tolist()}


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, time.time() - t
