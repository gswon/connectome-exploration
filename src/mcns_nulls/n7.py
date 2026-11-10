"""N7: spectrum-matched, type-preserving null on a subcircuit (Metropolis over target swaps).

Moves are the ladder-(c) swaps restricted to the subcircuit's internal effective edges: a->b, c->d
becomes a->d, c->b for two edges of equal weight and source sign that share the source type or the
current target type, with no duplicates or autapses. Every neuron's in/out degree, in/out strength by
sign (so S_in exactly) and every (sign, pre type, post type) count and weight multiset are kept.

A Metropolis step proposes a batch of `batch` valid swaps (applied in sequence) and accepts the batch
with probability min(1, exp(-dE / T)), where
    E(W') = SW2(spec W', spec W) / R0 + beta * sum_{k<=K} |lambda'_k - lambda_k|^2 / (K R0^2),
SW2 = sliced 2-Wasserstein distance between the eigenvalue clouds (exact W2 is reported at
checkpoints), the outlier term matches the K largest-|lambda| reference eigenvalues by optimal
assignment, and R0 is the reference circular-law radius. Swaps are self-inverse and partners are
drawn uniformly, so the batch proposal is (to the extent partner groups do not change within a batch)
symmetric. T is tuned during burn-in toward the target acceptance rate, then frozen.
The `unconstrained` chain runs the identical proposals and accepts every valid batch: it is level (c)
inside the subcircuit, and the comparison isolates the effect of the spectral constraint.
"""
from __future__ import annotations

import time

import numpy as np

from .spectral import circular_radius, outlier_error, sliced_w2, wasserstein2
from .subcircuit import INH_GAIN, internal_edges, local_index


class SubSwap:
    def __init__(self, G, mask, seed, level="c"):
        self.level = level
        self.rng = np.random.default_rng(seed)
        self.idx, self.loc = local_index(mask)
        e = internal_edges(G, mask)
        self.n = len(self.idx)
        self.s = self.loc[G["src"][e]]
        self.d = self.loc[G["dst"][e]].copy()
        self.d0 = self.d.copy()
        self.w = G["w"][e].astype(np.int64)
        sc = G["sign_class"][G["src"][e]]
        self.val = np.where(sc == 0, 1.0, np.where(sc == 1, -INH_GAIN, 0.0)) * self.w
        self.typ = G["type_code"][self.idx]
        key = self.w * 3 + sc
        self.groups = {}
        for i, k in enumerate(key):
            self.groups.setdefault(int(k), []).append(i)
        self.groups = {k: np.array(v) for k, v in self.groups.items()}
        self.key = key
        self.exists = set((self.s * self.n + self.d).tolist())
        self.W = np.zeros((self.n, self.n))
        np.add.at(self.W, (self.d, self.s), self.val)
        self.native_keys = set(self.exists)

    def propose(self):
        """One valid type-preserving swap (e1, e2) or None."""
        e1 = int(self.rng.integers(len(self.s)))
        if self.level == "a":       # degree only: any partner (weights are permuted separately afterwards)
            e2 = int(self.rng.integers(len(self.s)))
            a, b, c, d = self.s[e1], self.d[e1], self.s[e2], self.d[e2]
            if e1 == e2 or a == c or b == d or a == d or c == b:
                return None
            if a * self.n + d in self.exists or c * self.n + b in self.exists:
                return None
            return e1, e2
        g = self.groups[int(self.key[e1])]
        if len(g) < 2:
            return None
        if self.level == "b":
            cand = g
        elif self.rng.random() < 0.5:
            cand = g[self.typ[self.s[g]] == self.typ[self.s[e1]]]
        else:
            cand = g[self.typ[self.d[g]] == self.typ[self.d[e1]]]
        if len(cand) < 2:
            return None
        e2 = int(cand[self.rng.integers(len(cand))])
        a, b, c, d = self.s[e1], self.d[e1], self.s[e2], self.d[e2]
        if e1 == e2 or a == c or b == d or a == d or c == b:
            return None
        if a * self.n + d in self.exists or c * self.n + b in self.exists:
            return None
        return e1, e2

    def apply(self, e1, e2):
        a, b, c, d = self.s[e1], self.d[e1], self.s[e2], self.d[e2]
        v1, v2 = self.val[e1], self.val[e2]   # level "a" swaps can pair different weights: W tracks each edge's own value
        self.W[b, a] -= v1; self.W[d, a] += v1
        self.W[d, c] -= v2; self.W[b, c] += v2
        self.exists -= {a * self.n + b, c * self.n + d}
        self.exists |= {a * self.n + d, c * self.n + b}
        self.d[e1], self.d[e2] = d, b

    def jaccard(self):
        s = len(self.exists & self.native_keys)
        return s / (2 * len(self.exists) - s)

    def global_edges(self, G, mask):
        """(src, dst, w) of the current internal edges in global ids."""
        return self.idx[self.s], self.idx[self.d], self.w.astype(G["w"].dtype)


def run_chain(G, mask, seed, steps, batch, constrained=True, K=10, beta=1.0, target_acc=0.3,
              burn_frac=0.2, checkpoint=25, log=print, level="c"):
    st = SubSwap(G, mask, seed, level)
    lam0 = np.linalg.eigvals(st.W)
    R0 = circular_radius(st.W)

    def energy(lam):
        return sliced_w2(lam, lam0) / R0 + beta * outlier_error(lam, lam0, K) / (K * R0 ** 2)

    E = 0.0
    T = None
    acc_hist, traj = [], []
    t0 = time.time()
    for step in range(1, steps + 1):
        done = []
        tries = 0
        while len(done) < batch and tries < batch * 50:
            tries += 1
            p = st.propose()
            if p is not None:
                st.apply(*p)
                done.append(p)
        if not constrained:
            accept = True
            lam = None
        else:
            lam = np.linalg.eigvals(st.W)
            E_new = energy(lam)
            dE = E_new - E
            if T is None:
                T = max(abs(dE), 1e-6)            # initial temperature: first proposal's scale
            accept = dE <= 0 or st.rng.random() < np.exp(-dE / T)
            if accept:
                E = E_new
            else:
                for e1, e2 in reversed(done):     # undo: swaps are self-inverse
                    st.apply(e1, e2)
            acc_hist.append(accept)
            if step <= burn_frac * steps and step % 10 == 0:
                a = np.mean(acc_hist[-10:])
                T *= np.exp(1.5 * (target_acc - a))   # Robbins-Monro style temperature adaptation
        if step % checkpoint == 0 or step == steps:
            lam = np.linalg.eigvals(st.W) if lam is None or not accept else lam
            rec = {"step": step, "swaps_attempted": step * batch, "jaccard": st.jaccard(),
                   "sw2": sliced_w2(lam, lam0) / R0, "w2": wasserstein2(lam, lam0) / R0,
                   "outlier_err": outlier_error(lam, lam0, K) / (K * R0 ** 2),
                   "radius_ratio": float(np.abs(lam).max() / np.abs(lam0).max()),
                   "acc_rate": float(np.mean(acc_hist[-checkpoint:])) if acc_hist else 1.0,
                   "T": T, "elapsed_s": round(time.time() - t0, 1)}
            traj.append(rec)
            log(rec)
    return st, traj, lam0
