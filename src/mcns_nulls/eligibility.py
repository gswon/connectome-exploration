"""Generic online TD(lambda) / eligibility-trace actor-critic update (Sutton & Barto Ch. 12-13),
independent of any specific environment or policy representation.

Plain NumPy by design: this is a per-step, per-parameter-vector update, not a batched tensor op, so
there is nothing here for JAX to vectorize or JIT. `conncore_jax.step` is the one piece that benefits
from JAX (scatter-add over millions of edges); it stays separate -- see online_rl.py for how the two
combine (one JAX forward step through the connectome per env step, then a plain NumPy critic/actor
update using the connectome's own differentiable output).

Core quantities, Ch. 12.1-12.2 / 13.5-13.6 notation:
    delta = TD error:          delta = r + gamma * (1 - done) * v(s') - v(s)          (eq. 6.5 / 12.1)
    e     = eligibility trace: e <- gamma * lambda * e + grad                          (eq. 12.5)
    theta <- theta + alpha * delta * e                                                (eq. 12.7 / 13.14)
A critic update (theta = value-function weights, grad = d v(s)/d theta) and an actor update
(theta = policy parameters, grad = d log pi(a|s) / d theta) use the exact same three functions; only
what `grad` means differs. This is Ch. 13.5-13.6's actor-critic-with-eligibility-traces algorithm.
"""
from __future__ import annotations

import numpy as np


def td_error(reward: float, gamma: float, v_next: float, v_curr: float, done: bool) -> float:
    """delta = r + gamma * (1 - done) * v(s') - v(s), Ch. 6.1 eq. 6.5 / Ch. 12.1."""
    return reward + gamma * (0.0 if done else 1.0) * v_next - v_curr


def update_trace(trace: np.ndarray, grad: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """Accumulating eligibility trace: e <- gamma*lambda*e + grad, Ch. 12.2 eq. 12.5."""
    return gamma * lam * trace + grad


def apply_update(params: np.ndarray, delta: float, trace: np.ndarray, alpha: float) -> np.ndarray:
    """theta <- theta + alpha * delta * e, Ch. 12.2 eq. 12.7 (critic) / Ch. 13.5 eq. 13.14 (actor)."""
    return params + alpha * delta * trace


class TDLambdaCritic:
    """Linear (or tabular, via one-hot features) TD(lambda) value function, Ch. 9.3-9.4 + Ch. 12.2.

    `features`/`next_features` are the state's feature vector; for a linear v(s) = w . features, the
    gradient dv/dw is just `features` itself, which is what gets traced.
    """

    def __init__(self, n_features: int, alpha: float, gamma: float, lam: float, value_bound: float = 1000.0):
        self.w = np.zeros(n_features)
        self.e = np.zeros(n_features)
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        # High-dimensional, correlated features (e.g. a downsampled VizDoom screen -- still ~1,700
        # dims after mcns_nulls.gym_adapter._downsample_hw) can make plain linear TD diverge within a
        # handful of steps: v(s)=w.features and w grow together, delta grows, so does the next w update
        # -- the classic "deadly triad" (bootstrapping + function approximation + online updates), not a
        # one-off bug, confirmed empirically on VizDoom (overflow to NaN by episode 2-3 without this
        # bound). Clipping the VALUE ESTIMATE (not the weights -- a few saturated weight components
        # wouldn't blow up a high-dim dot product the same way) keeps delta, and therefore every
        # downstream update, bounded. 1000 is generous relative to every env's actual reward scale here.
        self.value_bound = value_bound

    def value(self, features: np.ndarray) -> float:
        return float(np.clip(self.w @ features, -self.value_bound, self.value_bound))

    def reset_episode(self) -> None:
        """Eligibility traces reset at the start of each episode; weights persist (that's the learning)."""
        self.e[:] = 0.0

    def step(self, features: np.ndarray, reward: float, next_features: np.ndarray, done: bool) -> float:
        """One online update from one transition. Returns the TD error (useful as the actor's `delta`
        in an actor-critic pairing, Ch. 13.5)."""
        v_curr = self.value(features)
        v_next = 0.0 if done else self.value(next_features)
        delta = td_error(reward, self.gamma, v_next, v_curr, done)
        self.e = update_trace(self.e, features, self.gamma, self.lam)
        self.w = apply_update(self.w, delta, self.e, self.alpha)
        return delta


class EligibilityActor:
    """Generic actor-critic-with-eligibility-traces update for an arbitrary differentiable policy
    parameter vector (Ch. 13.5-13.6, eq. 13.14-13.15). `grad_log_pi` is supplied by the caller each
    step (e.g. the connectome's d(log pi(a|s))/d(gain), computed by jax.grad and converted to a plain
    NumPy array) -- this class never needs to know how that gradient was computed.
    """

    def __init__(self, n_params: int, alpha: float, gamma: float, lam: float, theta0: np.ndarray | None = None):
        self.theta = np.zeros(n_params) if theta0 is None else np.asarray(theta0, dtype=float).copy()
        self.e = np.zeros(n_params)
        self.alpha, self.gamma, self.lam = alpha, gamma, lam

    def reset_episode(self) -> None:
        self.e[:] = 0.0

    def step(self, grad_log_pi: np.ndarray, delta: float) -> np.ndarray:
        self.e = update_trace(self.e, grad_log_pi, self.gamma, self.lam)
        self.theta = apply_update(self.theta, delta, self.e, self.alpha)
        return self.theta
