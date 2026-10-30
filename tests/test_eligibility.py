"""Sutton & Barto's 19-state random walk (Ch. 7 Fig. 7.2 / Ch. 12 Fig. 12.3): tabular TD(lambda)
prediction should converge to the known true values V(s) = (s-10)/10 for s=1..19 (undiscounted,
symmetric random walk, terminal reward -1 on the left, +1 on the right, 0 elsewhere). Pure correctness
check of src/mcns_nulls/eligibility.py's TD(lambda) machinery -- no connectome, no environment suite.
"""
import numpy as np

from mcns_nulls.eligibility import TDLambdaCritic

N_STATES = 19  # non-terminal states, numbered 1..19 in the book; 0-indexed here as 0..18


def _run_episode(rng, critic):
    s = N_STATES // 2  # start in the middle state (book's "state 10")
    eye = np.eye(N_STATES)
    while True:
        feat = eye[s]
        s_next = s + (1 if rng.random() < 0.5 else -1)
        if s_next < 0:
            critic.step(feat, -1.0, np.zeros(N_STATES), done=True)
            return
        if s_next >= N_STATES:
            critic.step(feat, 1.0, np.zeros(N_STATES), done=True)
            return
        critic.step(feat, 0.0, eye[s_next], done=False)
        s = s_next


def test_td_lambda_converges_to_true_values():
    # Constant step-size TD doesn't converge to zero error, it settles into a noise floor around the
    # true values (visible even in the book's own Fig. 12.3 RMS-error-vs-alpha curves) -- so this
    # checks RMS error against a tuned-empirically noise floor, not exact convergence.
    rng = np.random.default_rng(0)
    critic = TDLambdaCritic(n_features=N_STATES, alpha=0.005, gamma=1.0, lam=0.9)
    for _ in range(8000):
        critic.reset_episode()
        _run_episode(rng, critic)
    true_values = (np.arange(1, N_STATES + 1) - 10) / 10.0
    rms = float(np.sqrt(np.mean((critic.w - true_values) ** 2)))
    assert rms < 0.06


def test_higher_lambda_converges_faster_on_this_task():
    """Ch. 12's whole point: intermediate/high lambda (more bootstrapping across the trace) should beat
    lambda=0 (plain TD(0)) in RMS error after a fixed, small number of episodes on this task."""
    def rms_after(lam, n_episodes=200, seed=1):
        rng = np.random.default_rng(seed)
        critic = TDLambdaCritic(n_features=N_STATES, alpha=0.02, gamma=1.0, lam=lam)
        for _ in range(n_episodes):
            critic.reset_episode()
            _run_episode(rng, critic)
        true_values = (np.arange(1, N_STATES + 1) - 10) / 10.0
        return float(np.sqrt(np.mean((critic.w - true_values) ** 2)))

    assert rms_after(lam=0.9) < rms_after(lam=0.0)
