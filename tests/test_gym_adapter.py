"""GymnasiumActor round-trips obs/action shapes and produces a finite gradient, for one Discrete env
(CartPole-v1) and one Box env (MountainCarContinuous-v0), against a tiny synthetic connectome -- no
real connectome data needed, same tiny-graph style as tests/test_conncore.py.
"""
import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import pytest

from mcns_nulls import conncore_jax as cc
from mcns_nulls.gym_adapter import GymnasiumActor, default_input_output_neurons, encode_obs, make_env, obs_dim


def _tiny_edges_and_params(n=20, m=60, seed=0):
    rng = np.random.default_rng(seed)
    cand = list(zip(rng.integers(0, n, m * 2).tolist(), rng.integers(0, n, m * 2).tolist()))
    pairs = list(dict.fromkeys((s, d) for s, d in cand if s != d))[:m]
    src = np.array([p[0] for p in pairs], np.int32)
    dst = np.array([p[1] for p in pairs], np.int32)
    weight = rng.integers(1, 40, len(pairs)).astype(np.float32)
    nt = rng.integers(0, 8, n).astype(np.int32)
    edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                      pre_factor=jnp.asarray(cc.pre_factor(nt)), n_nodes=n)
    params = cc.Params(a=jnp.full(n, 1.0), theta=jnp.full(n, 0.1), tau=jnp.full(n, 20.0),
                        rmax=jnp.full(n, 10.0), sensory=jnp.zeros(n, bool))
    return edges, params, rng


def _round_trip(env, n=20):
    edges, params, rng = _tiny_edges_and_params(n=n)
    obs, _ = env.reset(seed=0)
    in_idx, out_idx = default_input_output_neurons(n, rng)
    actor = GymnasiumActor(edges=edges, params=params, input_neurons=in_idx, output_neurons=out_idx,
                            obs_space=env.observation_space, action_space=env.action_space, k_steps=3)
    gains = jnp.ones(n)
    state0 = actor.init_state()
    action, grad_log_pi, new_state = actor.act(obs, state0, gains)

    assert env.action_space.contains(action)
    assert grad_log_pi.shape == (n,)
    assert np.all(np.isfinite(grad_log_pi))
    # new_state is a real update, not a no-op / NaN
    assert all(np.all(np.isfinite(np.asarray(x))) for x in new_state)
    env.close()


@pytest.mark.parametrize("env_name,n", [("gym:CartPole-v1", 20), ("gym:MountainCarContinuous-v0", 20)])
def test_actor_round_trips_obs_and_action(env_name, n):
    _round_trip(make_env(env_name), n=n)


def test_neurogym_suite_prefix_resolves():
    env = make_env("neurogym:PerceptualDecisionMaking-v0")
    obs, _ = env.reset()
    assert obs is not None
    env.close()


def test_vizdoom_suite_prefix_resolves(monkeypatch):
    """VizDoom's Dict({'screen': image, 'gamevariables': ...}) observation space exercises
    gym_adapter.encode_obs's Dict-flattening path -- the other two tests only cover Discrete/Box.
    Headless: SDL_VIDEODRIVER=dummy, no X11/display needed (confirmed working on this VM). Basic-v1 is
    kept as the cheap compatibility check; VizdoomDefendCenter-v1 (real survival gameplay, the "play the
    game" default) is covered separately below since it exercises a different code path (see
    test_encode_obs_normalizes_and_downsamples_large_image_observations)."""
    pytest.importorskip("vizdoom")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    _round_trip(make_env("vizdoom:VizdoomBasic-v1"), n=20)


def test_encode_obs_normalizes_and_downsamples_large_image_observations(monkeypatch):
    """Regression test for a real bug: VizDoom's raw uint8 screen (0-255, 230,400 dims flattened)
    overflowed the linear critic's weights to NaN within 2-3 episodes of real training (see
    eligibility.TDLambdaCritic's value_bound and gym_adapter._downsample_hw docstrings for the full
    diagnosis). Checks: (1) encode_obs's output is finite and roughly unit-scaled, not raw 0-255 pixel
    values; (2) it's been downsampled, not the full 230,402-dim flatten; (3) obs_dim() -- used to size
    GymnasiumActor.w_in -- agrees with encode_obs's actual output length (the two drifting apart would
    silently break the matrix multiply in GymnasiumActor._ext)."""
    pytest.importorskip("vizdoom")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = make_env("vizdoom:VizdoomDefendCenter-v1")
    obs, _ = env.reset(seed=0)
    v = encode_obs(obs, env.observation_space)
    env.close()

    assert np.all(np.isfinite(v))
    # the vast majority of dims are normalized screen pixels (~[0,1]); a couple raw gamevariable dims
    # (e.g. health up to 100) are excluded from normalization on purpose (unbounded-sentinel dims, see
    # _flatten_obs's docstring) -- median catches "pixels are normalized" without tripping on those.
    assert np.median(np.abs(v)) <= 10.0
    assert v.shape[0] < 4096  # genuinely downsampled from the raw ~230,402-dim observation
    assert v.shape[0] == obs_dim(env.observation_space)
