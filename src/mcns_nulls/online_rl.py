"""Online actor-critic with eligibility traces (Sutton & Barto Ch. 13.5-13.6), connectome as the actor.

Critic: a plain linear TD(lambda) value function over the raw observation (mcns_nulls.eligibility.
TDLambdaCritic) -- deliberately NOT connectome-based, so the critic/actor split stays as clean as the
book's own diagrams. Actor: the connectome's per-neuron gain vector (mcns_nulls.gym_adapter.
GymnasiumActor + mcns_nulls.eligibility.EligibilityActor), updated by the SAME TD error the critic
computes each step -- the shared-delta actor-critic loop from Ch. 13.5's pseudocode box, verbatim in
structure. No BPTT anywhere: see gym_adapter.py's docstring for why.
"""
from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from mcns_nulls import conncore_jax as cc
from mcns_nulls.eligibility import EligibilityActor, TDLambdaCritic
from mcns_nulls.gym_adapter import GymnasiumActor, default_input_output_neurons, encode_obs, make_env, obs_dim

LOG_FIELDS = ["episode", "steps", "total_reward", "mean_abs_td_error", "gain_mean", "gain_min",
              "gain_max", "gain_std", "seconds", "cumulative_seconds"]


@dataclass
class EpisodeLog:
    episode: int
    steps: int
    total_reward: float
    mean_abs_td_error: float
    gain_mean: float
    gain_min: float
    gain_max: float
    gain_std: float
    seconds: float
    cumulative_seconds: float


def build_cx_actor(k_steps: int = 10, seed: int = 0, n_in: int = 256, n_out: int = 256,
                    theta: float = 0.1, env=None) -> tuple[GymnasiumActor, dict]:
    """The CX circuit (2,950 neurons, 439,500 edges -- networks.load_net("circuit:CX", cfg)), wrapped
    for a given already-constructed env. Reuses conncore_jax's Params/Edges machinery; CX has no
    null/shuffle use case so conncore_jax.build_edges's mask/kind logic isn't needed here.

    n_in/n_out=256 and theta=0.1 are not arbitrary: the original defaults (16/16, theta=0.5) produced a
    network where only ~1 of 2,950 neurons ever became active, and 16 randomly-picked output neurons
    essentially never included it -- `grad_log_pi` was *exactly* zero every single step (verified; gains
    never moved in a real 400-episode run before this fix). At n_in/n_out=256 and theta=0.1, ~60-180
    neurons are typically active and the output readout gets real gradient signal."""
    from mcns_nulls.graph import load_config
    from mcns_nulls.networks import load_net

    cfg = load_config()
    net = load_net("circuit:CX", cfg)
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    # net.node_sign indexes net.sign_names (graph.py's config-driven 4-way E/I/M/U bucket), not the raw
    # NT code 0-7 conncore_jax.load_browser_edges() uses for the full browser graph (that distinction
    # mattered there because DA/5HT/OA collapse to one "M" sign in this 4-way bucket). For CX, map each
    # sign letter directly: E -> excitatory, I -> inhibitory, M/U -> default to excitatory (modulatory
    # default sign in ratenet.js, since there's no separate `modulatorySign` concept at this bucket level).
    sign_value = {"E": 1.0, "I": -1.0, "M": 1.0, "U": 1.0}
    pf = np.array([sign_value[s] for s in net.sign_names], np.float32)[net.node_sign] * cc.B_SCALE
    edges = cc.Edges(src=jnp.asarray(net.src), dst=jnp.asarray(net.dst), weight=jnp.asarray(net.weight.astype(np.float32)),
                      pre_factor=jnp.asarray(pf), n_nodes=net.n)
    params = cc.Params(a=jnp.ones(net.n), theta=jnp.full(net.n, theta), tau=jnp.full(net.n, 20.0),
                        rmax=jnp.full(net.n, 20.0), sensory=jnp.zeros(net.n, bool))
    in_idx, out_idx = default_input_output_neurons(net.n, rng, n_in=n_in, n_out=n_out)
    actor = GymnasiumActor(edges=edges, params=params, input_neurons=in_idx, output_neurons=out_idx,
                            obs_space=env.observation_space, action_space=env.action_space,
                            k_steps=k_steps, seed=seed)
    return actor, {"n_nodes": net.n, "n_edges": len(net.src)}


def run(env_name: str, episodes: int = 50, k_steps: int = 10, seed: int = 0,
        alpha_critic: float = 0.01, alpha_actor: float = 0.05, gamma: float = 0.99, lam: float = 0.9,
        gain_bounds: tuple[float, float] = (0.05, 5.0), max_steps: int = 500,
        use_cx_circuit: bool = True, verbose: bool = True,
        log_path: Optional[Path] = None) -> list[EpisodeLog]:
    """`log_path`, if given, gets one CSV row per episode (LOG_FIELDS), flushed as training proceeds
    (so a long run's progress is inspectable before it finishes, and survives an interrupted run)."""
    env = make_env(env_name)
    if use_cx_circuit:
        actor, meta = build_cx_actor(k_steps=k_steps, seed=seed, env=env)
        if verbose:
            print(f"actor: CX circuit, n_nodes={meta['n_nodes']} n_edges={meta['n_edges']}")
    else:
        rng = np.random.default_rng(seed)
        n = 40
        import jax.numpy as jnp
        cand = list(zip(rng.integers(0, n, 400).tolist(), rng.integers(0, n, 400).tolist()))
        pairs = list(dict.fromkeys((s, d) for s, d in cand if s != d))[:150]
        src = np.array([p[0] for p in pairs], np.int32)
        dst = np.array([p[1] for p in pairs], np.int32)
        weight = rng.integers(1, 40, len(pairs)).astype(np.float32)
        nt = rng.integers(0, 8, n).astype(np.int32)
        edges = cc.Edges(src=jnp.asarray(src), dst=jnp.asarray(dst), weight=jnp.asarray(weight),
                          pre_factor=jnp.asarray(cc.pre_factor(nt)), n_nodes=n)
        params = cc.Params(a=jnp.ones(n), theta=jnp.full(n, 0.2), tau=jnp.full(n, 20.0),
                            rmax=jnp.full(n, 10.0), sensory=jnp.zeros(n, bool))
        in_idx, out_idx = default_input_output_neurons(n, rng)
        actor = GymnasiumActor(edges=edges, params=params, input_neurons=in_idx, output_neurons=out_idx,
                                obs_space=env.observation_space, action_space=env.action_space,
                                k_steps=k_steps, seed=seed)
        meta = {"n_nodes": n}

    n_nodes = actor.n_nodes
    critic = TDLambdaCritic(n_features=obs_dim(env.observation_space), alpha=alpha_critic, gamma=gamma, lam=lam)
    gain_actor = EligibilityActor(n_params=n_nodes, alpha=alpha_actor, gamma=gamma, lam=lam,
                                   theta0=np.ones(n_nodes))

    writer = csv_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(log_path, "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=LOG_FIELDS)
        writer.writeheader()

    logs, cumulative = [], 0.0
    for ep in range(episodes):
        t0 = time.time()
        critic.reset_episode()
        gain_actor.reset_episode()
        obs, _ = env.reset(seed=seed + ep)
        feat = encode_obs(obs, env.observation_space)
        state = actor.init_state()
        total_reward, steps, done = 0.0, 0, False
        abs_deltas = []
        while not done and steps < max_steps:
            action, grad_log_pi, state = actor.act(obs, state, gain_actor.theta)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            next_feat = np.zeros_like(feat) if done else encode_obs(next_obs, env.observation_space)
            delta = critic.step(feat, float(reward), next_feat, done)
            gain_actor.step(grad_log_pi, delta)
            gain_actor.theta = np.clip(gain_actor.theta, *gain_bounds)
            abs_deltas.append(abs(delta))
            obs, feat = next_obs, next_feat
            total_reward += reward
            steps += 1
        seconds = time.time() - t0
        cumulative += seconds
        entry = EpisodeLog(ep, steps, total_reward, float(np.mean(abs_deltas)) if abs_deltas else 0.0,
                            float(gain_actor.theta.mean()), float(gain_actor.theta.min()),
                            float(gain_actor.theta.max()), float(gain_actor.theta.std()), seconds, cumulative)
        logs.append(entry)
        if writer is not None:
            writer.writerow(asdict(entry))
            csv_file.flush()
        if verbose and (ep % max(1, episodes // 10) == 0 or ep == episodes - 1):
            recent = logs[-10:]
            print(f"episode {ep:4d}  steps={steps:4d}  return={total_reward:8.2f}  "
                  f"mean_return(last {len(recent)})={np.mean([l.total_reward for l in recent]):8.2f}  "
                  f"mean|td_error|={entry.mean_abs_td_error:.3f}  "
                  f"gain[mean/min/max]={entry.gain_mean:.3f}/{entry.gain_min:.3f}/{entry.gain_max:.3f}  "
                  f"{entry.seconds:.2f}s")
    if csv_file is not None:
        csv_file.close()
    env.close()
    return logs
