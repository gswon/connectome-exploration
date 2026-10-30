"""Online actor-critic with eligibility traces (Sutton & Barto Ch. 13.5-13.6), connectome as the actor.

Critic: a plain linear TD(lambda) value function over the raw observation (mcns_nulls.eligibility.
TDLambdaCritic) -- deliberately NOT connectome-based, so the critic/actor split stays as clean as the
book's own diagrams. Actor: the connectome's per-neuron gain vector (mcns_nulls.gym_adapter.
GymnasiumActor + mcns_nulls.eligibility.EligibilityActor), updated by the SAME TD error the critic
computes each step -- the shared-delta actor-critic loop from Ch. 13.5's pseudocode box, verbatim in
structure. No BPTT anywhere: see gym_adapter.py's docstring for why.

Training is epoch-structured: `run(epochs=E, episodes_per_epoch=K, checkpoint_dir=...)` saves a
checkpoint after every epoch (gain_actor.theta, critic.w, and the actor's w_in/w_out projections -- see
save_checkpoint/load_checkpoint), and `resume_from=<checkpoint>` continues training from a saved one
instead of starting fresh. Checkpoint loading constructs a brand-new GymnasiumActor with the loaded
arrays passed into the constructor (never mutates a live one) -- see gym_adapter.py's GymnasiumActor
docstring for why that matters (JAX bakes closed-over w_in/w_out into the compiled JIT graph as
constants at first trace; mutating them afterward would silently be ignored).
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import jax.numpy as jnp
import numpy as np

from mcns_nulls import conncore_jax as cc
from mcns_nulls.eligibility import EligibilityActor, TDLambdaCritic
from mcns_nulls.gym_adapter import GymnasiumActor, default_input_output_neurons, encode_obs, make_env, obs_dim

LOG_FIELDS = ["epoch", "episode", "steps", "total_reward", "mean_abs_td_error", "gain_mean", "gain_min",
              "gain_max", "gain_std", "seconds", "cumulative_seconds"]


@dataclass
class EpisodeLog:
    epoch: int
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


def _tiny_net(seed: int):
    """The non-CX fallback graph (40 random neurons) -- fast smoke-test scale, same shape every call."""
    rng = np.random.default_rng(seed)
    n = 40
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
    return edges, params, {"n_nodes": n}


def _cx_net(seed: int, theta: float):
    """The CX circuit (2,950 neurons, 439,500 edges -- networks.load_net("circuit:CX", cfg)).

    theta=0.1 is not arbitrary: the original default (0.5, with 16 random input/output neurons) produced
    a network where only ~1 of 2,950 neurons ever became active, and 16 randomly-picked output neurons
    essentially never included it -- grad_log_pi was *exactly* zero every single step (verified; gains
    never moved in a real 400-episode run before this fix). At theta=0.1 with 256 input/output neurons
    (set by the caller), ~60-180 neurons are typically active and the output readout gets real signal."""
    from mcns_nulls.graph import load_config
    from mcns_nulls.networks import load_net

    cfg = load_config()
    net = load_net("circuit:CX", cfg)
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
    return edges, params, {"n_nodes": net.n, "n_edges": len(net.src)}


def build_actor(env, use_cx_circuit: bool = True, k_steps: int = 10, seed: int = 0, theta: float = 0.1,
                 n_in: int = 256, n_out: int = 256, restore: Optional[dict] = None) -> tuple[GymnasiumActor, dict]:
    """Constructs a fresh GymnasiumActor, or -- if `restore` is given (a dict from load_checkpoint) --
    one whose input/output neurons and w_in/w_out projections come from the checkpoint instead of being
    freshly randomized. Always a *new* actor object (never mutates one), per the JIT-closure note above."""
    edges, params, meta = _cx_net(seed, theta) if use_cx_circuit else _tiny_net(seed)
    n = meta["n_nodes"]
    if restore is not None:
        in_idx, out_idx = np.asarray(restore["input_neurons"]), np.asarray(restore["output_neurons"])
        w_in, w_out = jnp.asarray(restore["w_in"]), jnp.asarray(restore["w_out"])
    else:
        rng = np.random.default_rng(seed)
        n_io = (n_in, n_out) if use_cx_circuit else (8, 8)
        in_idx, out_idx = default_input_output_neurons(n, rng, n_in=n_io[0], n_out=n_io[1])
        w_in = w_out = None
    actor = GymnasiumActor(edges=edges, params=params, input_neurons=in_idx, output_neurons=out_idx,
                            obs_space=env.observation_space, action_space=env.action_space,
                            k_steps=k_steps, seed=seed, w_in=w_in, w_out=w_out)
    return actor, meta


# Backwards-compatible alias (pre-refactor name).
def build_cx_actor(k_steps: int = 10, seed: int = 0, n_in: int = 256, n_out: int = 256,
                    theta: float = 0.1, env=None) -> tuple[GymnasiumActor, dict]:
    return build_actor(env, use_cx_circuit=True, k_steps=k_steps, seed=seed, theta=theta, n_in=n_in, n_out=n_out)


def save_checkpoint(path: Path, actor: GymnasiumActor, gain_actor: EligibilityActor, critic: TDLambdaCritic,
                     meta: dict) -> None:
    """Writes `<path>.npz` (gain_actor.theta, critic.w, actor.w_in/w_out/input_neurons/output_neurons)
    and `<path>.json` (everything needed to reconstruct the actor/critic shapes before loading the
    arrays back in: env, seed, k_steps, use_cx_circuit, hyperparams, epoch/episode counters)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"),
              gain_theta=gain_actor.theta, critic_w=critic.w,
              w_in=np.asarray(actor.w_in), w_out=np.asarray(actor.w_out),
              input_neurons=actor.input_neurons, output_neurons=actor.output_neurons)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def load_checkpoint(path: Path) -> dict:
    """Returns {gain_theta, critic_w, w_in, w_out, input_neurons, output_neurons, meta}."""
    path = Path(path)
    npz = np.load(path.with_suffix(".npz"))
    meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
    return {**{k: npz[k] for k in ("gain_theta", "critic_w", "w_in", "w_out", "input_neurons", "output_neurons")},
            "meta": meta}


def run(env_name: str, epochs: int = 1, episodes_per_epoch: int = 50, k_steps: int = 10, seed: int = 0,
        alpha_critic: float = 0.01, alpha_actor: float = 0.05, gamma: float = 0.99, lam: float = 0.9,
        gain_bounds: tuple[float, float] = (0.05, 5.0), max_steps: int = 500,
        use_cx_circuit: bool = True, verbose: bool = True,
        log_path: Optional[Path] = None, checkpoint_dir: Optional[Path] = None,
        resume_from: Optional[Path] = None) -> list[EpisodeLog]:
    """`log_path`, if given, gets one CSV row per episode (LOG_FIELDS), flushed as training proceeds (so
    a long run's progress is inspectable before it finishes, and survives an interrupted run).
    `checkpoint_dir`, if given, gets `epoch_%04d.{npz,json}` written after every epoch, plus a `latest`
    copy. `resume_from`, if given, loads that checkpoint and continues training from its saved gains/
    critic weights/projections instead of starting fresh; episode/epoch counters continue from where the
    checkpoint left off (read from its `meta.json`)."""
    env = make_env(env_name)
    restore = load_checkpoint(resume_from) if resume_from is not None else None
    actor, net_meta = build_actor(env, use_cx_circuit=use_cx_circuit, k_steps=k_steps, seed=seed, restore=restore)
    if verbose:
        kind = "CX circuit" if use_cx_circuit else "tiny synthetic net"
        print(f"actor: {kind}, n_nodes={net_meta['n_nodes']}" + (f" n_edges={net_meta['n_edges']}" if "n_edges" in net_meta else ""))

    n_nodes = actor.n_nodes
    critic = TDLambdaCritic(n_features=obs_dim(env.observation_space), alpha=alpha_critic, gamma=gamma, lam=lam)
    gain_actor = EligibilityActor(n_params=n_nodes, alpha=alpha_actor, gamma=gamma, lam=lam,
                                   theta0=np.ones(n_nodes))
    start_epoch, start_episode = 0, 0
    if restore is not None:
        critic.w = np.asarray(restore["critic_w"], dtype=float)
        gain_actor.theta = np.asarray(restore["gain_theta"], dtype=float)
        start_epoch = int(restore["meta"].get("epoch", -1)) + 1
        start_episode = int(restore["meta"].get("episode", -1)) + 1
        if verbose:
            print(f"resumed from {resume_from}: epoch {start_epoch}, episode {start_episode}, "
                  f"gain range {gain_actor.theta.min():.3f}-{gain_actor.theta.max():.3f}")

    writer = csv_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not log_path.exists() or restore is None
        csv_file = open(log_path, "w" if new_file else "a", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()

    logs, cumulative, ep_counter = [], 0.0, start_episode
    for epoch in range(start_epoch, start_epoch + epochs):
        for i_in_epoch in range(episodes_per_epoch):
            ep = ep_counter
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
            entry = EpisodeLog(epoch, ep, steps, total_reward, float(np.mean(abs_deltas)) if abs_deltas else 0.0,
                                float(gain_actor.theta.mean()), float(gain_actor.theta.min()),
                                float(gain_actor.theta.max()), float(gain_actor.theta.std()), seconds, cumulative)
            logs.append(entry)
            if writer is not None:
                writer.writerow(asdict(entry))
                csv_file.flush()
            if verbose and (ep_counter % max(1, episodes_per_epoch // 5) == 0 or i_in_epoch == episodes_per_epoch - 1):
                recent = logs[-10:]
                print(f"epoch {epoch:3d}  episode {ep:4d}  steps={steps:4d}  return={total_reward:8.2f}  "
                      f"mean_return(last {len(recent)})={np.mean([l.total_reward for l in recent]):8.2f}  "
                      f"mean|td_error|={entry.mean_abs_td_error:.3f}  "
                      f"gain[mean/min/max]={entry.gain_mean:.3f}/{entry.gain_min:.3f}/{entry.gain_max:.3f}  "
                      f"{entry.seconds:.2f}s")
            ep_counter += 1
        if checkpoint_dir is not None:
            ckpt_meta = {"env": env_name, "seed": seed, "k_steps": k_steps, "use_cx_circuit": use_cx_circuit,
                         "alpha_critic": alpha_critic, "alpha_actor": alpha_actor, "gamma": gamma, "lam": lam,
                         "gain_bounds": list(gain_bounds), "epoch": epoch, "episode": ep_counter - 1,
                         "mean_return_this_epoch": float(np.mean([l.total_reward for l in logs[-episodes_per_epoch:]]))}
            checkpoint_dir = Path(checkpoint_dir)
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:04d}", actor, gain_actor, critic, ckpt_meta)
            save_checkpoint(checkpoint_dir / "latest", actor, gain_actor, critic, ckpt_meta)
            if verbose:
                print(f"checkpoint saved: {checkpoint_dir / f'epoch_{epoch:04d}'}.npz")
    if csv_file is not None:
        csv_file.close()
    env.close()
    return logs
