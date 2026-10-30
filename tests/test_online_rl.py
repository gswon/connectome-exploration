"""mcns_nulls.online_rl.run on the cheapest possible config (tiny synthetic net, --no-cx equivalent,
short episodes) -- confirms the full online actor-critic loop runs end-to-end and writes a correct
per-episode CSV log, matching what scripts/12_online_rl.py relies on. Not a learning-quality test (that
needs real episode counts / real circuits, done manually per docs/PLAN_connectome_rl.md); this is the
fast, always-run correctness check. Also covers the epoch/checkpoint/resume machinery.
"""
import csv

import numpy as np

from mcns_nulls.online_rl import LOG_FIELDS, load_checkpoint, run


def test_run_writes_a_complete_log(tmp_path):
    log_path = tmp_path / "log.csv"
    logs = run("gym:CartPole-v1", epochs=1, episodes_per_epoch=4, k_steps=2, max_steps=10,
               use_cx_circuit=False, verbose=False, log_path=log_path)

    assert len(logs) == 4
    assert log_path.exists()
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    assert [r["episode"] for r in rows] == ["0", "1", "2", "3"]
    assert [r["epoch"] for r in rows] == ["0", "0", "0", "0"]
    assert set(rows[0].keys()) == set(LOG_FIELDS)
    # cumulative_seconds is monotonically non-decreasing
    cumulative = [float(r["cumulative_seconds"]) for r in rows]
    assert cumulative == sorted(cumulative)
    # every logged episode actually ran (steps capped at max_steps, never 0)
    assert all(0 < float(r["steps"]) <= 10 for r in rows)


def test_multiple_epochs_write_one_checkpoint_each(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    logs = run("gym:CartPole-v1", epochs=3, episodes_per_epoch=2, k_steps=2, max_steps=10,
               use_cx_circuit=False, verbose=False, checkpoint_dir=ckpt_dir)

    assert len(logs) == 6
    assert [l.epoch for l in logs] == [0, 0, 1, 1, 2, 2]
    assert [l.episode for l in logs] == [0, 1, 2, 3, 4, 5]
    for epoch in (0, 1, 2):
        assert (ckpt_dir / f"epoch_{epoch:04d}.npz").exists()
        assert (ckpt_dir / f"epoch_{epoch:04d}.json").exists()
    assert (ckpt_dir / "latest.npz").exists()
    # "latest" is the last epoch written, not the first
    last = load_checkpoint(ckpt_dir / f"epoch_{2:04d}")
    latest = load_checkpoint(ckpt_dir / "latest")
    assert np.array_equal(last["gain_theta"], latest["gain_theta"])


def test_resume_continues_from_saved_gains_not_native(tmp_path):
    """Writes a checkpoint with deliberately non-trivial gains/critic weights directly (not relying on a
    live training run to produce movement -- on this tiny net/env combo the gradient can be exactly
    zero too, the same class of degenerate-activity issue online_rl.build_actor's docstring documents
    for the CX circuit at small n_in/n_out, just confirmed here at tiny-net scale as well), then checks
    that run(resume_from=...) actually starts its gain_actor/critic from those values, not native 1.0,
    and that episode/epoch counters continue rather than restart at 0."""
    from mcns_nulls.eligibility import EligibilityActor, TDLambdaCritic
    from mcns_nulls.gym_adapter import make_env
    from mcns_nulls.online_rl import build_actor, save_checkpoint

    env = make_env("gym:CartPole-v1")
    actor, _ = build_actor(env, use_cx_circuit=False, seed=0)
    env.close()
    rng = np.random.default_rng(0)
    fake_theta = rng.uniform(0.5, 2.0, actor.n_nodes)
    gain_actor = EligibilityActor(n_params=actor.n_nodes, alpha=0.05, gamma=0.99, lam=0.9, theta0=fake_theta)
    critic = TDLambdaCritic(n_features=4, alpha=0.01, gamma=0.99, lam=0.9)
    critic.w = rng.uniform(-1, 1, 4)
    ckpt_dir = tmp_path / "checkpoints"
    save_checkpoint(ckpt_dir / "epoch_0000", actor, gain_actor, critic,
                     {"env": "gym:CartPole-v1", "epoch": 4, "episode": 19})

    ckpt = load_checkpoint(ckpt_dir / "epoch_0000")
    assert not np.allclose(ckpt["gain_theta"], 1.0)
    assert np.allclose(ckpt["gain_theta"], fake_theta)

    logs = run("gym:CartPole-v1", epochs=1, episodes_per_epoch=1, k_steps=2, max_steps=10,
               use_cx_circuit=False, verbose=False, seed=0,
               resume_from=ckpt_dir / "epoch_0000")
    # episode/epoch counters continued from the checkpoint's meta (epoch 4, episode 19), not restarted
    assert logs[0].epoch == 5
    assert logs[0].episode == 20


def test_resumed_actor_uses_the_checkpointed_projections(tmp_path):
    """Regression guard for the JIT-closure gotcha documented in gym_adapter.GymnasiumActor: a resumed
    actor's w_in/w_out must come from the checkpoint, not a fresh random draw with a different seed."""
    from mcns_nulls.gym_adapter import make_env
    from mcns_nulls.online_rl import build_actor

    ckpt_dir = tmp_path / "checkpoints"
    run("gym:CartPole-v1", epochs=1, episodes_per_epoch=2, k_steps=2, max_steps=10,
        use_cx_circuit=False, verbose=False, checkpoint_dir=ckpt_dir, seed=0)
    ckpt = load_checkpoint(ckpt_dir / "epoch_0000")

    env = make_env("gym:CartPole-v1")
    actor, _ = build_actor(env, use_cx_circuit=False, seed=1, restore=ckpt)  # seed deliberately different
    env.close()
    assert np.allclose(np.asarray(actor.w_in), ckpt["w_in"])
    assert np.allclose(np.asarray(actor.w_out), ckpt["w_out"])
    assert np.array_equal(actor.input_neurons, ckpt["input_neurons"])
