"""Online actor-critic + eligibility traces (mcns_nulls.online_rl) against any suite:env_id, e.g.:

    .venv/bin/python scripts/12_online_rl.py --env neurogym:PerceptualDecisionMaking-v0 --epochs 5 --episodes-per-epoch 60
    .venv/bin/python scripts/12_online_rl.py --env gym:CartPole-v1 --epochs 3 --no-cx
    .venv/bin/python scripts/12_online_rl.py --env vizdoom:VizdoomDefendCenter-v1 --epochs 3 --no-cx
    .venv/bin/python scripts/12_online_rl.py --env gym:CartPole-v1 --epochs 2 --no-cx \
        --resume results/online_rl/<run>/checkpoints/latest   # continue a previous run

Writes a per-episode CSV log + run summary JSON under results/online_rl/<run-name>/, and (if any epochs
complete) a checkpoint per epoch under results/online_rl/<run-name>/checkpoints/ -- see
scripts/13_plot_online_rl.py to turn the CSV into training-curve plots, and scripts/14_export_online_rl.py
to publish it to the dashboard.

"--no-cx" uses a tiny synthetic net instead of the real CX circuit (useful for suites whose action/obs
spaces don't suit a 2,950-neuron reservoir well, or for a fast smoke test).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from mcns_nulls.graph import PROJECT
from mcns_nulls.online_rl import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="suite:env_id, e.g. neurogym:PerceptualDecisionMaking-v0")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--episodes-per-epoch", type=int, default=100)
    ap.add_argument("--k-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--no-cx", dest="use_cx", action="store_false")
    ap.add_argument("--run-name", default=None, help="results/online_rl/<run-name>/ (default: env + timestamp)")
    ap.add_argument("--resume", default=None, help="path to a checkpoint (e.g. .../checkpoints/latest) to continue from")
    ap.add_argument("--alpha-critic", type=float, default=0.01)
    ap.add_argument("--alpha-actor", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--gain-min", type=float, default=0.05)
    ap.add_argument("--gain-max", type=float, default=5.0)
    args = ap.parse_args()

    run_name = args.run_name or f"{re.sub('[^A-Za-z0-9_.-]', '_', args.env)}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = PROJECT / "results/online_rl" / run_name
    log_path = out_dir / "log.csv"
    checkpoint_dir = out_dir / "checkpoints"

    logs = run(args.env, epochs=args.epochs, episodes_per_epoch=args.episodes_per_epoch, k_steps=args.k_steps,
               seed=args.seed, max_steps=args.max_steps, use_cx_circuit=args.use_cx, log_path=log_path,
               checkpoint_dir=checkpoint_dir, resume_from=args.resume,
               alpha_critic=args.alpha_critic, alpha_actor=args.alpha_actor, gamma=args.gamma, lam=args.lam,
               gain_bounds=(args.gain_min, args.gain_max))

    returns = [l.total_reward for l in logs]
    tail = returns[-max(1, len(returns) // 5):]
    summary = {"env": args.env, "epochs": args.epochs, "episodes_per_epoch": args.episodes_per_epoch,
               "episodes": len(logs), "use_cx_circuit": args.use_cx, "k_steps": args.k_steps, "seed": args.seed,
               "max_steps": args.max_steps, "resumed_from": args.resume,
               "mean_return_all": float(np.mean(returns)), "mean_return_last_fifth": float(np.mean(tail)),
               "total_seconds": sum(l.seconds for l in logs), "log_csv": str(log_path.relative_to(PROJECT)),
               "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
