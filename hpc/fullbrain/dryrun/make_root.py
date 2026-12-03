#!/usr/bin/env python
"""Build a mock FB_ROOT for dry runs of hpc/fullbrain/*.sbatch off the cluster (and for the shell tests).

Real: hpc/, src/, tests/, scripts/18 (symlinks into this repo) and the panel (copied, set frozen).
Mock: node -> dryrun/mock_node.py, scripts/17 -> dryrun/mock_draws.py. The manifest is initialised.
  python hpc/fullbrain/dryrun/make_root.py ROOT
  FB_ROOT=ROOT SLURM_ARRAY_TASK_ID=7 bash ROOT/repo/hpc/fullbrain/j1_hubs.sbatch     (bash >= 4, GNU coreutils)
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def make_root(root, python=sys.executable) -> Path:
    root = Path(root)
    repo, env = root / "repo", root / "env" / "bin"
    for d in (repo / "scripts", repo / "config", repo / "site" / "scripts" / "fullbrain", repo / "site" / "public" / "data",
              env, root / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    for name in ("hpc", "src", "tests"):
        (repo / name).symlink_to(REPO / name)
    (repo / "scripts" / "18_fullbrain_stats.py").symlink_to(REPO / "scripts" / "18_fullbrain_stats.py")
    (repo / "scripts" / "17_fullbrain_draws.py").symlink_to(HERE / "mock_draws.py")
    (env / "python").symlink_to(python)
    node = env / "node"
    node.write_text(f'#!/bin/sh\nexec "{python}" "{HERE / "mock_node.py"}" "$@"\n')
    node.chmod(0o755)
    panel = json.loads((REPO / "config" / "fullbrain_panel.json").read_text())
    (repo / "config" / "fullbrain_panel.json").write_text(json.dumps({**panel, "frozen": True}))
    (repo / "config" / "default.json").write_text("{}")
    subprocess.run([python, str(repo / "hpc" / "fullbrain" / "manifest.py"), "init", "--root", str(root),
                    "--plan", "fullbrain-plan-v2.md=dryrun", "--commit", "dryrun"], check=True, capture_output=True)
    return root


if __name__ == "__main__":
    print(make_root(sys.argv[1]))
