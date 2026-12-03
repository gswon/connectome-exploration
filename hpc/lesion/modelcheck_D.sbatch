#!/bin/bash
# Model check Stage D (.conn-agents/tasks/model-check-plan.md v2): ignition-loop diagnosis, mc_D.json (72 items), 6 items per task,
# seeds 1131-1135. Task 0 first re-runs the runner contract tests (11 checks).
#SBATCH --job-name=conn-mcD
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:30:00
#SBATCH --array=0-11
#SBATCH --output=../logs/conn-mcD_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/D_task_$T.ndjson"; rm -f "$f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_D.json" --range "$((6 * T)):$((6 * T + 6))"
echo "task $T done in $((SECONDS - t0)) s"
