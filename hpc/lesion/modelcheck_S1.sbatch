#!/bin/bash
# Model check S1 (.conn-agents/tasks/model-check-S-plan.md v2): stability screen, mc_S1.json (224 items = 32 settings x 7),
# task t = setting t (items 7t..7t+6: B0 blank/DM1 pulse/VA2 pulse, B1 blank/off, B6 blank/off), seeds 1151-1160.
# Task 0 first re-runs the runner contract tests.
#SBATCH --job-name=conn-mcS1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:40:00
#SBATCH --array=0-31
#SBATCH --output=../logs/conn-mcS1_%A_%a.out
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
mkdir -p "$OUT/runs"; f="$OUT/runs/S1_task_$T.ndjson"; rm -f "$f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_S1.json" --range "$((7 * T)):$((7 * T + 7))"
echo "task $T done in $((SECONDS - t0)) s"
