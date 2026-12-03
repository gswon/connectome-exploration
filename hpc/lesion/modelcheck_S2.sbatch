#!/bin/bash
# Model check S2 (.conn-agents/tasks/model-check-S-plan.md v2): response battery, mc_S2.json (9 settings x 55 conditions),
# task t: setting s = t/3, chunk c = t%3 of its 55 items (0-18, 19-37, 38-54), seeds 1161-1165. Task 0 re-runs contract tests.
#SBATCH --job-name=conn-mcS2
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:45:00
#SBATCH --array=0-26
#SBATCH --output=../logs/conn-mcS2_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; s=$((T / 3)); c=$((T % 3))
STARTS=(0 19 38); ENDS=(19 38 55)
a=$((55 * s + ${STARTS[$c]})); b=$((55 * s + ${ENDS[$c]}))
t0=$SECONDS
echo "task $T (setting $s, items $a-$b) on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/S2_task_$T.ndjson"; rm -f "$f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_S2.json" --range "$a:$b"
echo "task $T done in $((SECONDS - t0)) s"
