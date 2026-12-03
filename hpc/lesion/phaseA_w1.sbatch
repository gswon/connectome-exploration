#!/bin/bash
# Phase A wave 1 (.conn-agents/tasks/phaseA-plan.md v2): fb_screen.mjs over the frozen manifests in results/lesion/phaseA/manifest.
#   0-31   A1 GF final-afferent screen + operating-region map: a1.json items 40t..40t+39 (1,268 items), seeds 1101-1103
#          (task 0 first runs the runner contract tests and stops the task if any fails)
#   32-34  A2 dopamine dose pilot: a2_pilot.json items 16(t-32).., seeds 1101-1103
#   35-64  A3 sparse loom patterns: a3.json items 39(t-35).. (1,163 items), seeds 1101-1103
#   65-68  A3 matched pairs on fresh seeds 1111-1115: a3_pairs.json items 40(t-65)..
#SBATCH --job-name=conn-phaseA-w1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=01:00:00
#SBATCH --array=0-68%32
#SBATCH --output=../logs/conn-phaseA-w1_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/phaseA; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/w1_task_$T.ndjson"; rm -f "$f"
RUN="node scripts/lesion/fb_screen.mjs --quiet --out $f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
if (( T <= 31 )); then $RUN --manifest "$MAN/a1.json" --range "$((40 * T)):$((40 * T + 40))"
elif (( T <= 34 )); then $RUN --manifest "$MAN/a2_pilot.json" --range "$((16 * (T - 32))):$((16 * (T - 32) + 16))"
elif (( T <= 64 )); then $RUN --manifest "$MAN/a3.json" --range "$((39 * (T - 35))):$((39 * (T - 35) + 39))"
else $RUN --manifest "$MAN/a3_pairs.json" --range "$((40 * (T - 65))):$((40 * (T - 65) + 40))"
fi
echo "task $T done in $((SECONDS - t0)) s"
