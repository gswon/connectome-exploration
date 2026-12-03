#!/bin/bash
# A2b Stages 0b and 0c (.conn-agents/tasks/phaseA2b-plan.md v2). Background chosen by Stage 0a (run on the Mac): 0 Hz.
#   0-20   0b cut diagnostics: a2b_0b.json group t (5 cues each; backgrounds 0, 1, 6 Hz x 7 cuts), seeds 1121-1125
#          (task 0 first re-runs the runner contract tests)
#   21-22  0c selectivity map: a2b_0c.json items 13(t-21).., seeds 1121-1125
#SBATCH --job-name=conn-a2b
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:45:00
#SBATCH --array=0-22
#SBATCH --output=../logs/conn-a2b_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/a2b; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/task_$T.ndjson"; rm -f "$f"
RUN="node scripts/lesion/fb_screen.mjs --quiet --out $f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
if (( T <= 20 )); then $RUN --manifest "$MAN/a2b_0b.json" --range "$((5 * T)):$((5 * T + 5))"
else $RUN --manifest "$MAN/a2b_0c.json" --range "$((13 * (T - 21))):$((13 * (T - 21) + 13))"
fi
echo "task $T done in $((SECONDS - t0)) s"
