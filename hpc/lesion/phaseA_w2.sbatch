#!/bin/bash
# Phase A wave 2 (.conn-agents/tasks/phaseA-plan.md v2), manifests built from wave 1's frozen selections:
#   0-N1   A1 pairs: a1_pairs.json, 30 items per task, seeds 1111-1115
#   rest   A2 main: a2_main.json, 25 items per task, seeds 1101-1105
# N1 and the array size are passed with --export=N1=...,NA2=... at submission.
#SBATCH --job-name=conn-phaseA-w2
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=01:00:00
#SBATCH --output=../logs/conn-phaseA-w2_%A_%a.out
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
mkdir -p "$OUT/runs"; f="$OUT/runs/w2_task_$T.ndjson"; rm -f "$f"
RUN="node scripts/lesion/fb_screen.mjs --quiet --out $f"
if (( T < N1 )); then $RUN --manifest "$MAN/a1_pairs.json" --range "$((30 * T)):$((30 * T + 30))"
else u=$((T - N1)); $RUN --manifest "$MAN/a2_main.json" --range "$((25 * u)):$((25 * u + 25))"
fi
echo "task $T done in $((SECONDS - t0)) s"
