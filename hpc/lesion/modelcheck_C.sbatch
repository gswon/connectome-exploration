#!/bin/bash
# Model check C (exploratory): long-window stability, mc_C.json (12 groups, 40 items, 5 s windows, 30 seeds).
# task t: group g = t/6, seed chunk c = t%6 (5 seeds each: 1201+5c .. 1205+5c).
#SBATCH --job-name=conn-mcC
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:50:00
#SBATCH --array=0-71
#SBATCH --output=../logs/conn-mcC_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; g=$((T / 6)); c=$((T % 6))
OFF=(0 5 7 10 15 17 20 25 27 30 35 37 40)
a=${OFF[$g]}; b=${OFF[$((g + 1))]}; s0=$((1201 + 5 * c))
SEEDS="$s0,$((s0+1)),$((s0+2)),$((s0+3)),$((s0+4))"
t0=$SECONDS
echo "task $T (group $g items $a-$b seeds $SEEDS) on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/C_task_$T.ndjson"; rm -f "$f"
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_C.json" --range "$a:$b" --seeds "$SEEDS"
echo "task $T done in $((SECONDS - t0)) s"
