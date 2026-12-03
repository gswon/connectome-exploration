#!/bin/bash
# Generic model-check stage runner (exploratory 5-hour block): one array task per manifest group.
# sbatch --array=0-(G-1) --export=ALL,STAGE=L,NC=4 hpc/lesion/modelcheck_stage.sbatch   (NC = conditions per group)
#SBATCH --job-name=conn-mcX
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:50:00
#SBATCH --output=../logs/conn-mc_%x_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; a=$((NC * T)); b=$((NC * T + NC))
t0=$SECONDS
echo "stage $STAGE task $T (items $a-$b) on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/${STAGE}_task_$T.ndjson"; rm -f "$f"
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_${STAGE}.json" --range "$a:$b"
echo "task $T done in $((SECONDS - t0)) s"
