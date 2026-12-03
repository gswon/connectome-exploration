#!/bin/bash
# Model check O (exploratory): odour decoding, mc_O.json (5 groups x 13 conditions, 20 seeds). task t: group g = t/4, seed chunk c = t%4 (5 seeds).
#SBATCH --job-name=conn-mcO
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:50:00
#SBATCH --array=0-19
#SBATCH --output=../logs/conn-mcO_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; g=$((T / 4)); c=$((T % 4)); a=$((13 * g)); b=$((13 * g + 13)); s0=$((1301 + 5 * c))
SEEDS="$s0,$((s0+1)),$((s0+2)),$((s0+3)),$((s0+4))"
t0=$SECONDS
mkdir -p "$OUT/runs"; f="$OUT/runs/O_task_$T.ndjson"; rm -f "$f"
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_O.json" --range "$a:$b" --seeds "$SEEDS"
echo "task $T done in $((SECONDS - t0)) s"
