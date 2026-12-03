#!/bin/bash
# Adoption review E4: closed-loop behaviour pilot. task t = entry t of manifest/adopt_E4_tasks.json (model x seed x scenario).
# sbatch --array=0-179 hpc/lesion/adopt_E4.sbatch
#SBATCH --job-name=conn-adE4
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=../logs/conn-adE4_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
read -r MODEL SEED SC < <(python3 -c "
import json; t=json.load(open('$MAN/adopt_E4_tasks.json'))[$T]; print(t['model'], t['seed'], t['scenario'])")
t0=$SECONDS; mkdir -p "$OUT/runs"; f="$OUT/runs/E4_task_$T.ndjson"; rm -f "$f"
node scripts/lesion/behavior_pilot.mjs --model "$OUT/models/$MODEL.json" --seed "$SEED" --scenario "$SC" --out "$f" > /dev/null
echo "task $T $MODEL $SEED $SC done in $((SECONDS - t0)) s"
