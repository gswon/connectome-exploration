#!/bin/bash
# Lesion study at scale (.conn-agents/tasks/lesion-hpc-plan.md). One array; the task id picks the work:
#   0-5     X1 targeted lesions on native: task k runs L0 (+ Lk for k >= 1), 20 seeds, 3 stimuli
#   6-105   X2 random matched lesions on native: shard s = task-6 runs R3 and R4 indices 50s..50s+49, seeds 1101-1110 cycled
#   106-115 X3 randomization: native, then one shuffle method per task over its draws 0-18; L0, L3, L4, seeds 1101-1103, 3 stimuli
# Outputs: $ROOT/results/lesion/{x1,x2,x3}/task_<id>.ndjson (one file per task; a rerun replaces it).
# The runner lives in site/scripts/lesion/, outside the hashed fullbrain folders, so the frozen 2026-11-12 manifest still checks.
#SBATCH --job-name=conn-lesion
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=01:00:00
#SBATCH --array=0-115%32
#SBATCH --output=../logs/conn-lesion_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"            # the real $HOME is over its file quota
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
RUN="node scripts/lesion/fb_lesion.mjs --quiet"
SEEDS20=$(seq -s, 1101 1120)
SEEDS10=$(seq -s, 1101 1110)
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"

if (( T <= 5 )); then
  mkdir -p "$OUT/x1"; f="$OUT/x1/task_$T.ndjson"; rm -f "$f"
  L=L0; (( T >= 1 )) && L="L0,L$T"
  $RUN --out "$f" --lesions "$L" --seeds "$SEEDS20" --random 0
elif (( T <= 105 )); then
  s=$((T - 6)); mkdir -p "$OUT/x2"; f="$OUT/x2/task_$T.ndjson"; rm -f "$f"
  $RUN --out "$f" --skip-targeted --families R3,R4 --random 50 --random-start $((50 * s)) --random-seeds "$SEEDS10"
else
  METHODS=(native strength6 motif typepair variability strength histogram global rewire2 rewirerecip2)
  m=${METHODS[$((T - 106))]}; mkdir -p "$OUT/x3"; f="$OUT/x3/task_$T.ndjson"; rm -f "$f"
  if [[ $m == native ]]; then
    $RUN --out "$f" --lesions L0,L3,L4 --seeds 1101,1102,1103 --random 0
  else
    for i in $(seq 0 18); do
      $RUN --out "$f" --graph "$ROOT/draws/$m.$i" --lesions L0,L3,L4 --seeds 1101,1102,1103 --random 0
    done
  fi
fi
echo "task $T done in $((SECONDS - t0)) s"
