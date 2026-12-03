#!/bin/bash
# Stage 1 of the lesion controls (.conn-agents/tasks/lesion-controls-plan.md v2). One array:
#   0     baselines: L0, L3, L4 on native, loom_both, seeds 1101-1110 (computed once, shared by C1 and C2)
#   1-6   C1 input-matched partial GF afferent lesions: manifest c1.json lesions 30(t-1)..30t-1 (arm A doses, then arm B), seeds from the manifest (1101-1103)
#   7     C2 single-type loom-input lesions: manifest c2.json, all 15 types, seeds 1101-1110
# Manifests and the frozen intact-rate file were built on the Mac (site/scripts/lesion/build_manifest.mjs) and uploaded with their hashes.
#SBATCH --job-name=conn-lesion-ctl
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=../logs/conn-lesion-ctl_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/stage1
MAN=$ROOT/results/lesion/stage1/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
WT=DNp02,DNp04,DNp11,DNp103,DNg40,DNp06,DNp03,DNpe056,DNp05,DNpe025,DNpe042,DNpe045,DNp70,DNp71,DNp35
RUN="node scripts/lesion/fb_lesion.mjs --quiet --watch-types $WT"
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/task_$T.ndjson"; rm -f "$f"
if (( T == 0 )); then
  $RUN --out "$f" --lesions L0,L3,L4 --stimuli loom_both --seeds "$(seq -s, 1101 1110)" --random 0
elif (( T <= 6 )); then
  $RUN --out "$f" --manifest "$MAN/c1.json" --manifest-range "$((30 * (T - 1))):$((30 * T))"
else
  $RUN --out "$f" --manifest "$MAN/c2.json"
fi
echo "task $T done in $((SECONDS - t0)) s"
