#!/bin/bash
# Lesion controls Stage 1b (.conn-agents/tasks/lesion-controls-plan.md): C1 at 75% and 86% of L3's delivered input
# (603,000 and 690,000 syn*Hz; 690,000 = arm B's per-cell capacity limit). Manifest stage1b/manifest/c1.json:
#   tasks 0-3 = lesions 30t..30t+29 (A 603k, A 690k, B 603k, B 690k), seeds 1101-1103 from the manifest.
# Baselines (L0, seeds 1101-1110) are reused from Stage 1 (job 24009295 task 0): same code, graph, panel and seeds.
#SBATCH --job-name=conn-lesion-ctl-b
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=../logs/conn-lesion-ctl-b_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/stage1b
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}
WT=DNp02,DNp04,DNp11,DNp103,DNg40,DNp06,DNp03,DNpe056,DNp05,DNpe025,DNpe042,DNpe045,DNp70,DNp71,DNp35
t0=$SECONDS
echo "task $T on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/task_$T.ndjson"; rm -f "$f"
node scripts/lesion/fb_lesion.mjs --quiet --watch-types $WT --out "$f" --manifest "$OUT/manifest/c1.json" --manifest-range "$((30 * T)):$((30 * T + 30))"
echo "task $T done in $((SECONDS - t0)) s"
