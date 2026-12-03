#!/bin/bash
# Model check K1 (exploratory 5-hour block): KC threshold sweep at gE 0.1, mc_K1.json (25 settings x 12 conditions), one task per setting,
# seeds 1171-1175. Task 0 re-runs the contract tests (now 12 checks incl. kcThreshold override).
#SBATCH --job-name=conn-mcK1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:40:00
#SBATCH --array=0-24
#SBATCH --output=../logs/conn-mcK1_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; a=$((12 * T)); b=$((12 * T + 12))
t0=$SECONDS
echo "task $T (items $a-$b) on $(hostname) at $(date -Is)"
mkdir -p "$OUT/runs"; f="$OUT/runs/K1_task_$T.ndjson"; rm -f "$f"
if (( T == 0 )); then node scripts/lesion/test_screen.mjs "$ROOT/tmp/screen_tests_$SLURM_JOB_ID" 304; fi
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_K1.json" --range "$a:$b"
echo "task $T done in $((SECONDS - t0)) s"
