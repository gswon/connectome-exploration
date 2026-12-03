#!/bin/bash
# J5, E4 closed-loop recordings (plan v2 §6): index 0 of each of the 12 map conditions, four scenes, 4 s.
# (Per-neuron maps were written by J1/J2 with --map.) Submit: sbatch --dependency=afterany:$J2 hpc/fullbrain/j5_record.sbatch
#SBATCH --job-name=conn-fb-j5
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --array=0-11%32
#SBATCH --output=../logs/conn-fb-j5_%A_%a.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
manifest_check
mapfile -t ITEMS < <(task_items j5)
((${#ITEMS[@]} == 1)) || { log "expected one task item"; exit 1; }
read -r m _ _ _ <<< "${ITEMS[0]}"
ensure_draws "$m" 0
done_or "j5/$m" e4_run "$m"
