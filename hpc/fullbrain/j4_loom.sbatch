#!/bin/bash
# J4, E2 closed-loop loom (plan v2 §6): native, spokes 0-18 of each method, descriptive graphs, seeds 1101-1103;
# tasks 44-48 run native band seeds 1104-1120. Time limit above the plan's 30 min: closed loop measured
# 9.3 s per simulated s on the Mac. Submit: sbatch --dependency=afterany:$J2 hpc/fullbrain/j4_loom.sbatch
#SBATCH --job-name=conn-fb-j4
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --array=0-48%32
#SBATCH --output=../logs/conn-fb-j4_%A_%a.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
manifest_check
mapfile -t ITEMS < <(task_items j4)
((${#ITEMS[@]})) || { log "no task items"; exit 1; }
fail=0
for line in "${ITEMS[@]}"; do
  read -r m i seeds _ <<< "$line"
  ensure_draws "$m" "$i" || { fail=1; continue; }
  done_or "j4/$m.$i.s${seeds%%,*}" e2_run "$m" "$i" "$seeds" || fail=1
done
exit $fail
