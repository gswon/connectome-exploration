#!/bin/bash
# J3, descriptive brain-only (plan v2 §6): per graph E3 long + dose runs; on native and confirmatory spokes 0-18
# also E1 at gains 0.5 and 0.7 (the fixed gain grid). 4 graphs per task. Submit after J2 (afterany: resume handles
# failures): sbatch --dependency=afterany:$J2 hpc/fullbrain/j3_desc.sbatch
#SBATCH --job-name=conn-fb-j3
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --array=0-43%32
#SBATCH --output=../logs/conn-fb-j3_%A_%a.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
manifest_check
mapfile -t ITEMS < <(task_items j3)
((${#ITEMS[@]})) || { log "no task items"; exit 1; }
fail=0
for line in "${ITEMS[@]}"; do
  read -r m i _ grid <<< "$line"
  ensure_draws "$m" "$i" || { fail=1; continue; }
  done_or "j3/$m.$i.e3" e3_run "$m" "$i" || fail=1
  if ((grid)); then
    for g in "${GAINS[@]}"; do done_or "j3/$m.$i.g$g" e1_run "$m" "$i" "$g" || fail=1; done
  fi
done
exit $fail
