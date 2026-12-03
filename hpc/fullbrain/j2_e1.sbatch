#!/bin/bash
# J2, E1 confirmatory set (plan v2 §6): per task up to 8 draws of one method: generate -> 30 runs -> drop draw.
# Draws with index <= KEEP_MAX (18) stay for J3-J5. Resumable: finished graphs are skipped. Task count:
#   python hpc/fullbrain/tasks.py j2 --count   (206). Submit after J1, e.g. in two halves:
#   sbatch --dependency=afterok:$J1 --array=0-102%32 hpc/fullbrain/j2_e1.sbatch; then --array=103-205%32
#SBATCH --job-name=conn-fb-j2
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --array=0-205%32
#SBATCH --output=../logs/conn-fb-j2_%A_%a.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
manifest_check
mapfile -t ITEMS < <(task_items j2)
((${#ITEMS[@]})) || { log "no task items"; exit 1; }
m=${ITEMS[0]%% *}
todo=()
for line in "${ITEMS[@]}"; do
  read -r mm i _ _ <<< "$line"
  [[ $mm == "$m" ]] || { log "task mixes methods"; exit 1; }
  [[ -f $DONE/j2/$m.$i ]] || todo+=("$i")
done
log "task $SLURM_ARRAY_TASK_ID: $m, to do: ${todo[*]:-none}"
ensure_draws "$m" "${todo[@]}"
fail=0
for i in "${todo[@]}"; do
  extra=()
  if ((i == 0)); then extra=(--map "$MAPS"); fi
  if done_or "j2/$m.$i" e1_run "$m" "$i" 1 "${extra[@]}"; then drop_draw "$m" "$i"; else fail=1; fi
done
exit $fail
