#!/bin/bash
# J1 (plan v2 §6): tasks 0-5 = the six hubs; 6 = ablation file + legacy collision count; 7 = native E1 (20 seeds).
# Needs: manifest.py init done by the lead (panel frozen). Submit: sbatch hpc/fullbrain/j1_hubs.sbatch
#SBATCH --job-name=conn-fb-j1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-7%32
#SBATCH --output=../logs/conn-fb-j1_%A_%a.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
manifest_check
mapfile -t HUBS < <(python -c 'from mcns_nulls.draws import METHODS; print("\n".join(m for m, v in METHODS.items() if v[0] == "hub"))')
((${#HUBS[@]} == 6)) || { log "expected 6 hub methods, got ${HUBS[*]}"; exit 1; }
hub_gen() { python scripts/17_fullbrain_draws.py --method "$1" --hub-only --out "$DRAWS"; }   # any non-zero exit fails
legacy() { mkdir -p "$RES/legacy"; python scripts/17_fullbrain_draws.py --legacy-collisions --out "$RES/legacy"; }
band() {   # the 17 band seeds only: --band would append them to 1101-1103 and rerun those (200 records)
  local seeds; seeds=$(python hpc/fullbrain/tasks.py band-seeds)
  openloop --graph native --exp E1 --seeds "$seeds" --gain 1 --out "$RES/e1/native/native.0.band.ndjson" &&
    expect "$RES/e1/native/native.0.band.ndjson" $(($(n_stims E1) * $(n_seeds "$seeds")))     # 10 x 17 = 170
}
t=$SLURM_ARRAY_TASK_ID
if ((t < 6)); then
  done_or "j1/hub.${HUBS[$t]}" hub_gen "${HUBS[$t]}"
  python hpc/fullbrain/manifest.py hub "${HUBS[$t]}"
elif ((t == 6)); then
  done_or j1/ablate ensure_draws ablate_lplc2gf 0
  done_or j1/legacy legacy
else
  done_or j1/native.e1 e1_run native 0 1 --map "$MAPS"     # seeds 1101-1103, with per-neuron maps
  done_or j1/native.band band                              # descriptive band seeds 1104-1120
fi
