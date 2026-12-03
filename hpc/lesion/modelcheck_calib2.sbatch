#!/bin/bash
# Calibration rescore of named configs (manifest/refit_cfgs.json) on seeds 1000-1011. task t: config index t/12, seed 1000 + t%12.
#SBATCH --job-name=conn-mcCal2
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:30:00
#SBATCH --output=../logs/conn-mcCal2_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; i=$((T / 12)); seed=$((${SEED0:-1000} + T % 12))
read -r NAME CFG < <(python3 -c "
import json; d=json.load(open('$MAN/${CFGS:-refit_cfgs.json}')); k=sorted(d)[$i]; c=dict(d[k]); c['seed']=$seed; print(k, json.dumps(c))")
mkdir -p "$OUT/${CALDIR:-calib}"; node ${EVALSCRIPT:-scripts/calib_eval.mjs} "$CFG" | head -1 > "$OUT/${CALDIR:-calib}/${NAME}_s$seed.json"; echo "$NAME $seed done"
