#!/bin/bash
# Calibration evaluation (site/scripts/calib_eval.mjs, the original objective) of the intact model and candidates A, B, C, M with identical gains
# (edgeGainFile) and kcThreshold; seeds 1000-1011 as in brain_params.json _rescore. task t: config c = t/12, seed 1000 + t%12.
# configs: 0 intact (no file), 1 intact + empty gain file (parity), 2 A, 3 B, 4 C, 5 M.
#SBATCH --job-name=conn-mcCal
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:50:00
#SBATCH --array=0-71
#SBATCH --output=../logs/conn-mcCal_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; c=$((T / 12)); seed=$((1000 + T % 12))
NAMES=(intact intact_emptygain A B C M); FILES=("" "$MAN/gain_none.json" "$MAN/gain_A.json" "$MAN/gain_B.json" "$MAN/gain_C.json" "$MAN/gain_M.json"); KCS=(7.319 7.319 0 3 3 7.319)
CFG=$(python3 -c "
import json,sys; p={k:v for k,v in json.load(open('public/data/brain_params.json')).items() if not k.startswith('_')}
p['seed']=$seed; p['kcThreshold']=${KCS[$c]}; f='${FILES[$c]}'
if f: p['edgeGainFile']=f
print(json.dumps(p))")
mkdir -p "$OUT/calib"; t0=$SECONDS
node scripts/calib_eval.mjs "$CFG" | head -1 > "$OUT/calib/${NAMES[$c]}_s$seed.json"
echo "task $T (${NAMES[$c]} seed $seed) done in $((SECONDS - t0)) s"
