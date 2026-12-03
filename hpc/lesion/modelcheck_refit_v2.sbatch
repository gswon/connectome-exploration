#!/bin/bash
# Exploratory refit of the global parameters with a fixed candidate edge-gain file (scripts/lesion/calib_search_gain.mjs), 16 workers.
# sbatch --export=ALL,CAND=M,KC0=7.319 hpc/lesion/modelcheck_refit.sbatch
#SBATCH --job-name=conn-mcRefit
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=../logs/conn-mcRefitV2_%x_%j.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
FIX=$(python3 -c "
import json; p={k:v for k,v in json.load(open('public/data/brain_params.json')).items() if not k.startswith('_')}
p.update({'minSyn': 6, 'edgeGainFile': '$MAN/gain_$CAND.json', 'kcThreshold': $KC0}); print(json.dumps(p))")
t0=$SECONDS
EVAL=scripts/lesion/calib_eval_v2.mjs NW=16 node scripts/lesion/calib_search_gain.mjs "$FIX" 25 32 "$OUT/refitv2_${CAND}${RUN:-}"
echo "refit $CAND done in $((SECONDS - t0)) s"
