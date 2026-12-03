#!/bin/bash
# J6, statistics and page files (plan v2 §6, §7.1): scripts/18_fullbrain_stats.py -> $ROOT/page.
# Stats exit 2 = confirmatory draws missing (no p-values); 3 = only descriptive runs (E2, E3, gain grid) missing.
# The page files are written either way; summary.json lists what is missing under descriptive_coverage.
# Submit: sbatch --dependency=afterany:$J3:$J4:$J5 hpc/fullbrain/j6_stats.sbatch
#SBATCH --job-name=conn-fb-j6
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/conn-fb-j6_%j.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
python hpc/fullbrain/manifest.py finalize
rc=0
python scripts/18_fullbrain_stats.py --panel "$PANEL" --results "$RES" --draws "$DRAWS" --maps "$MAPS" \
  --e4 "$RES/e4" --manifest "$ROOT/manifest.final.json" --legacy "$RES/legacy/legacy_collisions.json" \
  --out "$ROOT/page" || rc=$?
du -sh "$ROOT/page" "$ROOT/page/maps" "$RES" || true
log "stats exit $rc (0 = complete, 2 = confirmatory set incomplete, 3 = descriptive runs incomplete)"
exit $rc
