#!/bin/bash
# Generic per-group runner: task t = group (t / NCH), seed chunk (t % NCH) of the manifest's seeds; item offsets read from the manifest.
# sbatch --array=0-(G*NCH-1) --export=ALL,STAGE=R1,NCH=2 hpc/lesion/modelcheck_group.sbatch
#SBATCH --job-name=conn-mcG
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3600M
#SBATCH --time=00:50:00
#SBATCH --output=../logs/conn-mcG_%x_%A_%a.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
export HOME="$ROOT/home"; mkdir -p "$HOME"
export npm_config_cache="$ROOT/cache/npm" XDG_CACHE_HOME="$ROOT/cache/xdg"
export PATH="$ROOT/env/bin:$PATH"
OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest
cd "$ROOT/repo/site"
T=${SLURM_ARRAY_TASK_ID:?}; NCH=${NCH:-1}
read -r a b SEEDS < <(python3 -c "
import json; m=json.load(open('$MAN/mc_$STAGE.json')); g=$T//$NCH; c=$T%$NCH
off=[0]
for x in m['groups']: off.append(off[-1]+len(x['conditions']))
s=m['seeds']; n=len(s); ch=s[c*n//$NCH:(c+1)*n//$NCH]
print(off[g], off[g+1], ','.join(map(str,ch)))")
t0=$SECONDS; mkdir -p "$OUT/runs"; f="$OUT/runs/${STAGE}_task_$T.ndjson"; rm -f "$f"
node scripts/lesion/fb_screen.mjs --quiet --out "$f" --manifest "$MAN/mc_$STAGE.json" --range "$a:$b" --seeds "$SEEDS"
echo "task $T items $a-$b seeds $SEEDS done in $((SECONDS - t0)) s"
