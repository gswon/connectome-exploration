#!/bin/bash
# Adoption review R1 submission (run on the login node from $ROOT/repo after syncing code and results/lesion/modelcheck/{models,manifest}).
# Checks first: gain_N1.json sha256 equals the one recorded in manifest/adopt_index.json; the contract test passes in a compute job.
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}; OUT=$ROOT/results/lesion/modelcheck; MAN=$OUT/manifest; cd "$ROOT/repo"
want=$(python3 -c "import json; print(json.load(open('$MAN/adopt_index.json'))['_E12']['gain_N1_sha256'])"); have=$(sha256sum "$MAN/gain_N1.json" | cut -d' ' -f1)
[ "$want" = "$have" ] || { echo "gain_N1.json differs from the local copy"; exit 1; }
# contract test on a compute node first (resolver hash vs this graph, runtime graph == calibration graph); everything else waits for it
jT=$(sbatch --parsable --job-name=conn-adT --partition=cpu_short --cpus-per-task=1 --mem=8G --time=00:15:00 \
  --output=$ROOT/logs/conn-adT_%j.out --wrap="export HOME=$ROOT/home PATH=$ROOT/env/bin:\$PATH; cd $ROOT/repo/site && node scripts/lesion/test_edgegain.mjs $OUT")
D="--dependency=afterok:$jT"
n12=$(python3 -c "import json; print(len(json.load(open('$MAN/adopt_E12_cfgs.json'))))")
j12=$(sbatch --parsable $D --array=0-$((n12 * 12 - 1)) --time=00:40:00 --export=ALL,CFGS=adopt_E12_cfgs.json,EVALSCRIPT=scripts/lesion/calib_eval_v2.mjs,CALDIR=calib_adopt,SEED0=3000 hpc/lesion/modelcheck_calib2.sbatch)
ng() { python3 -c "import json; print(len(json.load(open('$MAN/mc_$1.json'))['groups']))"; }
jAS05=$(sbatch --parsable $D --array=0-$(( $(ng AS05) * 6 - 1 )) --export=ALL,STAGE=AS05,NCH=6 hpc/lesion/modelcheck_group.sbatch)
jAS025=$(sbatch --parsable $D --array=0-$(( $(ng AS025) * 10 - 1 )) --export=ALL,STAGE=AS025,NCH=10 hpc/lesion/modelcheck_group.sbatch)
jAB05=$(sbatch --parsable $D --array=0-$(( $(ng AB05) * 2 - 1 )) --export=ALL,STAGE=AB05,NCH=2 hpc/lesion/modelcheck_group.sbatch)
jAB025=$(sbatch --parsable $D --array=0-$(( $(ng AB025) * 2 - 1 )) --export=ALL,STAGE=AB025,NCH=2 hpc/lesion/modelcheck_group.sbatch)
jAK=$(sbatch --parsable $D --array=0-$(( $(ng AK) - 1 )) --export=ALL,STAGE=AK,NCH=1 hpc/lesion/modelcheck_group.sbatch)
jAL=$(sbatch --parsable $D --array=0-$(( $(ng AL) - 1 )) --export=ALL,STAGE=AL,NCH=1 hpc/lesion/modelcheck_group.sbatch)
jE4=$(sbatch --parsable $D --array=0-179 hpc/lesion/adopt_E4.sbatch)
echo "T $jT E12 $j12 AS05 $jAS05 AS025 $jAS025 AB05 $jAB05 AB025 $jAB025 AK $jAK AL $jAL E4 $jE4"
