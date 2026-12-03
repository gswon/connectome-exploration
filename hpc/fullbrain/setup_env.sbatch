#!/bin/bash
# One-time env build + smoke test for the full-brain experiments (run on a CPU node, not the login node).
# Submit from $CONN_ROOT/repo (after `source hpc/site.env`):  sbatch hpc/fullbrain/setup_env.sbatch
#SBATCH --job-name=conn-setup
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/setup_%j.out
set -euo pipefail
ROOT=${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}
ENV=$ROOT/env
cd "$ROOT/repo"
# Keep every cache on scratch: $HOME has a 30k-file quota (the first attempt overflowed it via ~/.conda/pkgs,
# the second still failed writing to ~). Point HOME itself at scratch so no tool can write the real home.
export HOME="$ROOT/home"; mkdir -p "$HOME"
export CONDA_PKGS_DIRS="$ROOT/cache/conda_pkgs" npm_config_cache="$ROOT/cache/npm" \
       PIP_CACHE_DIR="$ROOT/cache/pip" XDG_CACHE_HOME="$ROOT/cache/xdg" NUMBA_CACHE_DIR="$ROOT/cache/numba"
mkdir -p "$CONDA_PKGS_DIRS" "$npm_config_cache" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"
module load anaconda3/2026.07
if [[ ! -x "$ENV/bin/python" ]]; then
  conda create -y -p "$ENV" --override-channels -c conda-forge \
    python=3.12 nodejs=22 numpy numba scipy pandas pyarrow pytest
fi
export PATH="$ENV/bin:$PATH"
python -c "import numpy, numba; print('python', numpy.__version__, numba.__version__)"
echo "node $(node --version)"
(cd site && npm ci --omit=dev --no-audit --no-fund)
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_nulls.py tests/test_surrogates.py tests/test_methods_export.py
cd site
node scripts/mj_node_test.mjs
# closed-loop smoke: one native fly, 3 s sim, one loom at 2 s; prints escapes and wall time
T0=$SECONDS; node scripts/nulls_threat_check.mjs native 3 2000 7; echo "closed-loop smoke wall_s=$((SECONDS-T0)) for 3 s simulated"
echo READY
