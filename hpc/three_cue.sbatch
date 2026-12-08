#!/usr/bin/env bash
#SBATCH --job-name=three-cue
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
set -euo pipefail
# Pass PLAN OUTPUT_ROOT [SHARD_OFFSET]. Submit from the repository root.
repo=${SLURM_SUBMIT_DIR:?}
plan=${1:?absolute frozen plan path}
output=${2:?absolute scratch output path}
offset=${3:-0}
exec "${THREE_CUE_PYTHON:-python3}" "$repo/scripts/three_cue_batch.py" run "$plan" "$output" "$((SLURM_ARRAY_TASK_ID + offset))"
