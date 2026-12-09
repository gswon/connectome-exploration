#!/bin/bash
#SBATCH --job-name=fly-benchmarks
#SBATCH --mem=3G
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -eu
python scripts/benchmark_campaign.py run "$1" "$2" "${SLURM_ARRAY_TASK_ID}"
