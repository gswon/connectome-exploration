#!/bin/sh
# E11 readout data collection, then E10b (MB_R maxent). 1 CPU / 5 GB: strictly sequential.
cd /home/ubuntu/NYU/Connectome
for sc in default nearodor onfood; do
  .venv/bin/python scripts/autoresearch/run_experiment.py experiments/E11_readout_$sc.json >> results/autoresearch/E11.log 2>&1 || echo "E11 $sc EXIT $?" >> results/autoresearch/E11.log
done
.venv/bin/python scripts/autoresearch/readout.py experiments/E11_readout.json >> results/autoresearch/E11.log 2>&1
echo E11_DONE $? >> results/autoresearch/E11.log
.venv/bin/python scripts/autoresearch/subcircuit_analysis.py experiments/E10b_maxent_MB.json > results/autoresearch/E10b.log 2>&1
echo E10B_EXIT $? >> results/autoresearch/E10b.log
