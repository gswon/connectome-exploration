#!/bin/sh
# E13 main chain (panel already built in the pilot): per condition build -> run -> commit -> dashboard rebuild.
# Stops at the first failing step (equiv.py run exits non-zero after 3 consecutive failed runs).
set -e
cd /home/ubuntu/NYU/Connectome
PY=.venv/bin/python
L=results/autoresearch/E13_main.log
commit() {
  git add results/E13_equiv results/autoresearch/runs.jsonl RESEARCH_LOG.md
  git commit -q -m "E13 main: $1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TrbiASXhdwHCynF3qazSDr" || true
}
dash() { python3 scripts/dashboard/build_dashboard.py >> $L 2>&1 && echo "- $(date -u +%FT%TZ) E13 main $1: dashboard rebuilt." >> RESEARCH_LOG.md; }
for c in native c_typeblock bdcm b_strength a_degree; do
  echo "== $c build $(date)" >> $L
  $PY scripts/autoresearch/equiv.py build configs/E13_equiv/$c.json --phase main >> $L 2>&1
  echo "== $c run $(date)" >> $L
  $PY scripts/autoresearch/equiv.py run configs/E13_equiv/$c.json --phase main >> $L 2>&1
  dash $c
  commit "condition $c finished"
done
echo "== variance $(date)" >> $L
$PY scripts/autoresearch/equiv.py variance --phase main >> $L 2>&1
dash variance
commit "main variance table"
echo "== MAIN DONE $(date)" >> $L
