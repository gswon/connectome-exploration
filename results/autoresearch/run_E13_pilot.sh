#!/bin/sh
# E13 pilot chain: panel, then per condition build -> run -> commit -> dashboard rebuild.
# Stops at the first failing step (equiv.py run exits non-zero after 3 consecutive failed runs).
set -e
cd /home/ubuntu/NYU/Connectome
PY=.venv/bin/python
L=results/autoresearch/E13_pilot.log
commit() {
  git add results/E13_equiv results/autoresearch/runs.jsonl RESEARCH_LOG.md
  git commit -q -m "E13 pilot: $1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TrbiASXhdwHCynF3qazSDr" || true
}
dash() { python3 scripts/dashboard/build_dashboard.py >> $L 2>&1 && echo "- $(date -u +%FT%TZ) E13 pilot $1: dashboard rebuilt." >> RESEARCH_LOG.md; }
echo "== panel $(date)" >> $L
$PY scripts/autoresearch/equiv.py panel >> $L 2>&1
commit "native reference panel (seeds 101-105)"
for c in native c_typeblock bdcm b_strength a_degree; do
  echo "== $c build $(date)" >> $L
  $PY scripts/autoresearch/equiv.py build configs/E13_equiv/$c.json --phase pilot >> $L 2>&1
  echo "== $c run $(date)" >> $L
  $PY scripts/autoresearch/equiv.py run configs/E13_equiv/$c.json --phase pilot >> $L 2>&1
  dash $c
  commit "condition $c finished"
done
echo "== variance $(date)" >> $L
$PY scripts/autoresearch/equiv.py variance --phase pilot >> $L 2>&1
dash variance
commit "pilot variance table"
echo "== PILOT DONE $(date)" >> $L
