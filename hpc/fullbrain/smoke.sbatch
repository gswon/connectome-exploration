#!/bin/bash
# S, technical smoke job (plan v2 §6): must pass before any array. Looks at no score, compares no graphs.
# Hub generation is included, so it gets J1's 8 GB / 45 min rather than the plan's 6 GB / 30 min.
# Submit from $CONN_ROOT/repo (after `source hpc/site.env`):  sbatch hpc/fullbrain/smoke.sbatch
#SBATCH --job-name=conn-fb-smoke
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=../logs/conn-fb-smoke_%j.out
set -euo pipefail
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}   # FB_ROOT only for dry runs off the cluster
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota
source "$ROOT/repo/hpc/fullbrain/common.sh"
SM=$ROOT/smoke SD=$ROOT/smoke/draws      # outside $RES, so J6 never reads smoke records
rm -rf "$SM"; mkdir -p "$SD"
# T CMD...: run CMD, then log its wall time and peak RSS. The compute nodes have no GNU time, so the peak is the
# process's own VmHWM (a high-water mark) read from /proc every 0.1 s; wall time is exact to about 0.1 s.
# Job-level peak afterwards: sacct -j <jobid> --format=JobID,Elapsed,MaxRSS
vmhwm() { sed -n 's/^VmHWM:[[:space:]]*\([0-9]*\).*/\1/p' "$1" 2>/dev/null || true; }
T() {
  local t0 pid v hwm="" rc=0
  t0=$(date +%s%N)
  "$@" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    v=$(vmhwm "/proc/$pid/status")
    if [[ -n $v ]] && { [[ -z $hwm ]] || ((v > hwm)); }; then hwm=$v; fi
    sleep 0.1
  done
  wait "$pid" || rc=$?
  log "   wall $((($(date +%s%N) - t0) / 1000000)) ms, peak RSS ${hwm:-n/a} kB (VmHWM), exit $rc: $*"
  return $rc
}
check() { python hpc/fullbrain/check_records.py --panel "$PANEL" "$@"; }

log "== 0 tool versions and panel"
python hpc/fullbrain/manifest.py env
node site/scripts/fullbrain/fb_panel_build.mjs --panel "$PANEL" --check

log "== 1 unit tests on the compute node"
python -m pytest -q -p no:cacheprovider tests/test_nulls.py tests/test_surrogates.py tests/test_draws.py tests/test_fullbrain_stats.py

log "== 2 MuJoCo-wasm loads"
(cd site && node scripts/mj_node_test.mjs)

log "== 3 native closed loop, 4 s, one loom at 2 s"
T loom --graph native --seeds 1101 --secs 4 --threats 2000 --out "$SM/loom.ndjson"
check "$SM/loom.ndjson"

log "== 4 native brain-only, one stimulus (s1), one seed"
T openloop --graph native --stimuli s1 --seeds 1101 --out "$SM/e1.ndjson"
check "$SM/e1.ndjson"

log "== 5 one spoke of strength6 and of rewire2 from a hub (exit 2 = invariant failure fails the smoke job)"
for m in strength6 rewire2; do
  T python scripts/17_fullbrain_draws.py --method "$m" --hub-only --out "$SD"
  T python scripts/17_fullbrain_draws.py --method "$m" --index 0 --out "$SD"
done
python - "$SD" <<'PY'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    d = json.loads(f.read_text())
    print(f.name, {k: d.get(k) for k in ("role", "edges_changed_frac", "duplicates_w3", "invariants", "seconds")})
PY

log "== 6 ablation plumbing: zeroed LPLC2/LC4->DNp01 edges, runner reads the file and writes row s8's pools"
T python scripts/17_fullbrain_draws.py --method ablate_lplc2gf --index 0 --out "$SD"
python -c 'import json, sys; d = json.load(open(sys.argv[1])); print({k: d.get(k) for k in ("invariants", "edges_changed_frac")})' "$SD/ablate_lplc2gf.0.json"
T openloop --graph "$SD/ablate_lplc2gf.0" --stimuli s8 --seeds 1101 --out "$SM/ablate.ndjson"
check "$SM/ablate.ndjson"
python - "$SM/ablate.ndjson" "$PANEL" <<'PY'
import json, sys
r = json.loads(open(sys.argv[1]).readline())
s8 = next(s for s in json.load(open(sys.argv[2]))["stimuli"] if s["id"] == "s8")
print("row s8 pools:", {k: r["pools"][k] for k in (s8["P"], s8["Q"])}, "graph:", r.get("graph"))
PY
log "SMOKE PASSED: copy the wall times above into the report; nothing here changes the metric, seeds or B"
log "job-level peak memory: sacct -j ${SLURM_JOB_ID:-<jobid>} --format=JobID,Elapsed,MaxRSS"
