# Sourced by every full-brain job script (hpc/fullbrain/*.sbatch). Paths, environment, resume markers and the
# only places that call the draw generator (scripts/17) and the runners (site/scripts/fullbrain/fb_*.mjs).
# Plan: .conn-agents/tasks/fullbrain-plan-v2.md §6 and §7.1. Nothing here submits jobs.
ROOT=${FB_ROOT:-${CONN_ROOT:?set CONN_ROOT first: source hpc/site.env (see hpc/site.env.example)}}
export HOME="$ROOT/home"; mkdir -p "$HOME"     # the real $HOME is over its file quota: nothing may write there
ENV=$ROOT/env
REPO=$ROOT/repo
DRAWS=$ROOT/draws        # hubs, spokes (index <= KEEP_MAX kept for J3-J5), sidecars (always kept)
RES=$ROOT/results        # e1/ (gain 1), e1g/ (gain grid), e3/, e2/, e4/, legacy/  (J6 reads all *.ndjson below)
MAPS=$ROOT/maps          # fb_openloop --map output (native and index 0 of every condition)
DONE=$ROOT/done          # resume markers <job>/<method>.<index>[.<part>]; sha/ pins every draw's array hash
PANEL=config/fullbrain_panel.json
SEEDS=1101,1102,1103
GAINS=(0.5 0.7)
KEEP_MAX=18              # spokes 0-18 feed J3-J5; ≈ 175 draws × ≤ 42 MB ≈ 7 GB on scratch until J5 is done

export CONDA_PKGS_DIRS="$ROOT/cache/conda_pkgs" npm_config_cache="$ROOT/cache/npm" PIP_CACHE_DIR="$ROOT/cache/pip" \
       XDG_CACHE_HOME="$ROOT/cache/xdg" NUMBA_CACHE_DIR="$ROOT/cache/numba"
export PATH="$ENV/bin:$PATH" PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$CONDA_PKGS_DIRS" "$npm_config_cache" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR" \
         "$DRAWS" "$RES" "$MAPS" "$DONE/sha" "$ROOT/logs"
cd "$REPO"
[[ -x $ENV/bin/python && -x $ENV/bin/node ]] || { echo "no env at $ENV: run hpc/fullbrain/setup_env.sbatch first" >&2; exit 1; }

log() { printf '[%(%F %T)T] %s\n' -1 "$*"; }

# ---------------------------------------------------------------- resume
# done_or KEY CMD...: skip if KEY is marked done, else run CMD and mark KEY on success.
done_or() {
  local f=$DONE/$1
  if [[ -f $f ]]; then log "skip $1 (done)"; return 0; fi
  local t0=$SECONDS
  "${@:2}" || { log "FAILED $1"; return 1; }
  mkdir -p "$(dirname "$f")"; echo "$(date -Is) $((SECONDS - t0))s" > "$f"
  log "done $1 in $((SECONDS - t0)) s"
}

# expect FILE N: FILE holds N distinct (stim, seed, gain) records (a torn line from a killed run is ignored).
expect() {
  local n
  n=$(python - "$1" <<'PY'
import json, sys
keys = set()
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    keys.add((r.get("stim"), r["seed"], r.get("gain")))
print(len(keys))
PY
)
  [[ $n -eq $2 ]] || { log "ERROR $1: $n records, expected $2"; return 1; }
}

n_stims() { python -c 'import json, sys; print(sum(s.get("exp") == sys.argv[2] for s in json.load(open(sys.argv[1]))["stimuli"]))' "$PANEL" "$1"; }
n_seeds() { local s=${1//[^,]/}; echo $((${#s} + 1)); }

# ---------------------------------------------------------------- draws (scripts/17_fullbrain_draws.py)
graph_of() { if [[ $1 == native ]]; then echo native; else echo "$DRAWS/$1.$2"; fi; }
have_draw() { [[ -f $DRAWS/$1.$2.json && ( -f $DRAWS/$1.$2.u16 || -f $DRAWS/$1.$2.dst.u32 ) ]]; }

# verify_draw M I: the array named by the sidecar must hash to the sidecar's file_sha256 and to the pin in
# done/sha (written the first time the draw is seen). Runs on every use, so a changed, swapped or regenerated-
# differently array is rejected before anything simulates it.
verify_draw() {
  local side=$DRAWS/$1.$2.json pin=$DONE/sha/$1.$2 f want got
  read -r f want < <(python -c 'import json, sys; d = json.load(open(sys.argv[1])); print(d["file"], d["file_sha256"])' \
    "$side" 2>/dev/null) || { log "ERROR $1.$2: sidecar missing or without file/file_sha256"; return 1; }
  [[ -f $DRAWS/$f ]] || { log "ERROR $1.$2: array $f missing"; return 1; }
  got=$(sha256sum "$DRAWS/$f" | cut -c1-64)
  [[ $got == "$want" ]] || { log "ERROR $1.$2: $f hashes to $got, its sidecar records $want"; return 1; }
  if [[ -f $pin ]]; then
    [[ $(cat "$pin") == "$got" ]] || { log "ERROR $1.$2: $f hashes to $got, the pin records $(cat "$pin")"; return 1; }
  else echo "$got" > "$pin"; fi
}

# ensure_draws M I...: generate the missing draws of one method in one call (the sampler is built once), then
# verify every requested draw, the ones already on disk included.
# Exit status 2 = an invariant failed; the plan keeps such draws (never discarded or redrawn), so it is logged.
ensure_draws() {
  local m=$1; shift
  [[ $m == native ]] && return 0
  local need=() i rc=0
  for i in "$@"; do have_draw "$m" "$i" || need+=("$i"); done
  if ((${#need[@]})); then
    log "generate $m ${need[*]}"
    python scripts/17_fullbrain_draws.py --method "$m" --index "$(IFS=,; echo "${need[*]}")" --out "$DRAWS" || rc=$?
    if ((rc == 2)); then log "WARNING $m ${need[*]}: invariant failure reported (draws kept; see sidecars)"
    elif ((rc)); then log "ERROR draw generation failed for $m ${need[*]} (exit $rc)"; return 1; fi
  fi
  for i in "$@"; do verify_draw "$m" "$i" || return 1; done
}

drop_draw() { if (($2 > KEEP_MAX)); then rm -f "$DRAWS/$1.$2".u16 "$DRAWS/$1.$2".dst.u32; fi; }

# ---------------------------------------------------------------- runners (site/scripts/fullbrain)
openloop() { node site/scripts/fullbrain/fb_openloop.mjs --panel "$PANEL" --resume --quiet "$@"; }
loom() { node site/scripts/fullbrain/fb_loom.mjs --panel "$PANEL" --resume --quiet "$@"; }

# e1_run M I GAIN [runner args]: E1, ten stimuli × seeds 1101-1103. Gain 1 -> results/e1, others -> results/e1g.
e1_run() {
  local m=$1 i=$2 g=$3; shift 3
  local dir=$RES/e1/$m; [[ $g == 1 ]] || dir=$RES/e1g/$m
  mkdir -p "$dir"
  openloop --graph "$(graph_of "$m" "$i")" --exp E1 --seeds "$SEEDS" --gain "$g" --out "$dir/$m.$i.g$g.ndjson" "$@" &&
    expect "$dir/$m.$i.g$g.ndjson" $(($(n_stims E1) * 3))
}

# e3_run M I: E3 long runs of s1-s4 and the DNg100 dose runs (panel stimuli with exp "E3"), seeds 1101-1103.
e3_run() {
  mkdir -p "$RES/e3/$1"
  openloop --graph "$(graph_of "$1" "$2")" --exp E3 --seeds "$SEEDS" --gain 1 --out "$RES/e3/$1/$1.$2.ndjson" &&
    expect "$RES/e3/$1/$1.$2.ndjson" $(($(n_stims E3) * 3))
}

# e2_run M I SEEDS: closed-loop loom runs; one file per seed chunk so concurrent native band tasks never share a file.
e2_run() {
  local out=$RES/e2/$1/$1.$2.s${3%%,*}.ndjson
  mkdir -p "$RES/e2/$1"
  loom --graph "$(graph_of "$1" "$2")" --seeds "$3" --gain 1 --out "$out" && expect "$out" "$(n_seeds "$3")"
}

# e4_run COND: closed-loop recording of index 0 of one condition (four scenes), one file per condition.
e4_run() {
  mkdir -p "$RES/e4"
  node site/scripts/fullbrain/fb_record.mjs --panel "$PANEL" --graph "$(graph_of "$1" 0)" --cond "$1" \
    --seed "${SEEDS%%,*}" --gain 1 --out "$RES/e4/$1.json"
}

# task_items JOB: the "method index seeds grid" lines of this array task.
task_items() { python hpc/fullbrain/tasks.py "$1" --task "${SLURM_ARRAY_TASK_ID:?not an array task}"; }
manifest_check() { python hpc/fullbrain/manifest.py check; }
