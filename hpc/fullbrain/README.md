# Full-brain shuffle jobs (NYU HPC)

Plan: `.conn-agents/tasks/fullbrain-plan-v2.md` §6 and the metric amendment `fullbrain-plan-v2-metric.md`. The lead submits; nothing here submits itself.
Every job script starts with `export HOME=$ROOT/home`, because the real `$HOME` is over its file quota. Every cache also lives under `$ROOT/cache`.

| File | Role |
|---|---|
| `setup_env.sbatch` | One-time env build (lead's file): conda env at `$ROOT/env` and `npm ci` |
| `common.sh` | Paths, env, resume markers (`done_or`), draw generation with hash pinning, runner calls |
| `tasks.py` | Array task tables. Method lists, B and seeds come from `scripts/18_fullbrain_stats.py` |
| `manifest.py` | `init` / `check` / `env` / `hub` / `finalize` of `$ROOT/manifest.json` |
| `check_records.py` | smoke-job check that runner output carries every field the stats read |
| `dryrun/` | mock root (`make_root.py`), mock runner (`mock_node.py`) and mock generator (`mock_draws.py`) for dry runs off the cluster; the shell tests in `tests/test_fullbrain_stats.py` use them |
| `smoke.sbatch` | S: technical smoke (§6 table). It never computes T |
| `j1_hubs.sbatch` | J1, 8 tasks: 6 hubs, ablation + legacy collision count, native E1 (seeds 1101–1103 with maps, then only the 17 band seeds 1104–1120, 170 records) |
| `j2_e1.sbatch` | J2, 206 tasks: E1 on every confirmatory draw (≤ 8 per task, one method) + descriptive graphs |
| `j3_desc.sbatch` | J3, 44 tasks: E3 long/dose on native + spokes 0–18 + descriptive; gain grid 0.5/0.7 on native + confirmatory spokes |
| `j4_loom.sbatch` | J4, 49 tasks: E2 closed loop on the J3 graphs; tasks 44–48 run native band seeds 1104–1120 |
| `j5_record.sbatch` | J5, 12 tasks: E4 recordings, index 0 of each map condition |
| `j6_stats.sbatch` | J6: `manifest.py finalize`, then the stats script writes `$ROOT/page`. Exit 0 = complete, 2 = confirmatory set incomplete, 3 = only descriptive runs incomplete |

## Order

```sh
ssh <netid>@<cluster-login-host>
cd "$CONN_ROOT/repo" && source hpc/site.env && mkdir -p ../logs
sbatch hpc/fullbrain/smoke.sbatch            # read logs/conn-fb-smoke_<id>.out; it must end with SMOKE PASSED
# After freezing the panel ("frozen": true) and uploading it: on the Mac, get the plan hashes with
#   shasum -a 256 .conn-agents/tasks/fullbrain-plan-v2.md .conn-agents/tasks/fullbrain-plan-v2-metric.md
#   git -C connectome-exploration rev-parse HEAD
# then once, on the login node (it only hashes files, about a second):
../env/bin/python hpc/fullbrain/manifest.py init --plan fullbrain-plan-v2.md=<sha> \
    --plan fullbrain-plan-v2-metric.md=<sha> --commit <hex>
J1=$(sbatch --parsable hpc/fullbrain/j1_hubs.sbatch)
J2a=$(sbatch --parsable --dependency=afterok:$J1 --array=0-102%32 hpc/fullbrain/j2_e1.sbatch)
J2b=$(sbatch --parsable --dependency=afterok:$J1 --array=103-205%32 hpc/fullbrain/j2_e1.sbatch)
J3=$(sbatch --parsable --dependency=afterany:$J2a:$J2b hpc/fullbrain/j3_desc.sbatch)
J4=$(sbatch --parsable --dependency=afterany:$J2a:$J2b hpc/fullbrain/j4_loom.sbatch)
J5=$(sbatch --parsable --dependency=afterany:$J2a:$J2b hpc/fullbrain/j5_record.sbatch)
sbatch --dependency=afterany:$J3:$J4:$J5 hpc/fullbrain/j6_stats.sbatch
```

- Every J1–J5 task first runs `manifest.py check`. It fails if the panel is not frozen, or if any hashed file differs from `init`: code, panel, `site/public` data, or this folder except `*.md`.
- J3–J5 depend on J2 with `afterany`, so a failed J2 task does not cancel them. They regenerate any draw they need.

## Resume and failures

- Each finished unit writes a marker `$ROOT/done/<job>/<method>.<index>[.<part>]`, and a rerun skips it. Runner outputs are append-only (`--resume`), and a torn last line is ignored. To retry failed tasks: `sacct -j <id> --format=JobID,State | grep -v COMPLETED`, then `sbatch --array=<ids>%32 <same script>`.
- Every use of a draw (`ensure_draws`, whether the draw was just generated or already on disk) checks the array named in its sidecar against the sidecar's `file_sha256` and against the pin in `$ROOT/done/sha/`, written the first time the draw is seen. Any mismatch fails the task.
- Exit 2 from `scripts/17` means an invariant failed. The draw is kept and logged, never redrawn (plan §2.2). The exception is a hub, which fails J1.
- J6 exits 2 while any confirmatory draw is missing. It still writes the page files, but without p-values or Holm.
- J6 exits 3 when E1 is complete but E2, E3 long/dose or gain-grid runs are missing. `summary.json` then has `descriptive_incomplete: true`, and `descriptive_coverage` lists each missing graph and seed. A graph with a missing seed is left out of the descriptive distributions; it is never averaged over fewer seeds.
- Dry run off the cluster (bash ≥ 4 and GNU coreutils): `FB_ROOT=$(python hpc/fullbrain/dryrun/make_root.py /tmp/fbdry)`, then run any job as `FB_ROOT=... SLURM_ARRAY_TASK_ID=<t> bash $FB_ROOT/repo/hpc/fullbrain/<job>.sbatch`.

## Disk

- Draws with index ≤ 18 stay on scratch for J3–J5, about 7 GB (est.). Higher indices are deleted after their E1 runs; sidecars are always kept.
- After J6, delete spokes 1–18 and keep index 0:
  `find $ROOT/draws -regextype egrep -regex '.*\.([1-9]|1[0-8])\.(u16|dst\.u32)' -delete`
- Smoke outputs go to `$ROOT/smoke`, outside `results/`, so the stats never read them.

## Download (scratch can be purged)

Copy these back to the Mac:
- `$ROOT/page` (page data, to `site/public/data/fullbrain/`)
- `$ROOT/results` (run records, to `results/fullbrain/`, git-ignored)
- `$ROOT/draws/*.json` and `$ROOT/draws/*.hub.*`
- `$ROOT/manifest*.json`, `$ROOT/manifest.d/`
