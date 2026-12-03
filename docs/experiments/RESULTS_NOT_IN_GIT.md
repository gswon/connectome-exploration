# Results that are not in git

The experiments in [README.md](README.md) produced about **520 MB** of raw output under `results/lesion/`, plus the
full-brain run's records under `results/fullbrain/`. That is too large for the repository, so only the small, readable
outputs are committed (`.gitignore` enforces this):

| Committed | Not committed |
|---|---|
| `report_*.md`, `report_*.txt` (human-readable reports) | raw run records (`runs/*.ndjson`, `task_*.ndjson`) |
| `summary*.json` (machine-readable summaries) | job manifests (`manifest/`, up to 13 MB each) |
| `results/lesion/modelcheck/models/*.json` (the three frozen models of the adoption review) | per-seed calibration outputs (`calib*/`), refit search logs (`refit*/`), job logs (`logs_*.tgz`) |

## What is left out, by folder

| Folder | Size | Files | Contents | Regenerate with |
|---|---|---|---|---|
| `results/lesion/modelcheck/manifest/` | 224 MB | 60 | frozen job manifests for every model-check and adoption stage | `site/scripts/lesion/build_modelcheck.mjs`, `build_adopt.mjs` |
| `results/lesion/modelcheck/runs/` | 182 MB | 852 | raw records of Parts 3-5 | `hpc/lesion/modelcheck_*.sbatch`, `adopt_submit.sh` |
| `results/lesion/modelcheck/refit*/` | 13 MB | 33 | refit search logs and best configs | `hpc/lesion/modelcheck_refit*.sbatch` |
| `results/lesion/modelcheck/calib*/` | 2.3 MB | 576 | per-seed calibration scores | `hpc/lesion/modelcheck_calib*.sbatch` |
| `results/lesion/phaseA/` | 40 MB | 114 | Phase A manifests and records | `build_phaseA*.mjs`, `hpc/lesion/phaseA_w*.sbatch` |
| `results/lesion/a2b/` | 19 MB | 30 | A2b manifests and records | `build_a2b.mjs`, `hpc/lesion/a2b.sbatch` |
| `results/lesion/hpc/` | 17 MB | 119 | X1-X3 lesion records | `hpc/lesion/lesion.sbatch` |
| `results/lesion/stage1/`, `stage1b/` | 4.7 MB | 29 | lesion control records and manifests | `build_manifest.mjs`, `hpc/lesion/controls*.sbatch` |
| `results/lesion/pilot/`, `smoke*/`, `check/` | < 1 MB | 12 | local pilot and smoke-test runs | `site/scripts/lesion/fb_lesion.mjs` |
| `results/fullbrain/` | ~570 MB | — | full-brain shuffle records and hub draws | `hpc/fullbrain/` (see its README) |

The original outputs are kept outside the repository by the author. Every stats script asserts that its input set is
complete before writing a report, so a regenerated run either reproduces the committed report or fails loudly.

Regeneration needs the MaleCNS graph data (see `docs/HANDOFF.md`, "Regenerate data") and a SLURM cluster; the measured
cost of all Nov 21-22 runs was about 115 CPU-hours.
