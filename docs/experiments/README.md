# In-silico experiments on the MaleCNS LIF model (Nov 2026)

This folder is the guide to the experiments run on the whole-CNS spiking (LIF) model of the male fruit fly
between 2026-11-11 and 2026-11-22: what each experiment tested, which code ran it, and where its report is.

- [decision-memo.md](decision-memo.md): the final decision memo of the adoption review (Part 7).
- [RESULTS_NOT_IN_GIT.md](RESULTS_NOT_IN_GIT.md): the large raw results that are not committed, and how to regenerate them.

## How the code is laid out

Every experiment follows the same pipeline:

| Step | Where | What it does |
|---|---|---|
| 1. Build | `site/scripts/lesion/build_*.mjs` | Writes a frozen JSON **manifest**: graphs, lesions, stimuli, seeds, windows. |
| 2. Run | `site/scripts/lesion/fb_lesion.mjs`, `fb_screen.mjs`, `site/scripts/fullbrain/fb_*.mjs` | Runs the brain-only LIF model on each manifest task and writes NDJSON records. |
| 3. Submit | `hpc/lesion/*.sbatch`, `hpc/fullbrain/*.sbatch` | SLURM array jobs that call the runner on the cluster. |
| 4. Analyse | `scripts/NN_*_stats.py` | Reads the records, checks they are complete, writes `report_*.md` and `summary*.json`. |
| 5. Report | `results/lesion/**/report_*.md` | The committed reports (raw records are not committed). |

Contract tests guard the runners: `site/scripts/lesion/test_screen.mjs`, `site/scripts/lesion/test_edgegain.mjs`,
and the Python tests in `tests/` (`test_draws.py`, `test_fullbrain_stats.py`, `test_methods_export.py`).

### Running on a SLURM cluster

The job scripts read your cluster account and working folder from environment variables, so no personal paths are in git:

```sh
cp hpc/site.env.example hpc/site.env      # fill in CONN_ROOT and SBATCH_ACCOUNT (hpc/site.env is git-ignored)
cd "$CONN_ROOT/repo" && source hpc/site.env && mkdir -p ../logs
sbatch hpc/lesion/lesion.sbatch           # example: the X1-X3 lesion study
```

Each job sets `HOME` and the caches under `$CONN_ROOT` and uses the Python/Node environment in `$CONN_ROOT/env`
(see `hpc/fullbrain/setup_env.sbatch`). Analysis scripts run locally with `PYTHONPATH=src python scripts/NN_*.py <results dir>`.

### Common settings

Unless stated otherwise: brain-only open-loop LIF, edges with at least 6 synapses, windows settle 200 ms / rest 500 ms /
drive 1,000 ms, drive rate 100 Hz on the stimulated cells, 0.5 ms time step. "Background" means all olfactory receptor
neurons (ORNs) firing at a fixed low rate; the calibrated model was fitted at 6 Hz.

---

## Part 0: shuffle methods and the full-brain shuffle study (Nov 11-12)

| | |
|---|---|
| Tested | Do random rewirings (null models) of the full 165k-neuron brain destroy its stimulus-specific responses? |
| Ran | 8 shuffle methods × 19 draws, the same stimulus panel on every brain, then permutation statistics with Holm correction. |
| Code | `scripts/16_export_methods.py` + `site/methods.html`, `site/src/methods/` (explainer page on a toy graph); `src/mcns_nulls/draws.py`, `scripts/17_fullbrain_draws.py` (draws); `site/scripts/fullbrain/` (runners); `hpc/fullbrain/` (job chain J1-J6, see its README); `scripts/18_fullbrain_stats.py`; `site/fullbrain.html`, `site/src/fullbrain/` (results page). |
| Result | Native score 0.367; no shuffle method significantly worse after Holm (smallest raw p 0.025). |

## Part 1: lesions on the looming → giant fiber (GF) escape pathway (Nov 21)

| Experiment | Tested | Ran | Code | Report |
|---|---|---|---|---|
| Pilot | First look at targeted cuts | 200 local runs | `fb_lesion.mjs`, `scripts/19_lesion_stats.py` | `results/lesion/pilot/` (raw only) |
| X1 | Does cutting loom input to the GF (L3) spare the other escape DNs, and the reverse cut (L4) spare the GF? | 6 lesions × 3 stimuli × 20 seeds | `fb_lesion.mjs`, `hpc/lesion/lesion.sbatch`, `scripts/19_lesion_stats.py` | `results/lesion/hpc/report.md` |
| X2 | Is the effect just the number of synapses cut? | 5,000 random size-matched lesions per target | same | same |
| X3 | Does the dissociation need the exact wiring? | L0/L3/L4 on 171 shuffled brains (9 methods × 19 draws) | same | same |
| C1 | Is loom input special, or does the GF just lose active input? | Equal delivered-input cuts of loom vs other active input, 5 doses | `build_manifest.mjs`, `hpc/lesion/controls.sbatch`, `controls_b.sbatch`, `scripts/21_lesion_controls_stats.py` | `results/lesion/stage1/`, `stage1b/` reports |
| C2 | Is "loses everything when loom input is cut" special to DNp02/04/11? | Single-type loom-input cuts of 15 loom-recipient DN types | same | same |

Result: clean double dissociation (L3: GF −29%, DNs −0.8%; L4: DNs −97%, GF −0.5%), unmatched by 5,000 random lesions
and kept in 171/171 shuffled brains. At matched delivered input, loom and other active input cuts do equal damage.

## Part 2: exploratory screens (Phase A, Nov 21)

| Experiment | Tested | Code | Report |
|---|---|---|---|
| A1 | Which non-loom inputs keep the GF firing after L3? Single and pairwise cuts of 205 input types | `build_phaseA.mjs`, `build_phaseA_w2.mjs`, `fb_screen.mjs`, `hpc/lesion/phaseA_w1.sbatch`, `phaseA_w2.sbatch`, `scripts/22_phaseA_stats.py`, `23_phaseA_w2_stats.py` | `results/lesion/phaseA/` reports |
| A2 | Do appetitive and aversive cues recruit reward (PAM) vs punishment (PPL1) dopamine neurons? | same | same |
| A3 | Does which LPLC2/LC4 cells fire matter beyond how much input they deliver? | same | same |

Result: GF backup routes DNp70, PVLP122, PVLP151; no valence specificity (every strong odour spread through the whole
antennal lobe); only delivered input predicts the GF.

## Part 3: diagnosing the antennal lobe (A2b and model check, Nov 21-22)

| Experiment | Tested | Code | Report |
|---|---|---|---|
| A2b | Background dependence of the AL; which cuts stop the spread; odour selectivity gate | `build_a2b.mjs`, `fb_screen.mjs`, `hpc/lesion/a2b.sbatch`, `scripts/24_a2b_stats.py` | `results/lesion/a2b/` |
| D | Which pathway carries the AL "ignition" | `build_modelcheck.mjs` (stage D), `hpc/lesion/modelcheck_D.sbatch`, `scripts/25_modelcheck_stats.py` | `report_D.md` |
| S1 | Ignition incidence over a grid of excitatory-LN → PN and ORN gains | stage S1, `modelcheck_S1.sbatch`, `scripts/26_modelcheck_S1_stats.py` | `report_S1.md` |
| S2 | Odour selectivity and preserved responses for the settings that pass S1 | stage S2, `modelcheck_S2.sbatch`, `scripts/27_modelcheck_S2_stats.py` | `report_S2.md` |

Result: at any background of 1 Hz or more the AL locks into a self-exciting loop (PN → LN → excitatory LN → PN), all-or-none
per seed; the calibrated model always runs in this state. Weakening excitatory LN → PN makes odours selective but silences
Kenyon cells.

## Part 4: model repair exploration (Nov 22)

All stages are built by `site/scripts/lesion/build_modelcheck.mjs` (one stage per manifest), run by `fb_screen.mjs` through
`hpc/lesion/modelcheck_stage.sbatch` / `modelcheck_group.sbatch` (or the stage-specific `modelcheck_*.sbatch`), and analysed
by the stats script listed. Reports are in `results/lesion/modelcheck/`.

| Stage | Tested | Stats script | Report |
|---|---|---|---|
| K1, K2, K3 | Kenyon-cell (KC) threshold, multi-glomerulus odours, alternative KC routes | `28_*`, `29_*` (stage name as 2nd argument) | `report_K1.md`, `report_K2.md`, `report_K3.md` |
| L, L2 | X1 lesions and GF backup routes in a non-igniting model | `30_*`, `35_*` | `report_L.md`, `report_L2.md` |
| V, V2 | Reward vs punishment dopamine recruitment; intensity-matched valence; lateral-horn cut | `31_*`, `35_*` | `report_V.md`, `report_V2.md` |
| C, P, P2 | 30-seed long-window stability; PAM reachability; restoring weak PAM inputs | `32_*`, `33_*` | `report_C.md`, `report_P.md`, `report_P2.md` |
| H, O | Hunger (octopamine) state; odour decoding from PN and KC | `34_*` | `report_H.md`, `report_O.md` |
| U, MD | Leg sugar → backward walking (MDN) and its carriers | one-off analysis, not in the repo | `report_U.md`, `report_MD.md` |
| Cal | Original calibration objective for each candidate | `36_*` | `report_calib.md` |
| Refit | Cross-entropy refits of 8 global parameters with fixed candidate gains | `calib_search_gain.mjs`, `modelcheck_refit.sbatch` | `report_calib.md` |
| R1/R2, RN1/RN2, RV1/RV2, RD1/RD2 | Stability and behaviour battery of refit models; dt 0.25 ms check | `37_*` (stage pair as arguments) | `report_R*.md` |
| S1L, MT | Excitatory LN → LN persistence; which loops *maintain* persistent states (late cuts) | `38_*`, `42_*` | `report_S1L.md`, `report_MT.md` |
| D2, D3, D4, N0 | Locating persistent assemblies with pre-installed cuts | one-off analysis, not in the repo | `report_D2.md`, `report_D3.txt`, `report_D4.md`, `report_N0.txt` |
| v2, Cal v2 | Objective v2 = v1 + no-persistence term; refits and rescoring | `calib_eval_v2.mjs`, `modelcheck_refit_v2.sbatch`, `39_*` | `report_calib_v2.md` |
| F, F2, X2F | Headline experiments repeated under the refit candidates | `40_*` (stage as argument), `41_*` | `report_F.md`, `report_F2.md`, `report_X2F.md` |
| Held-out | 3 refit restarts per arm, scored on new seeds | `43_*` | `report_heldout.md` |
| AP | APL feedback and KC sparseness (after Lin et al. 2014) | `44_*` | `report_AP.md` |
| LW | 10 s window, 30-seed stability of the final candidate | `45_*` | `report_LW.md` |

Result: the AL loop hides defects (sugar → backward walking, unrecruitable PAM, non-specific KC code). Removing it (the
**N1** change: excitatory-LN chemical outputs onto the AL × 0.1) exposes a second persistent system in the VNC that holds
wing motor neurons at 80-140 Hz (3-12 Hz in real flight).

## Part 5: formal adoption review of N1 (Nov 22)

| Step | Code | Output |
|---|---|---|
| Edge-gain resolver with hash check | `site/src/edgegain.js` | used by the runtime and the calibration path |
| Frozen model files | `site/scripts/lesion/model_artifact.mjs` | `results/lesion/modelcheck/models/*.json` |
| Parity test: runtime graph = calibration graph | `site/scripts/lesion/test_edgegain.mjs` | 9/9 checks |
| Calibration evaluator options (`bgOrn`, `alState`) | `site/scripts/calib_eval.mjs` | default output unchanged |
| Closed-loop behaviour harness | `site/scripts/lesion/behavior_pilot.mjs` | E4 records |
| Manifests and submission | `site/scripts/lesion/build_adopt.mjs`, `hpc/lesion/adopt_submit.sh`, `adopt_E4.sbatch` | 442 tasks |
| Statistics | `scripts/46_adopt_E12_stats.py`, `47_adopt_E3_stats.py`, `48_adopt_E4_stats.py` | `report_adopt_E12.md`, `report_adopt_E3.md`, `report_adopt_E4.md` |

Result: N1 passes AL stability, odour selectivity and the lesion dissociation, but fails the walking-drive floor and the
multi-odour KC code. No model passed all five pre-registered gates. See [decision-memo.md](decision-memo.md).

---

## Plan references in code comments

Many headers cite planning notes as `.conn-agents/tasks/<name>.md`. Those notes are private working files and are not in
this repository; this guide summarises them:

| Name in comments | Section here |
|---|---|
| `shuffle-methods-plan*.md`, `fullbrain-plan*.md` | Part 0 |
| `lesion-pilot-plan.md`, `lesion-hpc-plan.md`, `lesion-controls-plan.md` | Part 1 |
| `explore-shortlist.md`, `phaseA-plan.md` | Part 2 |
| `phaseA2b-plan.md`, `model-check-plan.md`, `model-check-S-plan.md` | Part 3 |
| `explore-5h-record.md` | Part 4 |
| `adoption-review-plan.md`, `adoption-review-memo.md` | Part 5 and [decision-memo.md](decision-memo.md) |

## Limits

- One connectome (one male fly): seed-to-seed spread measures model noise, not fly-to-fly variation.
- No gap junctions in the graph, so electrical links (GF → jump muscle, excitatory LN → PN) cannot be represented.
- All results describe this model, not direct claims about real flies.
