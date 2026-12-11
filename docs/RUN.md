# Run and analyze

Run these commands from the lab root. Python’s standard library is enough for the demo, archive verification and SLURM planner. Install the analysis packages for NMF, permutations and interval estimates.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix site
mkdir -p runs
```

## Reproduce the ten-trial analysis

```sh
python scripts/run_three_cue_dry.py results/three_cue_lesion_smoke --verify-only
python scripts/three_cue_contrasts.py results/three_cue_lesion_smoke runs/paired.csv \
  --first-seed 701 --seeds 1 --wiring native --targeted-only --dry-run \
  --intact-dir results/three_cue_pilot \
  --latent-scores results/three_cue_lesion_smoke/nmf_scores.csv
python scripts/three_cue_mask_loadings.py results/three_cue_pilot/nmf/basis.npz runs/loadings.csv
```

Read `paired.csv` for behavior, `paired.latent.csv` for the same contrasts by NMF factor, and `loadings.csv` for neuron-identity permutation tests. An empty cell marks an unrecorded condition. The [archived paired table](../results/three_cue_lesion_smoke/paired.csv) is the expected behavioral output.

## Collect ten new lesions

First record four matched intact controls with the current fixed food source. Then run the ten scheduled lesions. This creates 14 fresh trials in total.

```sh
run_root="$PWD/runs/fixed-food"
mkdir -p "$run_root/intact"
for cue in blank loom female food; do
  (cd site && node scripts/three_cue_trial.mjs "$run_root/intact" native 701 "$cue") || exit 1
done
python scripts/run_three_cue_dry.py "$run_root/lesions" --intact-dir "$run_root/intact"
python scripts/three_cue_nmf.py project results/three_cue_pilot/nmf/basis.npz "$run_root/scores.csv" \
  "$run_root"/intact/native-701-* "$run_root"/lesions/native-701-*
python scripts/three_cue_contrasts.py "$run_root/lesions" "$run_root/paired.csv" \
  --first-seed 701 --seeds 1 --wiring native --targeted-only --dry-run \
  --intact-dir "$run_root/intact" --latent-scores "$run_root/scores.csv"
```

Projecting onto the frozen pilot basis aligns this descriptive comparison. For a new confirmatory study, fit the basis on independent discovery trials with `three_cue_nmf.py fit` and project the held-out trials.

## Scale to SLURM

The [example plan](../results/three_cue_design/fixed_graphs_10000.json) has 10,000 seeds × four cues (including blank) × seven interventions × two wirings. That is 560,000 trials split into 20,000 shards. Planning alone launches zero simulations. Set your cluster account, partition and scratch path before submitting.

```sh
python scripts/three_cue_batch.py plan runs/study.json --trials 10000
sbatch --array=0-99%10 hpc/three_cue.sbatch "$PWD/runs/study.json" /absolute/scratch/three-cue 0
```

This submission runs the first 100 shards with up to ten workers. Set the final offset argument to 100 for the next 100 shards, continuing to 19,900 for the full example. Workers verify input hashes and resume completed trials. The default families are native and one global weight shuffle. To supply independently generated draws, pass `--families families.json` to the planner with a mapping from family name to a list of absolute draw basenames. Keep one native reference family.

After collection, create one behavioral CSV per graph. For the default plan, set `campaign` to the output subdirectory named by the plan hash:

```sh
mkdir -p runs/paired
for wiring in native global; do
  python scripts/three_cue_contrasts.py "$campaign/$wiring/g00000" "runs/paired/$wiring.csv" \
    --wiring "$wiring" --first-seed 10001 --seeds 10000 || exit 1
done
python scripts/three_cue_combine.py runs/study.json runs/paired runs/combined
```

`combined.csv` contains within-wiring effects and shuffle-minus-native effects. For multiple graph draws, supply one contrast file per draw using its scheduled seed range. For a behavioral double-dissociation decision, add `--criteria frozen_criteria.json` with the prespecified positive values of `scale_cm`, `intact_floor_cm`, `impairment_min_cm` and `spared_margin_cm` for each of food and loom. See [Study design](STUDY.md) for the interpretation.

## Present the recordings

The [main demo](../site/public/three-cue/demo.html) compares archived recordings and can launch new trials through the local server. The [ten-trial replay](../site/public/three-cue/index.html) also works offline. Rebuild the 3D renderer with `npm run build --prefix site`. Regenerate the archived comparisons and ten-trial replay with `python scripts/export_three_cue_demo.py` and `python scripts/export_three_cue_replay.py`.

For public viewing, start the replay server and tunnel in separate terminals:

```sh
python scripts/serve_three_cue_demo.py --port 8766 --replay-only
cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8766
```

## Live lab

The lab at `/lab/` is a browser version of the trial runner. Each fly runs in its own Web Worker with the same MaleCNS graph, LIF kernel, FlyVis eyes, FlyBody model and MuJoCo 3.13.0 WebAssembly build. The worker drives the fly through [the lab protocol module](../site/src/three-cue-protocol.js). That module reproduces [the headless runner](../site/scripts/three_cue_trial.mjs) one millisecond at a time: the same settle period, cue onset, lesion at onset, matched-blank rules, retinal screen, antennal pulse and 50 ms spike bins. The runner itself is unchanged, so the input digests pinned in frozen SLURM plans stay valid.

| Control | Choices |
| --- | --- |
| Cue | Loom, female, food and blank · vinegar pulse and pulse blank · looming expansion, contraction, luminance control and blank · pursuit moving target and blank |
| Seed | Any positive integer. A seed and its matched blank share every step before onset. |
| Wiring | Native weights, the supplied global shuffle, every `.u16` weight draw or `.dst.u32` partner draw under `site/public/data/nulls`, `runs/` or `--graphs DIR`, and draws uploaded from the page. Each draw must follow the native edge order. |
| Intervention | Intact, the six three-cue masks, the six benchmark masks, or an uploaded `{"name": …, "body_ids": […]}` file. Outgoing effective weights are zeroed at onset. |
| State | Baseline, or for pursuit cues the courtship proxy that drives the `pC1_` cells at 100 Hz |
| Fly B | Off, or a second fly with its own wiring, intervention and state. Its cue is the same as fly A's or the matched blank. |

The page shows the following for each fly:

- the articulated MuJoCo body with the threat, female decoy, odour plume, antennal pulse or retinal disk
- a behaviour trace: thorax height, distance gained toward the target, ground speed or yaw velocity
- mean firing in a chosen population, such as LPLC2, the giant fibre, LC10a, pC1, olfactory receptor neurons, γ Kenyon cells, MBONs, descending neurons or the silenced cells
- a front-view map of every neuron's last 50 ms bin, with the silenced cells ringed
- for visual cues, the luminance in each of the 721 columns per eye

When a trial ends, the page reports the endpoint from the study design for each fly. With fly B on, it also gives the difference between the two flies. Recordings made in the browser are not saved. Use the headless runner for data.

Spike counts from the browser can differ from the headless runner's, even though the code is the same. The browser's JavaScript engine computes `Math.exp`, `Math.sin`, `Math.pow` and other transcendental functions with different last-bit rounding from the engine in Node 22. In one tested browser, Chromium 153, nearly all of them differed. A one-bit difference in the body or sensory code can flip a single spike or contact, and the trajectories then drift apart. In testing, three archived trials were bit-identical in Chromium 153: native loom, native looming expansion and shuffled-wiring food. Native food diverged about 100 ms after onset. Use the lab to explore conditions and see the experiment. Record results with the headless runner.

The simulation is slow. Each worker advances one simulated millisecond at a time and posts a frame every 10 ms of simulated time. The heads-up display shows the current speed as a fraction of real time and the time left. Pause, step one millisecond and stop act on both flies.

The page needs cross-origin isolation for the shared WebAssembly memory. The demo server sends those headers and gzip-compresses the data files. The first run downloads about 95 MB uncompressed. The server only reads files; it never writes and never runs the simulation for the lab. For public viewing, add `--replay-only` to turn off server-side runs, and expose the server through a tunnel as in [Present the recordings](#present-the-recordings). The lab stays available and runs in each viewer's own browser.

To confirm that the lab's protocol module still matches the archive, replay archived trials through it headlessly:

```sh
(cd site && node scripts/check_lab_protocol.mjs ../results/three_cue_fixed_food/native-701-blank \
  ../results/benchmarks/native-703-expansion-LPLC2 ../results/benchmarks/native-704-moving-courtshipProxy)
```

Each line reports whether the spike counts, body poses, retinal frames and cut-edge count are identical to the recording.
