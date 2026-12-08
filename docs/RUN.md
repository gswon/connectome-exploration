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
