# Neural benchmarks in the MuJoCo 3 lab

[Recorded-trial viewer](../site/public/three-cue/benchmarks.html) · [Original vinegar fluorescence benchmark](VINEGAR.md)

Every new recording uses the 165,122-neuron connectome, a freely moving male, MuJoCo 3.13.0, 50 ms spike-count bins and 25 ms joint transforms. Time zero is the start of stimulus presentation, including the static pre-motion hold for looming. Each matched blank uses the same seed, graph, intervention, state, retinal background and duration.

| Assay | Prescribed stimulus and reference | Interpretation |
|---|---|---|
| Vinegar | Four seconds of baseline, bilateral three-second pulse, three seconds of recovery. Aragon Figure 6, three flies. | The original filtered γ Kenyon-cell score uses all 1,557 annotated γ cells. The new paired contrast uses mean firing rate during the pulse. [Workbook and scoring method](VINEGAR.md) |
| Looming | Klapoetke Figure 2d–e, dark disk on 50% grey, 40 ms r/v, 90° final diameter. The initial diameter is taken as 5° from the trajectory. Two-second holds before and after motion. Contraction reverses the angular trajectory. A stationary 60° aperture changes intensity uniformly according to the authors’ luminance equation, clamped to black when the disk fills the aperture. | Average the 185 LPLC2 cells. Report blank-adjusted mean and peak from motion onset through one second after expansion. The biological summary is a graphical estimate of the group peak in eight flies, three repeats per fly. The source figure has overlapping individual marks. Supplementary Tables 1–3 cover genotypes, anatomy and behavior. [Figure 2](https://www.nature.com/articles/nature24626/figures/2) |
| Pursuit | Hindmarsh Sten Figure 2d and single-target methods. A 28° dark disk traverses a symmetric 75° arc at 75°/s, then reverses. One two-second cycle per pilot trial. The simulation uses normalized black on grey. The paper uses dark blue on light blue. | Compare target minus blank in each state, then courtship proxy minus baseline. Keep left and right LC10a firing rates and signed yaw velocity toward target. The six flies’ individual LC10a moving and courting traces cover three cycles in the source workbook. Comparisons use a mean for each fly. [Figure 2 source workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03714-w/MediaObjects/41586_2021_3714_MOESM12_ESM.xlsx) |

Visual trials provide an open-loop screen in head-centred angular coordinates. Both eyes sample their own FlyVis column directions at 50 Hz. Each update records the delivered angular geometry, screen intensities, number of affected columns and hash of the bilateral luminance array. The photoreceptor and mapped FlyVis drives enter the connectome using its existing visual front end. There is no other fly or threat object to trigger the simulator’s direct LC10 or looming scaffold. The runner audits whether the FlyVis mapping directly targets either measured population.

The state intervention supplies 100 Hz to the exact body IDs annotated with the prefix `pC1_` throughout baseline, stimulus and recovery. This is an imposed model proxy. The local annotations do not identify the intersection targeted by the published male P1 driver. The trial metadata lists every driven body ID. The comparison measures state sensitivity under this particular intervention.

## Run and collect

From the lab root in the project Python environment, the following commands freeze a ten-trial pilot and a full campaign. Supply a fresh manifest filename when changing the design. Submit the array on a configured SLURM host with the data, Node dependencies and Python environment installed. For the checked-in pilot, use its existing manifest.

```sh
mkdir -p runs/benchmarks runs/campaign
python scripts/benchmark_campaign.py plan runs/benchmarks/pilot.json --pilot
python scripts/benchmark_campaign.py plan runs/campaign/full.json --first-seed 10001 --seeds 4
python scripts/check_benchmark_design.py config/neural_benchmarks/slurm.json
sbatch --array=0-2079 slurm/neural_benchmarks.sbatch config/neural_benchmarks/slurm.json runs/benchmarks/full
python scripts/benchmark_campaign.py run runs/benchmarks/pilot.json runs/benchmarks/pilot 0
python scripts/collect_benchmarks.py results/benchmarks/pilot.json results/benchmarks runs/benchmarks/scores.json --native-701
(cd site && node scripts/verify_benchmark_retina.mjs ../results/benchmarks/*/trial.json)
python scripts/serve_three_cue_demo.py --replay-only --port 8765
```

Open `/benchmarks.html` on that server. Collect after every requested row has completed. To regenerate the viewer data add `--replay site/public/three-cue/benchmark-replays.json` to collection. Workers use one array index per recording and publish directories by atomic rename. Retrying a finished row checks the identity, full-count digest, intervention and wiring. Use a separate output root for each frozen campaign.

The full design has four seeded behavioral replicates of every condition on native wiring, the supplied global shuffle and two independently generated weight permutations. Each draw uses exactly the same seeds. Supply `--graphs families.json` to add a mapping from a family to a list of custom graph paths (weight, destination, or paired arrays). Graph paths resolve from `site/`. Use `--draw-seeds` to select independent weight-shuffle seeds. Content fingerprints cover effective partner and weight arrays. A custom output label includes their joint digest. The supplied shuffle’s generation seed is unknown.

All tasks cross intact, the existing six masks, two visual population masks, their union, and three size-, side- and superclass-matched random masks. The new fixed controls were drawn without replacement from neurons outside the visual union using a Python random generator initialized at 701, in LPLC2, LC10a, union order. Use `scripts/benchmark_masks.py OUTPUT.json A.json B.json` for another union or add `--random-seed 123 --exclude visualUnion.json` for a matched random draw. Pass additional masks with repeated `--mask`. Outgoing effective weights are zeroed at stimulus onset, and checked again at trial end. Downstream firing uses the fixed set of one-hop native anatomical targets excluding the primary cells, across all wirings. The raw population traces cover baseline through recovery.

The collector hashes the complete all-neuron prestimulus matrix in each stimulus/blank pair and checks matching drive within state, pulse timing, matrix identity, pose timestamps and wiring. It reports per-seed stimulus-minus-blank traces, then lesion-minus-intact, proxy-minus-baseline and draw-minus-native contrasts. Family summaries average matched seeds within each draw first. The historical native vinegar recordings retain their original pose summaries. New trials additionally archive full articulated poses in `poses.ndjson.gz`.

## Held-out analysis

Choose discovery and held-out seed sets before examining scores. Fit one NMF basis using discovery trials from the chosen tasks. Use that same basis and neuron order for every projection. The explicit held-out flag rejects overlap with the training seeds.

```sh
python scripts/three_cue_nmf.py fit runs/basis DISCOVERY_TRIAL_DIR ...
python scripts/three_cue_nmf.py project runs/basis/basis.npz runs/heldout.csv --held-out HELD_OUT_TRIAL_DIR ...
```

The optional reciprocal test uses `collect_benchmarks.py --held-out-seeds SEED ...`. Each specified seed must have native intact, both reciprocal cuts and their matched random controls on looming expansion and proxy-state pursuit. Intact downstream mean stimulus-minus-blank must reach 1 spike/s/cell on both tasks. A target cut must impair the downstream readout by at least 50%. Reciprocal and random cuts must each stay within 20% of intact. Both reciprocal patterns must hold on every specified seed. These are design thresholds for the model. The pilot lacks these cells of the design and supports descriptive comparisons only.
