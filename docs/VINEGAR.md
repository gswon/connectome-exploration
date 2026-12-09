# Vinegar pulse in the model and living flies

Does the native male connectome predict the time course of the pooled γ Kenyon-cell response to vinegar? This benchmark compares the MuJoCo 3.13.0 fly against the three living flies in Aragon et al., Figure 6. The [demo](../site/public/three-cue/vinegar.html) synchronizes seed 701’s recorded body poses with the onset, offset and population response. The model moves freely. The published flies walked on a spherical treadmill under a head-compressed imaging preparation. This is a stimulus- and population-matched comparison with different preparations.

## Protocol and score

| Design choice | Implementation |
|---|---|
| Antennal stimulation | Record 4 s before onset, deliver 3 s of vinegar, record 3 s after offset. Deliver the same square pulse to both antennae regardless of pose. Use the existing seven-glomerulus vinegar profile, strength 1 in simulator units, fixed before scoring. Exposure has no calibrated conversion to airborne vinegar concentration. A matched blank runs the same duration at strength 0. Each 50 ms bin records strength and the receptor drive in Hz by antenna and glomerulus. |
| Recorded population | Record all 165,122 model neurons in 50 ms bins. For the published-data comparison, select the 1,557 annotated neurons with types matching `^KCg(?:-|$)` by body ID and weight them equally. The experimental proxy weights the four measured bilateral γ2–γ5 compartment means equally. The mapping supports a pooled comparison. A compartment-specific prediction would require an anatomical mapping of simulated axonal signal. |
| Optical readout | Apply a causal difference-of-exponentials kernel to pooled spikes/s per cell (rise 0.15 s, decay 1.0 s, discrete unit sum). This fixed approximation omits indicator saturation, noise and compartment-specific calcium dynamics. Interpolate onto the workbook’s 0.2 s timestamps. Center each biological and simulated trace on its own mean from −2 s to just before onset. Model amplitudes are in filtered spikes/s per cell and experimental amplitudes are in baseline-corrected ΔF/F₀. |
| Primary comparison | Pearson correlation of the mean native pulse trace across seeds with the mean biological trace across flies from 0 through +6 s. Each fly contributes once. The workbook has already averaged hemispheres and three trials per fly. Secondary readout is each population’s signed mean at +0.2 through +1.0 s. The blank provides a separate model control. The score uses the pulse and its prestimulus baseline. The gain, kernel, lag and time window were fixed before scoring. |

## Observed pilot

Two native seeds (701 and 702), each with a pulse and blank, yielded **r = 0.161** for mean response shape. Comparing the same prediction to each fly gave −0.032, 0.068 and 0.364. First-second mean change was +0.0873 ΔF/F₀ for the living flies, +2.756 filtered spikes/s per cell for simulated pulse, and +1.037 for simulated blank. Both mean pulse traces rose early. The low aggregate correlation indicates weak agreement over the full time course. The seed envelope in the demo is the observed range. Three animals and two simulation seeds support a descriptive comparison. [Raw model counts and extracted biological data](../results/vinegar) · [Scored traces](../site/public/three-cue/vinegar-data.json)

## Use the full neural recordings

Each pulse and blank includes `counts.u8.gz` and `trial.json`. The decoded matrix has 200 rows of 50 ms each and 165,122 columns, one per simulated neuron. Rows start at −4 s and span the full 10 s trial. Counts preserve the number of spikes in each bin. The same column order indexes the body IDs, neuron types and other annotations in [neurons.bin](../site/public/data/neurons.bin) and [meta.json](../site/public/data/meta.json). The trial metadata records fingerprints for the neuron order, the effective wiring inputs and the uncompressed counts, plus the γ Kenyon-cell IDs used in the benchmark.

From the lab root, this loads one recording with its column-to-body-ID mapping:

```python
import gzip
import json
from pathlib import Path

import numpy as np

trial = Path("results/vinegar/native-701-pulse")
meta = json.loads((trial / "trial.json").read_text())
counts = np.frombuffer(gzip.decompress((trial / "counts.u8.gz").read_bytes()),
                       dtype=np.uint8).reshape(meta["shape"])
body_ids = np.fromfile("site/public/data/neurons.bin", "<i8", offset=8, count=meta["N"])
bin_start_ms = meta["firstBinStartMs"] + np.arange(counts.shape[0]) * meta["binMs"]
```

## Reproduce

From the lab root, install the dependencies as in [RUN.md](RUN.md). The bundled CSV and recorded model counts reproduce the published-data comparison.

```sh
mkdir -p runs/vinegar
cp results/vinegar/aragon.csv runs/vinegar/
for seed in 701 702; do
  for cue in pulse pulseBlank; do
    (cd site && node scripts/three_cue_trial.mjs ../runs/vinegar native "$seed" "$cue") || exit 1
  done
done
python scripts/score_vinegar.py runs/vinegar/score.json --folder runs/vinegar --seeds 701 702
python scripts/serve_three_cue_demo.py --port 8765 --replay-only
```

Open `http://127.0.0.1:8765/vinegar.html`. The checked-in replay starts at −2 s and uses body transforms from seed 701. To regenerate it, use a fresh trial directory and empty telemetry file. The runner appends one frame every 25 ms. The exporter keeps every second frame.

```sh
replay_dir=$(mktemp -d)
(cd site && THREE_CUE_POSE_STREAM="$replay_dir/poses.ndjson" node scripts/three_cue_trial.mjs "$replay_dir" native 701 pulse)
python scripts/export_vinegar_poses.py "$replay_dir/poses.ndjson" site/public/three-cue/vinegar-poses.json
```
To evaluate the existing randomized wiring, repeat the same run commands with `global` and score using `--graph global`. Keep the pulse strength, neuron selection, filter, seeds and windows fixed.

The living-fly data are derived from Aragon, Mok, Shea et al. (2022), **Figure 6—source data 1**, under the paper’s CC BY license. The importer verifies the workbook SHA-256 and uses the authors’ fly1–fly3 sheets, columns O–U for time, bilateral γ compartments and stimulus marker (α excluded). The marker rises at workbook time 10 s. [Article](https://doi.org/10.7554/eLife.69094) · [Source workbook](https://cdn.elifesciences.org/articles/69094/elife-69094-fig6-data1-v3.xlsx)

```sh
curl -fL https://cdn.elifesciences.org/articles/69094/elife-69094-fig6-data1-v3.xlsx -o runs/figure6.xlsx
python scripts/import_aragon_vinegar.py runs/figure6.xlsx runs/vinegar/aragon.csv
```

## Candidate real-fly comparisons and causal follow-ups

| Published experiment | Region and comparison | Candidate intervention or control |
|---|---|---|
| [Aragon, Mok, Shea et al. 2022](https://doi.org/10.7554/eLife.69094) | Current benchmark. Mushroom-body γ Kenyon-cell axonal fluorescence during vinegar. | Cut selected projection-neuron inputs to γ KCs. Score the change in the γ trajectory against weight-, sign-, location- and edge-count-matched cuts. Silencing MB output cells asks a different downstream question. |
| [Turner, Bazhenov & Laurent 2008](https://doi.org/10.1152/jn.01283.2007) | In-vivo spikes in mushroom-body KCs and antennal-lobe projection-neuron responses. Match their odours, shorter pulses, response criterion and KC classes before comparing recruitment fractions. | Perturb PN-to-KC convergence and compare with matched input cuts. Measure sparseness and spike latency. [Honegger et al.](https://www.jneurosci.org/content/31/33/11772) adds imaging evidence and sensitivity to stimulus history. |
| [Klapoetke et al. 2017](https://doi.org/10.1038/nature24626) | LPLC2 activity during expanding versus contracting visual stimuli. Match angular size, speed and contrast. | Compare direction-selective motion inputs to LPLC2 with matched cuts. Add luminance-only controls. A [2026 preprint](https://pubmed.ncbi.nlm.nih.gov/42327184/) reports integration of expansion and luminance cues. |
| [Hindmarsh Sten et al. 2021](https://doi.org/10.1038/s41586-021-03714-w) | Male LC10a responses to a moving target across courtship states. Add a controlled moving target and measure visual gain at matched speed and bearing. | Compare LC10a output pathways implicated in steering and acceleration. Document the simulator’s imposed visual drive before attributing gain to wiring. [Earlier LC10 perturbations](https://doi.org/10.1016/j.cell.2018.06.020) · [Parallel pursuit pathways](https://doi.org/10.1016/j.neuron.2026.01.001) |
| [Aimon et al. 2019](https://doi.org/10.1371/journal.pbio.2006732) | Registered brain regions and low-dimensional activity around walking, rest and sensory onset. Match movement state and spatial resolution. | Compare candidate ascending feedback and descending motor populations under matched sensory input. Movement-triggered averages provide a control for cue-locked factors. [Forced-walking study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10168698/) · [Independent volumetric imaging](https://doi.org/10.1038/s41467-023-41261-2) |

These interventions are hypotheses for future runs. Freeze the population or edge motif on discovery seeds, validate target availability, and run intact, targeted and matched-random interventions on held-out seeds under both wirings. A food–loom double dissociation requires a calibrated responsive assay for each cue, reciprocal selective deficits and prespecified sparing margins. The current vinegar pilot tests neural response shape.
