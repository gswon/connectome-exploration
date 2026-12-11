# Three-cue fly lab

Does changing the weights in a fly’s connectome change its first second of movement after it detects a threat, a female or food? This lab runs a spiking MaleCNS connectome inside a freely moving MuJoCo 3.13.0 fly. Start with intact native versus randomized wiring. Then silence candidate neurons to test what produced a difference.

For a walk-through from the fixed-food comparison to the lesion evidence, start with [From one trial to a circuit hypothesis](results/README.md).

To compare model activity with recorded living flies, open the [vinegar pulse benchmark](docs/VINEGAR.md) or visit `/vinegar.html` on the demo server.

## See the experiment

From this directory, run the following command and open **http://127.0.0.1:8765**. Choose a cue and compare the two wiring conditions. The arena replays an intact native fly. The plots show both conditions. **All ten trials** opens the lesion replay.

```sh
python3 scripts/serve_three_cue_demo.py --port 8765 --replay-only
```

## Run any experiment live

The live lab runs the full simulation in your browser, like the original arena prototype. Choose any cue from the three-cue assay, the vinegar pulse, or the looming and pursuit benchmarks. Give fly A, and optionally fly B, its own wiring, intervention and state. Then watch both MuJoCo bodies, their brain activity and what their eyes see.

```sh
npm ci --prefix site
npm run build:lab --prefix site
python3 scripts/serve_three_cue_demo.py --port 8765
```

Open **http://127.0.0.1:8765/lab/**. The wiring list offers native weights, the supplied shuffle and every `.u16` or `.dst.u32` draw under `site/public/data/nulls`, `runs/` or `--graphs DIR`. You can also upload a draw or a lesion mask from the page. [How the lab works](docs/RUN.md#live-lab)

## Explain one comparison

1. Give the fly two seconds to settle. Present a cue for one second. Record motion and count spikes in 50 ms bins.
2. Run the same wiring, seed and intervention with a blank. Subtract blank from cue to estimate the response. Use peak thorax height for looming and horizontal distance gained toward the target for female and food.
3. Subtract the native response from the randomized response. Both networks have the same synaptic partners. The supplied shuffle redistributes effective weights.
4. Repeat with mushroom-body neurons silenced, visual-pathway neurons silenced, and both groups silenced. Check whether different lesions selectively impair different responses.

Food odour switches on at a fixed point **(2 cm, 0 cm)**. In the included seed-701 recording, native and randomized food responses after blank subtraction were −0.130 cm and −0.146 cm. One seed and one shuffled graph illustrate the calculation. The older lesion pilot placed food relative to the fly at onset and is analyzed separately.

## Run one new trial

Use Node 22.12+ and Python 3.11+. From the repository root:

```sh
npm ci --prefix site
mkdir -p runs
(cd site && node scripts/three_cue_trial.mjs ../runs native 701 food)
```

Open `runs/native-701-food/trial.json` for the source location, seed, model hashes and body poses. The adjacent `counts.u8.gz` contains 40 time bins × 165,122 neurons. Run the same command with `blank` for the matched control and with `global` for the supplied shuffled graph. Use a fresh output directory when repeating an existing trial. To launch small comparisons from the website, start the server without `--replay-only` after installing the Node dependencies.

| What you want to do | Where to look |
| --- | --- |
| Understand controls, NMF, permutations and double dissociation | [Study design](docs/STUDY.md) |
| Verify the ten runs, analyze results, or prepare SLURM jobs | [Run and analyze](docs/RUN.md) |
| Read the simulation from input to recording | [Trial runner](site/scripts/three_cue_trial.mjs) |
| Find the cell IDs that each intervention silences | [Lesion masks](config/three_cue_masks) |
| Inspect the original recordings and summaries | [Recordings and evidence](results/README.md) |

The fly simulator derives from the MIT-licensed fly-brain project. Its embodied model uses a FlyBody-derived body, FlyVis visual inputs, and the MaleCNS connectome. [Upstream simulator](https://github.com/Lulzx/fly-brain) · [License](site/LICENSE)
