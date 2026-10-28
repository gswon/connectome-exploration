# Benchmark inference: native vs randomized connectome-constrained networks (audit of the CX frozen-core benchmark and website comparisons)

Scope note. Local results were read on 2026-10-20 at about 03:00, while `cx-pilot` was still running. At that point 31 per-network JSONs existed: native, memoryless, strength 0-7, histogram 0-6, rewire 0-6 and reservoir 0-6. Nothing was run, stopped or modified. Project paths are relative to `/Users/anirudhraghav/Desktop/NYU/Connectomes/Newer-approach/` and cited as `file:line`. Literature marked "(background; not re-fetched)" is cited from prior knowledge, with its DOI. Everything else was read in this session.

---

## Q1. What does the current frozen-core benchmark (and the website comparison) actually do, and what do the results so far show?

### Takeaway
The pilot compares one deterministic native evaluation against at most 10 null draws per family. Every network runs with a gain, bias, input weight, noise level and ridge λ chosen on the native network. Two of the three tasks are at chance for every condition, including the memoryless baseline, and one of them (DMS) is the declared primary endpoint. On PDM, the only informative task, the native core ranks at or near the bottom. PDM performance tracks the scaled spectral radius, which the fixed-gain rule lets each null change: Spearman ρ = −0.87 across 30 networks. So the current contrast mostly measures recurrent gain, not weight or topology structure beyond gain.

### Cited Findings
**Design (code/config)**
- Circuit `circuit:CX`: n = 2,950 neurons and 439,500 edges. Inputs are 200 ER neurons (5 channels × 40). The readout uses 2,668 neurons, which is every non-ER neuron. Sources: `config/benchmark.json:3-10`, `scripts/06_benchmark.py:24-35` (`in_idx` at :31, `readout_idx` at :32), and `results/benchmark/cx-pilot/meta.json` (fields n, edges, inputs, readout).
- Signs are E = +1 and I = −1. Modulatory and unclear (M/U) sources are set to 0. The matrix is W[post, pre] = sign(pre) × count. Sources: `config/benchmark.json:5`, `src/mcns_nulls/bench.py:16, 47-52`.
- Input is positive drive (weight 3.0) into each channel's 40 ER neurons, and the ER pool is GABAergic. Sources: `bench.py:64-66`, `config/benchmark.json:7-8, 79`.
- Dynamics follow x ← x + α(−x + W·relu(tanh x) + W_in·o + bias) + noise. The tonic bias of 0.2 also sets the initial state. dt = 20 ms, τ = 60 ms, noise = 0.01. Sources: `bench.py:83-89`, `config/benchmark.json:11-13, 77`.
- Features are the mean rate over the decision-period mask. The readout is ridge regression with feature standardisation and λ = 1e4. Sources: `bench.py:91-95, 101-110`, `config/benchmark.json:16`.
- Gain is fixed at 0.9/ρ(W_native) = 5.82e-4 and used for every condition (ρ_native_raw = 1546.4). Sources: `config/benchmark.json:14-15`, `06_benchmark.py:34, 109`, `cx-pilot/meta.json`.
- Every network sees the same trial sets (`trial_seed` 12345), the same noise seed (777) and the same input-neuron assignment (`input_seed` 0). Sources: `config/benchmark.json:9, 75-76`, `06_benchmark.py:38-48, 110`.
- How the nulls are generated. Sources: `06_benchmark.py:68-81`, `src/mcns_nulls/nulls.py:226-238`, `config/benchmark.json:56-74`.
  - Each strength or rewire draw is a fresh chain started from the native weights with seed 1000 + draw. Strength runs 64 sweeps (about 28.1 M steps) and rewire runs 20 sweeps. The `StrengthSampler(...).run(net.weight, ...)` call is at `nulls.py:232`.
  - Histogram draws are exact within-stratum permutations.
  - "Reservoir" draws use a uniformly random support (no self-loops) carrying a permutation of the native weight multiset and the native neuron signs.
- The sampler designs are stated in the docstrings and look correct:
  - Strength: cycle selection depends only on the support, and δ is uniform over the feasible integers. The kernel is therefore symmetric, and its stationary distribution is uniform over the reachable weightings. Reachability of the whole constrained set is "not guaranteed". Sources: `nulls.py:1-14, 100-119`.
  - Rewire: proposals are independent of the current wiring and invalid swaps are rejected, so the kernel is symmetric. Reachability is not established. Source: `nulls.py:170-178`.
- The "readout seeds" are degenerate. `learning_curve` permutes the 2,048-trial pool and takes the first k, so at k = 2,048 all three seeds fit identical data. `final_per_seed` therefore repeats one value (native PDM: [0.727, 0.727, 0.727]). Sources: `bench.py:113-120`, `config/benchmark.json:23, 36-40`, `cx-pilot/networks/native_0.json`.
- The summary p-value is p = (1 + #{AUC_null − AUC_native ≥ 0})/(B + 1). It is one-sided ("native better"). With B = 10 the smallest attainable value is 1/11 ≈ 0.091. Source: `06_benchmark.py:146-155` (formula at :153).
- `primary_task` is `"dms"`. Source: `config/benchmark.json:22`.
- Calibration history (`config/benchmark.json:78-82`):
  - v1 failed: native was at chance on every task.
  - v2 chose bias 0.2, input 3 and noise 0.01 from a native-only scan. The scan file records native DMS and PDM accuracies for every setting (`results/benchmark/validation-scan.txt:1-5`), so task performance was visible even though the stated criterion was activity.
  - v3 set λ = 1e4 because native PDM accuracy at 2,048 trials rose 0.61 → 0.65 → 0.69 → 0.75 with λ.
- Effect of the λ change on native PDM. At λ = 1 (`cx-validate`), AUC 0.595 and final 0.571. At λ = 1e4 (`cx-pilot`), AUC 0.641 and final 0.727. Sources: `results/benchmark/cx-validate/networks/native_0.json`, `results/benchmark/cx-pilot/networks/native_0.json`. Both `meta.json` files record the config they ran with.

**Results snapshot (31 files; computed from `results/benchmark/cx-pilot/networks/*.json`)**

| condition | n | ρ after common gain | PDM AUC mean ± SD [range] | nulls ≥ native | PDM final | DMS AUC | CTX AUC |
|---|---|---|---|---|---|---|---|
| native | 1 | 0.900 | 0.641 | – | 0.727 | 0.499 | 0.492 |
| W-strength | 8 | 0.762–0.771 | 0.646 ± 0.004 [0.639, 0.651] | 6/8 | 0.736 | 0.498 | 0.493 |
| T-rewire | 7 | 0.674–0.678 | 0.647 ± 0.007 [0.637, 0.656] | 5/7 | 0.730 | 0.499 | 0.492 |
| W-histogram | 7 | 0.487–0.517 | 0.674 ± 0.007 [0.664, 0.682] | 7/7 | 0.759 | 0.498 | 0.494 |
| random reservoir | 7 | 0.171–0.197 | 0.769 ± 0.002 [0.766, 0.771] | 7/7 | 0.785 | 0.501 | 0.493 |
| memoryless (decision-period input only) | 1 | – | 0.502 | – | 0.510 | 0.500 | 0.503 |

- Every network, plus the memoryless baseline, scores 0.455–0.543 on DMS at every delay from 250 to 4,000 ms. CTX is 0.491–0.495 for every network. Source: per-network JSONs.
- The activity diagnostics barely differ between conditions. Source: per-network JSONs.
  - Mean rate: native, strength and rewire 0.189; histogram 0.191; reservoir 0.246.
  - Saturated fraction: 0.67–1.04%.
- Spearman correlation between scaled ρ and PDM AUC over all 30 recurrent networks (native included) is −0.87 (p ≈ 4e-10). This review computed it from the JSONs.
- How far the nulls actually move from native (the "changes" blocks in `strength_0.json`, `histogram_0.json` and `rewire_0.json`):

  | null | edges changed | log-weight corr. with native (shared edges) | strength/degree invariants |
  |---|---|---|---|
  | W-strength | 73.8% (26% unchanged) | 0.51 | all exact |
  | W-histogram | – | 0.21 | max out-strength error 4,041 counts |
  | T-rewire | 18% of edges unchanged | 0.69 | – |

- Compute is about 55–155 s per network on MPS. Source: `results/benchmark/cx-pilot.log` (lines 22-315).
- The pilot log contains 147 `RuntimeWarning`s ("divide by zero / overflow / invalid value encountered in matmul"). They come from `bench.py:107` and `bench.py:110` and follow the native, strength and histogram runs. Source: `results/benchmark/cx-pilot.log`. `argmax` on a NaN row silently returns class 0.

**Website**
- `site/scripts/nulls_record_actions.mjs` runs exactly one closed-loop simulation per (scenario × condition), with fixed seed `SEED = 7`, a 50 ms window, the conditions native/strength/histogram and 4 scenarios. Sources: `:13-14, 37-46, 78-85`.
- Each null is a single exported `.u16` weight vector. Sources: `nulls_record_actions.mjs:27-33`, `site/src/data.js:26-32, 43-48`.
- Every condition shares the same brain calibration (`brain_params.json`) and neuromodulation setup. Source: `nulls_record_actions.mjs:22, 43-46`.
- `site/public/data/nulls/actions.json` has secs = 4, seed = 7 and 12 runs. Behaviour occupancy differs qualitatively:
  - onfood: native shows feeding 2,200 ms plus walking and turning; histogram shows grooming 3,950 ms and feeding 50 ms.
  - nearodor: strength shows "feeding" for 2,200 ms with no food present.
  - nearodor, threat and default: histogram shows flying, taking off, escape jump and landing.

### Inferences
- **Gain is the confound.** Under one common gain, every null family has a lower spectral radius than native (0.17–0.77 vs 0.90), and the PDM ranking is almost exactly the inverse of ρ.
  - Under a "same synaptic efficacy" question, ρ is a legitimate mediator: native weights concentrate strength in recurrent loops.
  - Under a "structure beyond overall gain" question, ρ is a confound.
  - The current outputs do not say which question is being answered.
- **Native looks worst despite being tuned.** Native was the network the hyperparameters were tuned on, and it is still at the bottom on PDM. So at this operating point a high ρ is harmful for this readout, probably because it amplifies noise and history irrelevant to the decision window. That is not evidence that native structure is "worse".
- **DMS and CTX carry no information.** They are at floor for every network, including the memoryless control. A test on the declared primary endpoint (DMS) is therefore vacuous.
- **There is no within-network variance.** Native is a single number conditioned on one noise seed, one trial set and one input assignment. The three readout seeds add nothing at the final grid point.
- **Evaluation noise is unquantified.** The between-draw SD of PDM AUC (0.002–0.007) is smaller than the binomial SE of one accuracy on 1,024 test trials (√(0.73 × 0.27/1024) ≈ 0.014). Common random numbers make the paired differences less noisy than that, but this variance is still never estimated.
- **The p-value is underpowered by construction.** With B = 10 it cannot go below 0.091, whatever the effect size.

### Gaps
- The pilot was still running, so the final 10-draw numbers are not available.
- I did not check whether the matmul warnings actually produced NaN predictions.
- I did not read the text of the website "nulls" page (`site/src/nulls/*.js`) to see what claims it displays.

---

## Q2. How have published studies compared empirical connectomes with null networks on computational tasks, and what lessons apply?

### Takeaway
Connectome-as-reservoir studies share a common design:
- Every network, empirical or null, is normalised to the same spectral radius, or a global gain α is swept for all of them.
- The usual nulls are degree-preserving rewired graphs (conn2res used 500) or weight-placement shuffles.
- Native − null differences are reported as a function of α.

The results depend on the dynamical regime and are often null or reversed:
- The fly connectome in conn2res showed no significant difference from its nulls (p = 0.11).
- In Damicelli et al., placing weights by connectome rank performed worst.
- In Costi et al., the ranking flipped at low ρ.
- In a 2026 preprint, apparent connectome advantages vanished under fairer controls.

Statistical reporting in this literature is thin: few named tests, no effect sizes, no equivalence tests. The project should exceed that standard, not copy it.

### Cited Findings
- **Suárez, Richards, Lajoie & Mišić 2021** (*Nat Mach Intell* 3:771–786; doi:10.1038/s42256-021-00376-1). They built reservoirs from human diffusion-MRI connectomes, reporting that "biologically realistic neural architectures perform optimally when they display critical dynamics" and that performance depends on topology and dynamical regime. Source: [Europe PMC record of bioRxiv 10.1101/2020.11.10.350876](https://doi.org/10.1101/2020.11.10.350876). The full text was paywall-redirected or rate-limited in this session; the method details below come from conn2res.
- **conn2res** (Suárez et al. 2024, *Nat Commun* 15:656). Source: [PMC10803782](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803782/).
  - α "corresponds to the spectral radius of the connectivity matrix"; dynamics are stable for α < 1 and chaotic for α > 1.
  - Nulls are "randomly rewired null connectomes with preserved density and degree sequence", "a family of 500 rewired nulls".
  - Human memory capacity: "At criticality (α_crit = 1), empirical networks perform significantly better than rewired nulls (p = 0.002)".
  - Cross-species: "fruit fly: p = 0.11 at α_peak = 0.9"; the other three species have p < 0.002.
  - Readout is a Ridge classifier. Tasks are NeuroGym perceptual decision making and context-dependent decision making, with visual inputs and somatomotor readouts.
  - Data: "1000 trials per task (70% training, 30% test)" and "50 different realizations". The Fig. 4 caption says 500, which is internally inconsistent. n = 66 human subjects.
  - No effect sizes or multiplicity correction. Example 1 is described as "more of an exploratory character".
- **conn2res code.** `scale_and_normalize()` rescales W to [0, 1] and then divides by the spectral radius, computed with `scipy.linalg.eigh`, which assumes a symmetric matrix. `randomize()` calls bctpy `randmio_dir_connected` with a default of `swaps=10`. So each network, null or empirical, is normalised by its own spectral radius before α is applied. Source: [conn2res/connectivity.py](https://github.com/netneurolab/conn2res/blob/master/conn2res/connectivity.py).
- **Damicelli, Hilgetag & Goulas 2022** (*PLoS Comput Biol* 18:e1010639). Source: [PMC9710781](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710781/).
  - Connectomes: human, macaque and marmoset.
  - Conditions: Bio(rank), Bio(no-rank), Random(density), Random(k = 10) and Random(full), all with weights drawn uniformly from [−1, 1].
  - Spectral radius: a grid search over ρ = 0.91–0.99, then ρ = 0.99 fixed for all conditions. Hyperparameters were chosen jointly for all conditions, which the authors call "not necessarily optimal".
  - 100 network instances per condition. Readout by pseudo-inverse.
  - Results: Bio(rank) was worst; "biological wiring diagrams can achieve the same performance as the purely random networks". No named significance test.
- **Morra & Daley 2022** ("Using connectome features to constrain echo state networks"). They built a Drosophila-connectome-derived echo state network and varied sparsity, weight distribution, weight position and clustering. Permuting weight positions increased variance and in some cases degraded chaotic time-series prediction. Source: [arXiv 2201.09359](https://ar5iv.labs.arxiv.org/html/2201.09359), via search summary only; the full text was not read.
- **Costi et al. 2025** (*Biomimetics*; FlyWire connectome as reservoir). Source: [PMC12109256](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/).
  - Hybrid controls: connectome topology with random weights, random topology with connectome weights, and shuffled weights.
  - All reservoirs scaled "to ensure that they have the same spectral radius of 0.99", with one shared hyperparameter grid.
  - 50 test cases per setting (5 trajectories × 10 re-inits). Statistics: Mann–Whitney–Wilcoxon at p < 0.05, plus Bhattacharyya distances.
  - At ρ = 0.25 "the classical ESN consistently performs better than the connectome-based ESN".
  - They call conditions "statistically equivalent" without running an equivalence test.
- **Dhiman 2026** (arXiv preprint, single author, not peer-reviewed). Source: [arXiv 2604.04033](https://arxiv.org/abs/2604.04033).
  - Setting: a flyvis connectome-constrained network.
  - Under weak controls (both models recovered from a connectome-trained checkpoint, and a null matching only global counts), the connectome "appeared substantially better in early loss, mean activity, and runtime".
  - Training both graphs from a shared random initialization "removed the early loss advantage". Using a degree-preserving null "removed the apparent activity advantage".
  - These conclusions were strengthened by a 5-sample degree-preserving ensemble and a pre-training activity-scale diagnostic.
- **Lappalainen et al. 2024** (*Nature* 634:1132–1140; doi:10.1038/s41586-024-07939-3). They took connectivity for 64 optic-lobe cell types and fitted the unknown single-neuron and synapse parameters by deep learning on a motion task. Because "equivalently trained models" give variable predictions, they report an ensemble. Source: [ELLIS Tübingen record](https://tue.ellis.eu/publications/lappalainennature24).
- **Shiu et al. 2024** (*Nature* 634; doi:10.1038/s41586-024-07763-9). A whole-brain leaky integrate-and-fire model built from FlyWire connectivity and neurotransmitter identity, with predictions validated by optogenetics and behaviour. Source: [RePEc record](https://ideas.repec.org/a/nat/nature/v634y2024i8032d10.1038_s41586-024-07763-9.html).
- **Review:** Váša & Mišić 2022, "Null models in network neuroscience" (*Nat Rev Neurosci*; doi:10.1038/s41583-022-00601-9). (background; not re-fetched)

### Inferences
- **What the field does about gain.** The standard practice is per-network spectral normalisation plus a shared α grid, with native − null reported along α. Of the published approaches, the project's fixed-native-gain rule most resembles Dhiman's "weak control". In that preprint, a setup derived from the connectome condition produced spurious differences.
- **Expect regime dependence and null results.**
  - Costi et al. show the native-vs-null ranking can flip with ρ.
  - conn2res found no significant fly-connectome advantage at its peak α.
  - Damicelli et al. found that rank-placed biological weights can be worse than random.
  - The project's design therefore needs to support an equivalence statement, not just a rejection.
- **What conn2res's p-value means.** conn2res's p = 0.002 equals the minimum attainable 1/(500 + 1). That is, native beat every null. It is a standard rank test with bctpy draws each started from the empirical network. Whether that construction gives exact validity is not discussed (see Q6).
- **Tuning practice.** Shared hyperparameters across conditions (Damicelli, Costi) is common, and the authors admit it may favour some condition. None of these studies tuned on the empirical network and then transferred the settings, as this project does.
- **Lappalainen-style designs** (task-trained connectome-constrained models with ensembles over training seeds) map onto the protocol's second, trainable-core experiment, not onto the frozen-core benchmark.

### Gaps
- From Suárez 2021 itself I could not verify the number of nulls, the α range or the statistical test.
- I did not confirm from the conn2res paper text whether nulls were normalised individually. The code suggests they were.
- I did not verify whether Lappalainen 2024 or Shiu 2024 included shuffled or random-connectivity controls.
- The Morra & Daley details rest on a search summary only.
- I found no published Drosophila-connectome study from 2023–2026 that compares native with strength-preserving weight nulls on a NeuroGym task.

---

## Q3. Is calibrating bias, gain and readout on the native network fair? (design issue a)

### Takeaway
Choosing gain, bias, input weight, noise and λ by looking at the native network makes the test statistic depend on which network is labelled "native". That breaks the symmetry a Monte Carlo test needs, and in expectation it favours native. The fix is a symmetric rule: the same procedure applied to every network.
- **Options:** per-network tuning on validation trials with an equal budget, per-network activity matching, or constants fixed a priori or computed from the whole ensemble.
- **Two named gain regimes, both reported:** a common synaptic scale, where ρ differences count as part of the structural effect, and matched spectral radius or an α sweep, which asks whether structure matters beyond overall gain.

### Cited Findings
- **What the protocol already requires:**
  - Fix the "hyperparameter-search budget" identically across conditions and keep the sources of randomness separate. Source: `male_cns_randomization_protocol.md:100`.
  - "A second experiment that calibrates global gain answers a different question and should be labeled accordingly"; do not silently remove unstable networks. Source: `male_cns_randomization_protocol.md:127`.
- **What the config says vs what happened:**
  - The config claims parameters were "Fixed before any null-condition outcome" (`config/benchmark.json:2`).
  - But λ was chosen on native PDM accuracy (`:81`), and the activity scan displayed native task accuracies (`results/benchmark/validation-scan.txt:2-5`).
- **Prior work on related controls:**
  - Damicelli et al. selected hyperparameters jointly for all conditions and called this "not necessarily optimal" ([PMC9710781](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710781/)).
  - Costi et al. used one shared grid, and found that the ranking depends on ρ ([PMC12109256](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/)).
  - In Dhiman, a connectome-derived starting point inflated the apparent connectome advantage ([arXiv 2604.04033](https://arxiv.org/abs/2604.04033)).
- **Monte Carlo validity** requires that the observed network and the null samples be exchangeable under H0, scored by the same statistic: any exchangeable sampler gives P(p ≤ α) ≤ α. Source: [Howes 2023, arXiv 2310.04924 (Prop. 2.3)](https://arxiv.org/html/2310.04924v3).
- **General statistics and ML background** (background; not re-fetched):
  - Circular analysis, or "double dipping": Kriegeskorte et al. 2009, [doi:10.1038/nn.2303](https://doi.org/10.1038/nn.2303).
  - Selection bias from model selection: Cawley & Talbot 2010, [JMLR 11:2079](https://jmlr.org/papers/v11/cawley10a.html).
  - Hyperparameter choice and data sampling are major sources of benchmark variance: Bouthillier et al. 2021, [arXiv 2103.03098](https://arxiv.org/abs/2103.03098).

### Inferences
- **Why the fixed gain is a problem.** gain = 0.9/ρ(W_native) is applied identically to every network, but its value is a function of the observed network. If the "native" label were moved to a null, the gain would change. This is the same structure as choosing a test statistic after looking at the data.
- **Symmetric alternatives for gain:**
  - (i) Per-network normalisation, gain_i = 0.9/ρ(W_i), or better a shared α grid of about {0.5, 0.7, 0.9, 1.0, 1.1, 1.3}. This is what conn2res and Costi et al. do.
  - (ii) A common constant fixed a priori, for example from a count → conductance assumption, or computed symmetrically, for example the median ρ over native and all nulls.
  - (iii) Either of these, plus reporting performance across the full gain grid.
- **The same logic applies to bias, input weight, noise and λ.** Fair options, best first:
  - **A. Nested per-network tuning with an identical grid and budget.** Split trials into train / validation / test (for example 2,048 / 512 / 1,024). Choose λ, and optionally the input weight and α, on validation trials for each network separately, then score the test set. T(network) then depends only on that network.
  - **B. Per-network activity matching.** For example, choose bias so each network's mean rate is 0.18. This is symmetric, and it removes rate differences such as the reservoir's 0.246 vs 0.189.
  - **C. Calibrate on a separate set of null draws that is not used in the test.** Excluding native makes this conservative against native.
  - **D. Sensitivity analysis.** Report the full performance surface over a prespecified grid, and the fraction of grid points where native beats the null median.
- **What the pilot shows about the bias.** Here the native-favouring calibration did not create a native advantage, so the dominant distortion is the ρ confound. Any re-tuning done now, after the pilot is visible, raises the risk of outcome-informed choices (see Q8).
- **Regression adjustment as a complement.** Fit null performance against ρ, and against mean rate, across the null ensemble. Then ask whether native lies off that line. This estimates "structure beyond ρ" without renormalising.

### Gaps
- I found no published study that directly quantifies the bias from calibrating on the empirical network and then transferring the settings to connectome nulls. The recommendation is reasoned from general statistics and ML practice and from the Dhiman preprint.

---

## Q4. A frozen core at chance on 2 of 3 tasks: implications and fixes (design issue b)

### Takeaway
When native, every null and the memoryless baseline are all at chance, the benchmark says nothing about structure. Equivalence at floor is not evidence that structure is irrelevant. Before any null comparison, each task needs:
- a positive control (a tuned ESN or trained RNN with identical input/output and readout) that solves it;
- a zero-recurrence control that does not;
- task-agnostic memory diagnostics;
- tasks and readouts matched to what a CX circuit driven through ER neurons can plausibly compute.

### Cited Findings
- **DMS and CTX are at floor.** Across all 31 networks DMS AUC is 0.496–0.502 and CTX 0.491–0.495, against a memoryless baseline of 0.500 and 0.503. DMS is still at 0.455–0.48 for the 250 ms delay. Source: per-network JSONs.
- **Why v1 failed.** The v1 note says the stimulus was decodable during presentation (0.91, noise-free) but "swamped by noise by decision time". Source: `config/benchmark.json:79`.
- **Readout window and baseline.**
  - Features average only the decision-period window (`bench.py:91-95`).
  - The memoryless baseline uses only the mean observation in the decision period (`06_benchmark.py:103-104`), so it is a weak "no-memory" baseline rather than a "no-recurrence" one.
- **Best PDM network.** The near-feedforward reservoir null (ρ ≈ 0.18) is the best PDM network (0.769). Source: per-network JSONs.
- **The protocol already asks for this:**
  - Tasks must be "suited to the modeled inputs/outputs".
  - Adapters must not solve the task while bypassing the core.
  - Source: `male_cns_randomization_protocol.md:104, 109`.
- **Precedents:**
  - conn2res also used NeuroGym PDM and context decision making with a Ridge readout, but swept α and called that example exploratory ([PMC10803782](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803782/)).
  - Costi et al.: ρ = 0.99 beat 0.25–0.75, so whether a reservoir works is strongly ρ-dependent ([PMC12109256](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/)).
- **Task-agnostic memory diagnostic:** linear memory capacity, from Jaeger 2001, "Short term memory in echo state networks", GMD Report 152 ([PDF](https://www.ai.rug.nl/minds/uploads/STMEchoStatesTechRep.pdf)). (background; not re-fetched)
- **CX biology** (background; not re-fetched):
  - The CX heading system behaves as a ring attractor: Seelig & Jayaraman 2015, [doi:10.1038/nature14446](https://doi.org/10.1038/nature14446).
  - Connectome-based analysis: Turner-Evans et al. 2020, *Neuron*, [doi:10.1016/j.neuron.2020.08.006](https://doi.org/10.1016/j.neuron.2020.08.006).
  - Full CX connectome: Hulse et al. 2021, *eLife*, [doi:10.7554/eLife.66039](https://doi.org/10.7554/eLife.66039).
  - ER (ring) neurons carry visual and landmark input into the ellipsoid body.

### Inferences
- **Likely causes of the floor:**
  1. **Memory timescale.** With τ = 60 ms, ρ ≤ 0.9, relu(tanh) slopes below 1 and noise, stimulus information decays before the decision window. Even the 250 ms delay fails.
  2. **Nonlinearity.** DMS needs a nonlinear match/non-match conjunction of sample and test. A linear readout of window-averaged rates needs the core both to hold the sample and to mix it with the test.
  3. **Inhibitory input.** Input enters only through inhibitory ER neurons, so the stimulus can only suppress the bias-driven activity of their targets.
  4. **CTX demands.** CTX also needs context to be held and used for gating.
- **Fixes, roughly in order:**
  - **a. Positive controls, run through the identical pipeline.** These give a task ceiling:
    - a Gaussian ESN with n = 2,950 and the same input-channel count, with its own tuned ρ and input scale;
    - a BPTT-trained rate RNN with the same input/output.

    If a tuned ESN with this decision-window readout cannot solve DMS, the readout or task timing is the bottleneck, not the structure. Admit a task to confirmatory testing only if the ceiling clearly exceeds the floor, for example by at least 0.15 accuracy (prespecify the number).
  - **b. Negative controls:**
    - W = 0, which leaves only the leaky input trace;
    - an "input-projection-only" core, keeping only the edges out of ER neurons, which measures what the first synapse plus leak achieves.

    Given that the ρ ≈ 0.18 reservoir does best, W = 0 may match or beat native on PDM. If it does, the PDM comparison is not about recurrent structure at all.
  - **c. Task-agnostic diagnostics before any task.** Compute a memory curve (decode the sample from the instantaneous state at lag t), linear memory capacity, and separation/generalisation rank. Do this for native and nulls under both gain regimes. These are cheap, informative and need no task tuning.
  - **d. Readout.** Use time-resolved features (several time bins across the delay and decision periods) instead of one decision-window mean, so information is not thrown away before the readout sees it.
  - **e. Task suitability.** CX is a navigation and heading circuit. Natural tasks with inputs through ER neurons include:
    - heading memory in darkness after a landmark cue;
    - angular-velocity integration, with self-motion input via PEN/PFN neurons if allowed;
    - landmark-shift remapping;
    - steering toward a goal angle, read out from PFL neurons.

    Keep a graded delay sweep from 0 to 1,000 ms as a memory dose curve.
  - **f. Gain.** An α sweep with per-network normalisation reaches the edge-of-stability regime, where memory lasts longer.
  - **g. Scope.** Leave DMS and CTX out of confirmatory inference until (a) and (b) pass.
- **Normalised score.** Define score = (acc − floor)/(ceiling − floor), with floor = W = 0 (or memoryless) and ceiling = the tuned positive control. Equivalence margins and aggregation across tasks then live on a common scale, analogous to the normalised scores used in RL evaluation.

### Gaps
- I did not verify NeuroGym's default task timings for DMS-v0 and ContextDecisionMaking-v0.
- It is untested whether the native CX produces bump or ring-attractor dynamics under this rate model with M/U edges set to 0.

---

## Q5. What is the replication unit, how many draws are needed, and how should correlated MCMC draws be handled? (design issue c)

### Takeaway
The question is "is this connectome's arrangement atypical relative to null ensemble X?". For that question the replication unit of the null distribution is the exchangeable graph draw. Nuisance randomness (noise seed, trial set, input-neuron assignment, readout subsample) should be crossed with every network and averaged inside the statistic, not counted as extra replicates. Native is a single specimen.
- Use B ≥ 99 draws generated with the Besag–Clifford hub method.
- Check mixing with cheap proxies (ρ_scaled, log-weight correlation with native) plotted against sweeps.

### Cited Findings
- **The protocol already says this:** "estimate uncertainty at the graph and training-seed levels; evaluation episodes are nested observations… A single reconstructed male remains one biological specimen." It treats the 10-nulls × 3-seeds pilot as a variance estimate only. Source: `male_cns_randomization_protocol.md:113`. Separate randomness for graph generation, training and evaluation: `:100`.
- **Current state of replication:**
  - One noise seed, one trial set and one input assignment (`config/benchmark.json:9, 75-76`).
  - Readout seeds identical at the final grid point (`bench.py:113-120`).
  - Each draw is a chain started from native (`nulls.py:232`).
  - Residual dependence on native: strength log-weight correlation 0.51 with 26% of edges unchanged; rewire correlation 0.69 with 18% unchanged (`strength_0.json`, `rewire_0.json`).
- **Variability observed so far.** The between-draw SD of PDM AUC is 0.002–0.007, against an evaluation binomial SE of about 0.014 on 1,024 test trials (Q1).
- **Run counts in RL.** "3-10 runs are prevalent in deep RL", which makes point estimates unreliable. Source: [Agarwal et al. 2021, arXiv 2108.13264v4](https://arxiv.org/html/2108.13264v4).
- **Cost of dependence.** Dependence between the observed state and the samples reduces power by a factor of about √(1 − ρ^{2L}). Longer chains (larger L) restore power but are not needed for validity. Source: [Howes 2023](https://arxiv.org/html/2310.04924v3).
- **Compute.** About 55–155 s per network in the current pipeline (`results/benchmark/cx-pilot.log`).

### Inferences
- **Make the statistic an average over nuisance replicates.** T(network) = mean over R nuisance replicates, for example R = 5, each with its own noise seed, fresh trial set and fresh input-neuron assignment. Use the same R replicates for every network (common random numbers), so native − null contrasts are paired.
- **Decompose the variance.** Fit a nested model such as accuracy ~ condition + (1 | graph draw) + (1 | replicate) to show how much variance is graph-level and how much is evaluation-level. This also shows whether R or B is the binding constraint.
- **Native is one specimen.** All inference is conditional on this single male CX. A second specimen, such as the other hemisphere's CX or the FAFB/FlyWire female CX, would be the only route to generalising across animals, and it should be reported as replication, not pooled.
- **Number of draws:**
  - B = 19 gives a minimum p of 0.05.
  - B = 99 gives a minimum of 0.01 and stable null quantiles. Recommended.
  - B = 999 only if many comparisons need Holm correction.
  - Rough cost: 99 draws × 4 families × about 70 s ≈ 8 h per gain regime at R = 1. R = 5 multiplies the simulation cost, so consider fewer families in the confirmatory run (strength plus histogram only).
- **Mixing checks.** For at least 4 chains, record ρ_scaled, log-weight correlation with native and fraction of edges changed at sweeps 1, 2, 4, …, 256. If ρ_scaled is still drifting at 64 sweeps, the draws are not representative of the stationary ensemble. ρ is a task-relevant proxy here, given its Spearman −0.87 with PDM AUC. The 26% unchanged edges in strength nulls may be immovable under the constraints (reachability) rather than a mixing failure; report the frozen fraction (`diagnostics.freedom()`, referenced in `nulls.py:1-14`).

### Gaps
- The results contain no mixing traces, so autocorrelation along the chains is unknown.
- I did not compute the actual distribution of reachable or frozen edges.

---

## Q6. Are the Monte Carlo p-values valid? What about effect sizes, equivalence and rliable-style intervals? (design issue d)

### Takeaway
The current p-value is not a valid exact test, for four reasons:
1. The strength and rewire nulls are independent forward chains from the observed native (a "star" design), not Besag–Clifford hub or serial draws.
2. The statistic's gain and hyperparameters depend on native.
3. The direction is fixed one-sided even though the data run the other way.
4. B = 10 cannot reach 0.05.

The fix:
- Switch to the parallel (hub) method for the MCMC nulls. Histogram permutations are already exchangeable.
- Prespecify the direction and the multiplicity handling.
- Report Δ with confidence intervals, test equivalence against a prespecified margin, and add rliable-style interval estimates and a probability-of-improvement summary as descriptive companions.

### Cited Findings
- **The protocol already flags this.** It gives the formula p = (1 + #{T_b ≥ T_native})/(B + 1) for "independent exchangeable null draws" and states that it "does not make an annealing-generated or poorly mixed ensemble an exact randomization test". It also asks for effect sizes and intervals, and a prespecified equivalence margin. Source: `male_cns_randomization_protocol.md:115-121`. The code implements the formula at `06_benchmark.py:153`.
- **The Besag–Clifford parallel method**, as presented in [Howes 2023](https://arxiv.org/html/2310.04924v3):
  - **Construction:** run the reversed kernel K̂ for L steps from X₀ to a hub X*. From X*, run M independent L-step chains of K.
  - **Guarantee:** X₀, X̃₁ … X̃_M are exchangeable under H0 (Prop. 3.3), and p = (Σ 1[T̃ᵢ ≥ T₀] + 1)/(M + 1) is valid for any L. The methods "make no assumptions on the mixing time"; the chain "need not be rapidly mixing or even connected".
  - **Requirement:** only that π is stationary. If K is reversible, K̂ = K.
  - **Single chains fail:** a single chain from X₀ "may be an invalid sampler", with an example where P(p ≤ α) is of order √α.
  - **Caveats:** the parallel method can be inconsistent as M → ∞ for fixed L; the permuted serial method (Barber & Janson) is consistent.
  - Original paper: Besag & Clifford 1989, *Biometrika* 76:633–642, [doi:10.1093/biomet/76.4.633](https://doi.org/10.1093/biomet/76.4.633) (background; content via Howes).
- **The project's kernels qualify.** The strength and rewire kernels are documented as symmetric, with uniform stationary distribution on the reachable set. So K̂ = K, and Besag–Clifford applies without new derivations. Sources: `nulls.py:1-14, 170-178`.
- **Add-one p-values.** Permutation p-values should never be zero; use (b + 1)/(m + 1). Phipson & Smyth 2010, [doi:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585). (background; not re-fetched)
- **rliable** (Agarwal et al. 2021; library [google-research/rliable](https://github.com/google-research/rliable); paper [arXiv 2108.13264v4](https://arxiv.org/html/2108.13264v4)):
  - It recommends interval estimates. The IQM "discards the bottom and top 25%" of runs and is "robust to outlier scores but more statistically efficient than median".
  - The stratified bootstrap resamples runs within each task.
  - Performance profiles show score distributions.
  - Probability of improvement is P(X > Y) averaged over tasks; it ignores the size of the improvement.
  - The authors recommend confidence intervals over significance tests, and publishing per-run results.
- **Equivalence testing:** two one-sided tests (TOST), Lakens 2017, [doi:10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177). (background; not re-fetched)
- **Literature comparison.** conn2res reports p = 0.002 with 500 nulls and no effect sizes ([PMC10803782](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803782/)). Costi et al. call conditions "statistically equivalent" without an equivalence test ([PMC12109256](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/)).

### Inferences
- **Why the star design is not exchangeable.** Native sits L sweeps from every null, while nulls sit about 2L apart from each other. With strong residual correlation (0.51 on shared edges), the nulls cluster around native. The test's error rate is then not controlled, and the error could go in either direction.
- **The fix for strength and rewire is cheap.** Because K̂ = K, run L sweeps from native to a hub, then B independent L-sweep chains from the hub. This costs one extra chain.
- **Status of each null family:**
  - **Histogram:** i.i.d. exact permutations, so already valid.
  - **Reservoir:** an i.i.d. draw from a different ensemble (random support with the same weight multiset), so its p-value is valid, but it answers "is native atypical relative to random-support networks?", not the fixed-support question.
- **Statistic symmetry.** All of this also requires the symmetric scoring rule from Q3.
- **Direction.** Prespecify either "native better" (one-sided) or a two-sided rule, p₂ = min(1, 2·min(p_lower, p_upper)). The pilot shows native below the nulls on PDM. Flipping the tested direction now would be a forking path.
- **Multiplicity.**
  - Declare one primary contrast: native vs W-strength on the primary task under the matched-ρ regime, using the normalised AUC.
  - Apply Holm correction across the declared confirmatory family (null families × gain regimes).
  - Everything else is exploratory.
- **Effect sizes:**
  - Primary: Δ = T_native − median(T_null) in accuracy units, or normalised score (Q4).
  - Uncertainty in Δ: a paired bootstrap over test trials and nuisance replicates, recomputing T for native and every null under the same resample.
  - Also report native's percentile rank in the null distribution.
  - Use standardised z only as a secondary measure. Null SDs are tiny, so z inflates small absolute gaps: for reservoir on PDM, z ≈ (0.641 − 0.769)/0.002 ≈ −60 for a 0.13 accuracy gap.
- **Equivalence.** Prespecify a margin, for example |Δ| < 0.02 accuracy or < 10% of the normalised (ceiling − floor) range. Claim "no detectable benefit of native weight placement" only if the 90% CI (TOST) lies within the margin, and only on tasks that passed the positive-control gate.
- **rliable mapping.**
  - Runs are (graph draw × nuisance replicate) for nulls, and nuisance replicates only for native.
  - Use IQM per condition with stratified-bootstrap CIs across tasks.
  - Report P(native > null draw) with a CI; it is the descriptive twin of the Monte Carlo rank p-value.
  - Add performance profiles of normalised scores.
- **Smallest attainable p** for (1 + b)/(B + 1): B = 10 → 0.091; B = 19 → 0.05; B = 99 → 0.01.

### Gaps
- Irreducibility of the strength kernel on the full constrained set is unproven, as the docstring says. Besag–Clifford validity does not need it, but the interpretation does: the ensemble is "weightings reachable from native by these moves", and that should be stated.

---

## Q7. What can and cannot be claimed from the single-run embodied comparisons on the website? (design issue e)

### Takeaway
The website shows one 4 s run per scenario × condition, with one seed, one null draw and calibration inherited from native. It supports only an illustrative statement: "with this draw, seed and calibration, the behaviour labels differed". It cannot support any claim that:
- native weights are better;
- a specific behaviour depends on weight arrangement;
- the result generalises to the null ensembles.

Seed-to-seed variability (including possible chaos), draw-to-draw variability, and the native-tuned excitability are all unestimated.

### Cited Findings
- **Script settings.** `SEED = 7` with no seed loop, 50 ms windows, 3 conditions × 4 scenarios, each run once. Default `SECS = 3`; the stored file used 4. Sources: `site/scripts/nulls_record_actions.mjs:13-14, 78-85`, `site/public/data/nulls/actions.json` (secs 4, seed 7).
- **One draw per null.** One `.u16` weight vector per null condition. The browser `?weights=` option swaps that single vector in, leaving support, signs and model unchanged. Sources: `nulls_record_actions.mjs:27-33`, `site/src/data.js:26-32, 43-48`.
- **Shared calibration.** The same `brain_params.json` calibration and neuromodulation are used for every condition (`nulls_record_actions.mjs:22, 43-46`). The upstream embodied model is [Lulzx/fly-brain](https://github.com/Lulzx/fly-brain) (not fetched).
- **Histogram nulls change excitability.** Histogram nulls break per-neuron strengths; in the CX analogue the maximum out-strength error is 4,041 counts (`results/benchmark/cx-pilot/networks/histogram_0.json`). Total synaptic drive per neuron therefore changes under a calibration tuned for native.
- **Observed divergence** in `actions.json`:
  - onfood/histogram: grooming 3,950 ms, feeding 50 ms; native: feeding 2,200 ms.
  - nearodor/strength: feeding 2,200 ms with no food.
  - Histogram in nearodor, threat and default: flying, take-off, escape-jump and landing labels absent from native.
- **The protocol asks for activity diagnostics.** Measure untrained activity and saturation, and do not silently drop unstable networks (`male_cns_randomization_protocol.md:127`). `actions.json` already stores `superclassRate` per action.

### Inferences
- **The missing reference is native-vs-native.** Without native runs at other seeds, nobody can tell whether native-vs-null differences exceed ordinary trajectory divergence in a closed-loop spiking model. Embodied closed loops can amplify small differences into different behaviour sequences.
- **Histogram behaviours may be excitability effects.** The histogram null's flight, escape and grooming labels plausibly reflect excitability changes (unpreserved strengths under native-tuned thresholds) rather than "structure". Superclass rates should be shown next to the behaviour labels.
- **Minimum for any comparative statement:**
  - at least 20 seeds per scenario × condition;
  - at least 19 independent draws per null family (one seed each, or crossed);
  - native-vs-native seed variability as the reference distribution;
  - occupancy fractions per behaviour with bootstrap CIs;
  - a distance between occupancy distributions (e.g. Jensen–Shannon), compared with the native-vs-native baseline;
  - a prespecified scalar outcome, for example feeding latency on food, time to reach the odour source, or escape probability under the looming threat.
- **Suggested page wording:** "Illustrative single runs (one seed, one null draw, native-calibrated model). Not a statistical comparison."

### Gaps
- I did not read the page text (`site/src/nulls/*.js` and the HTML) to see what is currently claimed.
- I did not verify how Lulzx/fly-brain calibrated `brain_params.json`.

---

## Q8. How do preregistration and forking paths apply? (design issue f)

### Takeaway
The project's habits are good: the config note, `validation_history`, and the config snapshot copied into each `meta.json`. But four things now limit what can be confirmed:
- three revisions informed by native results;
- an uninformative primary endpoint;
- pilot results that are now visible;
- no version control.

Treat `cx-pilot` as exploratory and use it only to estimate variance. The next confirmatory run needs a fresh, timestamped and hashed plan with one primary endpoint and analysis code written before any data.

### Cited Findings
- **Existing practice:** the "Fixed before any null-condition outcome" note (`config/benchmark.json:2`), the v1–v3 history (`:78-82`), the λ change visible across `cx-validate/meta.json` (λ = 1) and `cx-pilot/meta.json` (λ = 1e4), and `primary_task` = DMS, now at floor (`:22`).
- **No version control.** The project directory is not a git repository (session environment), so config edits have no immutable history.
- **Protocol:** define endpoints before training; size confirmatory replication by precision or power, not by pilot counts (`male_cns_randomization_protocol.md:111-113`).
- **Background** (not re-fetched):
  - Researcher degrees of freedom: Simmons, Nelson & Simonsohn 2011, [doi:10.1177/0956797611417632](https://doi.org/10.1177/0956797611417632).
  - The preregistration case: Nosek et al. 2018, *PNAS*, [doi:10.1073/pnas.1708274114](https://doi.org/10.1073/pnas.1708274114).
- **Publish per-run results:** Agarwal et al. 2021 ([arXiv 2108.13264v4](https://arxiv.org/html/2108.13264v4)).

### Inferences
- **Forking paths that are now live:**
  - promoting PDM to primary after seeing the results;
  - choosing the gain regime after seeing the ρ effect;
  - choosing the sweep length L;
  - dropping or adding tasks;
  - flipping the test direction.
- **Mitigation:** prespecify all regimes and report every one, and report a specification curve over a prespecified grid (bias, input, noise, λ, α).
- **Freeze before the confirmatory run:**
  - tasks and the positive-control admission criterion;
  - the two gain regimes;
  - the symmetric tuning rule;
  - the statistic, B, L and the Besag–Clifford hub procedure;
  - test direction, equivalence margin and multiplicity procedure;
  - the instability rule (instability is an outcome, per protocol:127);
  - all seeds.
- **Tooling:** run `git init` and record the commit hash plus a SHA-256 of the config in every `meta.json`. Optionally make a dated OSF or time-stamped registration.

### Gaps
- None beyond those noted above.

---

## Q9. What would a minimal, defensible first result look like, and which concrete changes are needed?

### Takeaway
A defensible first result is narrow. On one CX-appropriate task where a positive control is clearly above floor and the W = 0 control is not, report:
- native vs W-strength (primary) and W-histogram (secondary);
- under two named gain regimes: common synaptic scale, and matched spectral radius or α sweep;
- with symmetric per-network tuning;
- with B = 99 Besag–Clifford draws and R ≥ 3–5 crossed nuisance replicates;
- as Δ with a 95% CI, a Monte Carlo p and a prespecified equivalence margin;
- plus an α-interpolation dose–response.

Everything else (DMS/CTX, rewire, random reservoir, website behaviour) stays exploratory until it passes the same gates.

### Cited Findings
- Interpolation dose–response U_α = (1 − α)·U_native + α·U_null at α ∈ {0, 0.1, 0.25, 0.5, 1}: `male_cns_randomization_protocol.md:129-136`.
- Fixed core with constrained adapters: `male_cns_randomization_protocol.md:104`.
- α-swept, per-network-normalised comparisons: conn2res ([PMC10803782](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803782/), [code](https://github.com/netneurolab/conn2res/blob/master/conn2res/connectivity.py)) and Costi et al. ([PMC12109256](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/)).
- Hub-method validity: [Howes 2023](https://arxiv.org/html/2310.04924v3).
- Interval estimates: [Agarwal et al. 2021](https://arxiv.org/html/2108.13264v4).

### Inferences
Concrete changes, with code pointers:
1. **Gain regimes** (`scripts/06_benchmark.py:34, 109`). Add `gain_rule ∈ {common_scale, per_network_rho, alpha_grid}`.
   - `common_scale` uses a constant fixed a priori or the median ρ over native plus nulls.
   - `per_network_rho` sets gain_i = target/ρ(W_i).
   - `alpha_grid` covers about {0.5, 0.7, 0.9, 1.0, 1.1, 1.3}.
   - Report curves of native − null against α.
   - Log ρ, mean rate and saturation as covariates, and regress null performance on ρ to test whether native lies off the null line.
2. **Symmetric tuning** (`evaluate()`, `06_benchmark.py:51-65`).
   - Split trials train / validation / test.
   - Tune λ (and optionally input weight) per network on the validation trials with an identical grid, then score the test set.
   - Fix bias and noise a priori, or activity-match them per network.
   - Never tune on native alone.
3. **Controls.** Add W = 0, input-projection-only, a tuned ESN (its own α and input scale) and, later, a BPTT RNN ceiling. Admit a task only if (ceiling − floor) exceeds a prespecified threshold.
4. **Tasks and readout.**
   - Add task-agnostic memory curves and memory capacity.
   - Add a CX heading-memory or angular-integration task with ER as the landmark input.
   - Use time-resolved readout features.
   - Demote DMS/CTX to exploratory until they pass item 3.
5. **Replication** (`config/benchmark.json:9, 75-76`).
   - Use R crossed nuisance replicates (noise seed, fresh trial set, input assignment), common across all networks.
   - Drop the degenerate readout seeds, or keep them only for the small-k part of the learning curve.
   - Fit a variance-components model.
6. **Nulls** (`06_benchmark.py:68-81`, `nulls.py:226-238`).
   - Implement the Besag–Clifford hub (L sweeps native → hub, then B = 99 independent L-sweep chains from the hub) for strength and rewire.
   - Keep histogram as i.i.d. permutations.
   - Log mixing traces (ρ, log-weight correlation and fraction changed against sweeps), and report the frozen-edge fraction.
7. **Statistics** (`06_benchmark.py:146-155`). Replace the single p with:
   - Δ in accuracy or normalised units, with a paired-bootstrap 95% CI;
   - percentile rank;
   - a Monte Carlo p with prespecified direction;
   - TOST against the margin;
   - Holm correction across the confirmatory family;
   - rliable IQM and probability of improvement as descriptive companions;
   - per-run JSONs kept as now.
8. **Numerics** (`src/mcns_nulls/bench.py:101-110`).
   - Investigate the 147 matmul `RuntimeWarning`s.
   - Assert `np.isfinite(coef).all()` and finite predictions.
   - Solve in float64 with a Cholesky or `assume_a="pos"` solver.
   - Record the count of non-finite predictions in each JSON.
9. **Website** (`site/scripts/nulls_record_actions.mjs`). Label runs as illustrative, then add:
   - multi-seed native-vs-native variability;
   - at least 19 draws per null family and at least 20 seeds;
   - occupancy CIs and activity diagnostics;
   - one prespecified scalar behavioural outcome.
10. **Dose–response.** Run the U_α interpolation (α ∈ {0, 0.1, 0.25, 0.5, 1}) on the primary task for a few hub-sampled strength nulls. A monotone trend is more interpretable than a single contrast.
11. **Preregistration.** Use a new run id, git, config and code hashes in `meta.json`, and a dated plan document listing everything in Q8.

**Template for a minimal first claim.** "In the MaleCNS CX core under [rate model], with readout and hyperparameters chosen by a symmetric per-network rule, native fixed-support weights produced held-out [task] performance Δ = x (95% CI [a, b]) relative to the median of 99 strength-preserving nulls (Besag–Clifford, L = 64 sweeps; Monte Carlo p = p). This held under matched spectral radius / at common synaptic scale. The [task] passed positive-control (ceiling c) and W = 0 (floor f) gates. Within ±m, native and nulls were [not] equivalent." The claim is conditional on one specimen, one model and one task.

### Gaps
- The compute budget for R = 5 crossed replicates with full α grids is not estimated precisely; per-network cost is about 1 min at the current trial counts. A smaller confirmatory scope (strength plus histogram, 2 regimes, one task) is likely needed for an overnight run.
