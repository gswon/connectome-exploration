**Randomizing the male Drosophila connectome without destroying the question**

Research protocol and reading note • 20 October 2026

**Recommendation.** Begin with weight randomization on the unchanged directed graph, preserving neuron-specific incoming and outgoing strength, separately for modeled excitatory and inhibitory effects and, where feasible, within broad anatomical or functional classes. Compare it with a weight-histogram-preserving shuffle. Treat rewiring as a separate experiment, using directed, block-constrained, spatially restricted nulls with explicit degree and strength controls. Train and evaluate the native and randomized models identically.

This protocol is a proposed synthesis, not a published, validated MaleCNS randomization pipeline. No MaleCNS data were downloaded or randomized for this review, and no RL experiment was run. The essential implementation work is to establish which constraints leave enough freedom to randomize, then validate the sampler for that constrained space.

**1. The lesson from “Synfire Chains and Cortical Songs”**

The defensible criticism is a mismatch between the biological question and the surrogate null, rather than a demonstrated general failure of ergodicity. Ikegaya et al.'s supplement describes interval shuffling and states: “A shuffled trace created in this manner was therefore identical to an original trace in its statistical properties.” That statement is too broad: preserving event shapes and an interval distribution does not preserve all temporal dependencies. The same section compares within-cell repetitions with across-cell comparisons from different animals; cellular heterogeneity is relevant to that baseline. See supplementary §2.2, printed page 5. [1]

Mokeichev et al. subsequently found that stochastic processes could account for repeating intracellular motifs in their experiments. Ikegaya et al.'s later response disputed aspects of detection and supported significance in some recordings. Thus the literature does not establish that every reported sequence was spurious. [2–3]

Roxin, Hakim and Brunel reanalyzed 15 calcium-imaging datasets from the original study. An independent stochastic model accounted for pattern statistics in 11; four required interactions. Their models also examined whether particular inferred connections were necessary, rather than assuming that repetition identified a unique chain. The inferred interactions were effective model connections, not anatomical synapses measured by electron microscopy. [4]

The transferable inference is: an observation exceeding a shuffled baseline rejects that baseline. It does not uniquely identify the mechanism responsible. For the proposed project, destroying each neuron's input budget and obtaining poor task performance would not isolate the value of precise wiring.

Three concepts should remain separate. **Stationarity** concerns whether a process's statistics change with time. **Ergodicity** concerns whether averages along a realization recover appropriate ensemble averages under a specified process. **Exchangeability** concerns which observations or labels may be permuted under a null hypothesis. Ergodicity does not make different neurons interchangeable. A separate ergodicity issue arises when an algorithm must explore a constrained ensemble of graphs.

**2. Specify the biological object and the hypothesis**

The relevant resource is the MaleCNS connectome, produced by the Janelia/FlyEM, Cambridge/MRC and Google collaboration. It covers brain and ventral nerve cord. The published description reports 166,691 neurons and 11,691 types. The official release page lists v1.0, released 8 June 2026; pin that release and the exact annotation/edge tables used. [5–6]

A useful primary hypothesis is: **Within a specified neuronal model and task, the empirical allocation of connection magnitudes improves learning beyond what is explained by the observed topology and neuron-specific input/output budgets.** A later hypothesis can ask whether precise partners help beyond coarse routing, spatial feasibility and degrees/strengths.

Electron-microscopy synapse counts are not measured physiological coupling strengths. The effectome work explicitly distinguishes anatomical paths from causal effect magnitude; connectome-constrained visual models also require unknown neuronal/synaptic parameters. A count-to-weight conversion is therefore a modeling assumption to test for sensitivity, not a measurement supplied by the connectome. [7–8]

Record the directed adjacency, counts, annotation confidence, neurotransmitter predictions, compartment information, and chosen neuron/synapse dynamics. Define the mapping from count to modeled magnitude before evaluating performance. Preserving count totals preserves physiological-model strength only when the mapping makes that true. A nonlinear transformation can invalidate a purported strength match.

Keep neuronal identity, sensory input assignment and motor/readout assignment fixed. Preserve transmitter identity and the explicitly assumed effect-sign classes. Transmitter classification alone is not complete receptor-specific physiology; unknown signs should remain documented assumptions, with alternatives evaluated where they matter. Do not collapse positive and negative input budgets into a single signed sum: strong excitation plus strong inhibition can cancel numerically without resembling weak input.

**3. Make “hierarchy” a declared set of constraints**

Use broad anatomical and cell-role groups, chosen before task outcomes: sensory populations, interneuron classes, descending/ascending pathways, motor populations, hemisphere and relevant neuropil compartments. Represent between-group routing by a directed block matrix. Do not force this recurrent nervous system into an acyclic layer hierarchy.

For a weight experiment, keeping the entire adjacency fixed already preserves every binary path, directed motif and connected component. Preserving group-to-group weight budgets adds a weighted scaffold. Neither guarantee preserves the resulting activity or effective information flow: those are outcomes worth measuring.

For rewiring, preserve each neuron's number of partners in each allowed source/target class where feasible. Preserve an independently specified anatomical feasibility mask or spatial bins as well. Spatially constrained nulls are motivated by research showing that wiring cost changes network comparisons. For fly neurons, neurite overlap and synapse compartments are more relevant feasibility information than merely soma-to-soma distance. [9]

Avoid treating thousands of fine cell types as interchangeable populations by default. Tiny strata can freeze most of the graph. Start with defensible coarse classes; repeat with finer classes as a sensitivity analysis and report the fraction of connections that can actually move. Connectivity-derived groups can be conditioned on for a residual hypothesis, but this is not a test that discovers those groups as significant. If the claim is about discovery of groups, repeat the discovery pipeline under the null or use independent data.

**4. Use complementary nulls rather than a single random network**

| Condition | What is held fixed | What changes | Interpretation |
|---|---|---|---|
| Native | Observed support and baseline modeled magnitudes | Training randomness only | Reference |
| W-histogram | Support; weight multiset within declared strata; signs | Which existing edge receives which magnitude | Sensitivity to weight placement, with possible neuron-strength changes |
| W-strength, primary | Support; each neuron's in/out magnitude totals by sign, optionally by block | Allocation of magnitude among existing edges | Fine weights beyond topology and fixed budgets |
| W-histogram-plus-strength | Support/strata and exact weight multiset; strength matched to stated tolerance | Weight assignment | Robustness to marginal weight-distribution changes |
| T-block | Per-neuron directed degrees by block, anatomy/sign rules; separately matched strengths | Partner identities | Fine wiring beyond the selected scaffold |
| T-relaxed | Selected local statistics | A specified block or spatial constraint is relaxed | Contribution of that particular organization |

These are branches, not all strictly nested ensembles. W-histogram and W-strength preserve different features. A global shuffle can be an illustrative weak control but should not support the principal biological claim.

**5. Concrete fixed-support weight randomization**

Use a convention in which matrix rows are presynaptic neurons and columns are postsynaptic neurons. Let U contain nonnegative modeled magnitudes; store effect signs separately. In one permitted block/sign stratum, choose four existing edges a→c, a→d, b→c and b→d. Apply the alternating update

\[
U'_{ac}=U_{ac}+\delta,\quad U'_{ad}=U_{ad}-\delta,\quad
U'_{bc}=U_{bc}-\delta,\quad U'_{bd}=U_{bd}+\delta.
\]

Both affected row totals and both column totals are unchanged. If a and b share the source class and c and d the target class, the corresponding block budgets are unchanged. All four edges must belong to compatible sign/compartment constraints. Choose delta so every existing edge stays above a declared positive lower bound; absent edges remain absent.

For integer synapse counts the lower bound can be one count. For continuous modeled magnitudes, specify a feasible positive lower bound. The allowed interval is

\[
\max(\ell-U_{ac},\ell-U_{bd})\leq\delta\leq
\min(U_{ad}-\ell,U_{bc}-\ell).
\]

For example, the four magnitudes (9,1;1,9) can become (5,5;5,5). Every row and column still sums to 10, and all four anatomical edges remain. The histogram changes, which is precisely why a complementary histogram control is useful.

This move proves the invariants, not the adequacy of a complete sampler. Sparse supports may lack these four-edge rectangles, while longer alternating cycles permit movement. Some edges may be immovable under the chosen margins. Before an experiment, measure the dimension or available freedom of the feasible set, add appropriate longer-cycle moves, and establish reachability and a target distribution. Do not present a collection of arbitrary local updates as a uniform sample automatically.

One transparent choice is an explicitly defined conditional ensemble of positive weights with the observed support and selected margins. A different choice can favor an empirical weight distribution. These are different scientific nulls. Exact support, margins and the original multiset can sometimes leave only the native assignment, so insisting on all three is not always productive.

Milisav et al. provide a relevant simulated-annealing method that swaps weights to reduce strength errors and includes directed/signed extensions. This motivates a histogram-preserving, approximately strength-matched control; it is not a guarantee of exact constraints or uniform ensemble sampling. Adapting it to fixed support, anatomical strata and neuronal scale requires validation. The common documented netneurotools function is for undirected networks; do not apply it unchanged to MaleCNS. [10]

Report maximum and typical per-neuron strength errors, separately by sign and direction. A high correlation alone can hide substantial mismatches. For optimization-based nulls, inspect independent restarts and diversity, and describe results as sensitivity to that generated ensemble unless inferential calibration is established.

**6. Rewire only after the weight experiment is interpretable**

A directed swap replaces a→b and c→d by a→d and c→b. With a,c in the same source class and b,d in the same target class, this preserves the affected neurons' directed degrees within that block. Also require allowed transmitter/effect classes, compartment or spatial feasibility, the declared policy on autapses, and absence of forbidden duplicate edges.

Carrying weights along with their source edges does not generally preserve target in-strength when the weights differ. Preserve or refit the weighted constraints separately. A rewired support may not admit the desired positive strengths; record feasibility failures and define the ensemble to condition on feasibility if that is intended. Rejecting infeasible graphs changes the target ensemble and cannot be left implicit.

Preserve access from the selected sensory interface to the chosen outputs, with any essential pathway boundary constraints declared in advance. Do not demand that the entire CNS become strongly connected. Equally, do not preserve every path, cycle or motif if the question concerns its contribution. Reciprocity, triangles or particular motif counts belong in additional controls only when needed to discriminate a specified explanation.

**7. Check sampler ergodicity and bias explicitly**

Roberts and Coolen demonstrate that square swaps alone can fail for loopless directed graphs, and that selecting uniformly among valid moves and always accepting can bias sampling. Triangle reversals address one reachability obstruction; their result does not cover the additional anatomical restrictions proposed here. [11]

Specify the target distribution, justify proposal/acceptance probabilities, and investigate reachability under all constraints. For this project, validate small examples by enumeration and inspect multiple chains, autocorrelation, invariant errors and distinct changed edges. Neither a large swap count nor successful diagnostics prove global ergodicity. Correlated outputs are not independent replicates. These checks must precede inferential claims from the generated ensemble.

**8. Change the RL comparison in the sketch**

Both the native and every randomized condition should enter the same training and evaluation pipeline. Fix environment distribution, sensory encoder architecture, output interface, parameter constraints, optimizer, training duration and hyperparameter-search budget. Use separate randomness for graph generation, model training and held-out evaluation episodes. Include a conventional sparse recurrent model with comparable parameter/compute budgets as an engineering reference.

Run two distinct experiments:

1. **Fixed recurrent core:** freeze the native or randomized recurrent connectivity and train identical-capacity input/output adapters. This tests the computational usefulness of the chosen fixed substrate. Keep adapters sufficiently constrained that they do not solve the task while bypassing the recurrent core.
2. **Trainable recurrent core:** train the permitted recurrent parameters in all conditions, with common sign/support constraints. This tests learning and architectural bias. If all weights can change freely within fixed support, initial weight randomization mainly tests initialization and learning trajectory, not the necessity of maintaining the original magnitudes.

Perturbing a network only after training is a third, robustness question. It should not replace from-scratch comparisons when the claimed outcome is learnability.

Predefine two or three tasks suited to the modeled inputs/outputs, such as a simple navigation task and a delayed-cue task. Gymnasium supplies an environment interface, not a biological validation criterion. First use a manageable, anatomically coherent circuit with explicit treatment of missing inputs and boundary drive; a random induced subset of neurons creates its own confound. Scale to the full CNS after the pipeline works.

Define efficiency before training. A useful primary endpoint is held-out return integrated over a fixed environment-step budget. Also report steps to a prespecified return threshold, with failures retained/censored appropriately, and final return. Runtime, memory, spikes and edge operations are separate resource measures; none automatically measures biological energy. Graph-theoretic efficiency is yet another quantity and requires an explicit distance model rather than treating synapse counts as distances.

Use a pilot, for example 10 null networks with three training seeds each on the small circuit, to estimate variability and compute needs. Choose confirmatory replication by precision/power and resources, rather than treating those example counts as sufficient. RL evaluation research demonstrates why uncertainty across training runs matters. [12] For this design, estimate uncertainty at the graph and training-seed levels; evaluation episodes are nested observations, not additional independent connectomes. A single reconstructed male remains one biological specimen.

For a calibrated one-sided Monte Carlo test with independent exchangeable null draws, a conventional estimate is

\[
p=\frac{1+\sum_{b=1}^{B}\mathbf{1}\{T_b\geq T_{\mathrm{native}}\}}{B+1}.
\]

Specify the statistic, training-noise treatment and null sampling assumptions first. With 99 valid draws the smallest attainable value is 0.01, not a guarantee of adequate power. This formula does not make an annealing-generated or poorly mixed ensemble an exact randomization test. Report effect sizes and intervals regardless; failure to reject does not establish equivalence without a prespecified meaningful margin.

**9. Diagnostics that prevent misleading performance differences**

Check the stated invariants before RL: support, sign classes, per-node degrees and strengths, block budgets, anatomical constraints, interface mapping and relevant reachability. Record the magnitude of actual perturbation, not just attempted updates. A simultaneous permutation of all neuron labels, neuron parameters and input/output mappings should leave model behavior numerically unchanged; it is a useful implementation control, not a biological null.

Measure untrained activity, saturation, recurrent gain/spectrum and sensitivity to inputs under common drive. Equal E/I weight budgets do not imply equal dynamical balance. Do not silently remove unstable randomized networks. Either instability is an outcome, or a prespecified stability criterion defines a narrower ensemble. A second experiment that calibrates global gain answers a different question and should be labeled accordingly.

A graded weight perturbation is useful when native and null weights satisfy the same linear constraints:

\[
U_{\alpha}=(1-\alpha)U_{\mathrm{native}}+\alpha U_{\mathrm{null}},
\qquad 0\leq\alpha\leq1.
\]

This preserves support, signs handled separately, and those strength/block constraints. Values such as 0, 0.1, 0.25, 0.5 and 1 provide a dose-response analysis. Alpha is an interpolation parameter, not literally the fraction of edges randomized; integer counts become continuous at intermediate values.

Treat repeating activity patterns as secondary mechanistic outcomes. Anatomical graph motifs and temporal firing sequences are different objects. If testing sequence specificity, use activity surrogates that preserve relevant rate modulation, refractory structure and population-state effects, and compare against pairwise models when higher-order organization is the target. Apply the complete pattern-detection/selection pipeline to surrogates or separate discovery and testing data. Repeated coactivity alone does not establish information-theoretic synergy; that requires a specified target variable and estimator.

**What a supported conclusion would look like**

If native weights improve held-out learning under the fixed-support, strength-matched control, and the result survives the histogram-matched control and model sensitivities, the data support a benefit of empirical weight allocation conditional on those constraints. If only degree-preserving topology nulls lose performance, strength or coarse routing may explain the gap until controlled. If matched nulls perform similarly, report a limit on the benefit detectable for these tasks and models; do not conclude that biological weights are generally irrelevant.

The result will concern a specified anatomical model, input/output interface, task and learning rule. It cannot establish universal brain optimality or innate intelligence from success on an arbitrary RL task. The most useful first study is deliberately narrower: identify which constraints suffice to retain performance and which additional empirical structure provides a reproducible gain.

**Primary sources and implementation pointers**

1. Ikegaya et al. (2004). *Synfire chains and cortical songs: temporal modules of cortical activity.* Science. [DOI](https://doi.org/10.1126/science.1093173); [supplement, especially §2.2](https://www.cns.nyu.edu/events/spf/spf_papers/max_spf_supp.pdf).
2. Mokeichev et al. (2007). *Stochastic emergence of repeating cortical motifs in spontaneous membrane potential fluctuations in vivo.* Neuron. [DOI](https://doi.org/10.1016/j.neuron.2007.01.017).
3. Ikegaya et al. (2008). *Statistical significance of precisely repeated intracellular synaptic patterns.* PLOS ONE. [Article](https://doi.org/10.1371/journal.pone.0003983).
4. Roxin, Hakim & Brunel (2008). *The statistics of repeating patterns of cortical activity can be reproduced by a model network of stochastic binary neurons.* Journal of Neuroscience. [DOI](https://doi.org/10.1523/JNEUROSCI.1016-08.2008); [full text PDF](https://webhome.phy.duke.edu/~nb170/pdfs/roxin08.pdf).
5. Berg et al. (2026). *Sexual dimorphism in the complete connectome of the Drosophila male central nervous system.* Cell. [Publication record](https://research.google/pubs/sexual-dimorphism-in-the-complete-connectome-of-the-drosophila-male-central-nervous-system/).
6. Janelia MaleCNS project. [Release information](https://www.janelia.org/project-team/flyem/male-cns-connectome); [bulk data and programmatic access](https://male-cns.janelia.org/download/). Record the selected version and retrieval date.
7. Pospisil et al. (2024). *The fly connectome reveals a path to the effectome.* Nature. [Article](https://doi.org/10.1038/s41586-024-07982-0).
8. Lappalainen et al. (2024). *Connectome-constrained networks predict neural activity across the fly visual system.* Nature. [Article](https://doi.org/10.1038/s41586-024-07939-3).
9. Samu, Seth & Nowotny (2014). *Influence of wiring cost on the large-scale architecture of human cortical connectivity.* PLOS Computational Biology. [Article](https://doi.org/10.1371/journal.pcbi.1003557). This motivates spatial controls; it does not validate a particular fly-scale feasibility mask.
10. Milisav, Bazinet, Betzel & Misic (2025; online 2024). *A simulated annealing algorithm for randomizing weighted networks.* Nature Computational Science. [Article](https://doi.org/10.1038/s43588-024-00735-z); [authors' code](https://github.com/netneurolab/milisav_strength_nulls); [undirected function documentation](https://netneurotools.readthedocs.io/en/latest/generated/netneurotools.networks.strength_preserving_rand_sa.html).
11. Roberts & Coolen (2012). *Unbiased degree-preserving randomization of directed binary networks.* Physical Review E. [DOI](https://doi.org/10.1103/PhysRevE.85.046103); [full text PDF](https://lims.ac.uk/documents/paper-unbiased-degree-preserving-randomization-of-directed-binary-networks.pdf).
12. Agarwal et al. (2021). *Deep reinforcement learning at the edge of the statistical precipice.* NeurIPS. [Paper and supplement](https://papers.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html); [authors' evaluation tools](https://agarwl.github.io/rliable/).

**LaTeX source for the displayed equations**

```latex
U'_{ac}=U_{ac}+\delta,\quad U'_{ad}=U_{ad}-\delta,\quad
U'_{bc}=U_{bc}-\delta,\quad U'_{bd}=U_{bd}+\delta.

\max(\ell-U_{ac},\ell-U_{bd})\leq\delta\leq
\min(U_{ad}-\ell,U_{bc}-\ell).

p=\frac{1+\sum_{b=1}^{B}\mathbf{1}\{T_b\geq T_{\mathrm{native}}\}}{B+1}.

U_{\alpha}=(1-\alpha)U_{\mathrm{native}}+\alpha U_{\mathrm{null}},
\qquad 0\leq\alpha\leq1.
```
