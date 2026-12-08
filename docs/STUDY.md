# Study design

## Intact wiring comparison

For each cue and each shuffle family, the behavioral null is that the expected seed-paired difference between shuffled and native blank-adjusted response is zero. The included native and global graphs test one specific wiring contrast. Repeated simulation seeds characterize variability for those graphs. Inference about a shuffle family requires independent graph draws, or an exchangeable graph sampler for a permutation test.

| Condition | Stimulus at onset | Behavioral endpoint over the next second |
| --- | --- | --- |
| Loom | Approaching visual threat | Peak thorax height above the matched blank. Verify takeoff separately. |
| Female | Stationary female decoy 0.7 cm away at a lateral bearing | Horizontal distance gained toward the decoy above blank |
| Food | Localized vinegar odour at arena coordinates (2 cm, 0 cm) | Horizontal distance gained toward the source above blank |
| Blank | No stimulus | Spontaneous movement and neural activity with the same wiring, seed and intervention |

Compare spike counts to each neuron’s prestimulus activity and its matched blank. Fit a nonnegative matrix factorization (NMF) on discovery trials and project held-out trials onto that same basis. Keep all bins from a trial together. Inspect whether cue trajectories separate in the shared space. To ask whether a lesion group has unusually high loadings, permute neuron identity within superclass and side; report the upper-tail permutation probability and Holm-adjusted values across the tested groups and factors.

## Lesions and motifs

At cue onset, set the outgoing weights of a predefined population to zero. Group A contains six mushroom body output neurons. Group B contains 311 visual pathway neurons. The full design includes intact, A, B, their union, and corresponding matched random groups and union. Apply the same masks and paired seeds under both wirings.

For each cue, the **lesion deficit** is the intact response minus the lesion response after each has been blank-adjusted. The joint interaction is the union deficit minus the sum of the two single deficits. Compare that interaction with the random union. For a food–loom double dissociation, first establish intact approach and takeoff on calibration seeds. Freeze task scales and minimum impairment and sparing margins. Test whether A impairs food and spares loom, B impairs loom and spares food, and the scaled crossover has the predicted sign. Use female as a third specificity check. Compare the deficits across wirings to test dependence on weight placement.

A motif follow-up would freeze a candidate edge class on discovery runs, such as reciprocal edges. On held-out seeds, compare targeted cuts against cuts matched for circuit, sign, total weight and edge count. The supplied intervention files silence whole neuron groups. Motif-specific edge cuts and their controls are a proposed follow-up.

## What the archive supports

The ten-run lesion pilot used native wiring and seed 701. A and B each cover the three cues plus blank. The joint lesion covers food and blank. On its original fly-relative food assay the deficits were 0.177 cm for A, 0.028 cm for B and 0.0004 cm for the union. The pilot did not establish native food approach or loom takeoff. A behavioral double dissociation remains unresolved.

The separate fixed-source recordings include food and blank under native and shuffled wiring at the same seed. Use those four trials for the current food wiring comparison. Fresh fixed-source lesion studies need matching fixed-source intact controls.

For observed values, controls and the scripts behind each step, see the [linked evidence table](../results/README.md).
