"""Compare anatomical lesion sets with a frozen whole-neuron NMF basis.

Conditional label-permutation test, preserving superclass, side, and group size.
The effect is the average loading of the target cells on each unit-norm factor.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("basis", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--permutations", type=int, default=9999)
    args = p.parse_args()
    if args.permutations < 1:
        p.error("At least one permutation is required")
    with np.load(args.basis) as m:
        ids, basis = m["body_ids"], m["basis"].astype(np.float64)
    n = json.loads((ROOT / "site/public/data/meta.json").read_text())["N"]
    path = ROOT / "site/public/data/neurons.bin"
    all_ids = np.fromfile(path, dtype="<i8", offset=8, count=n)
    if not np.array_equal(ids, all_ids):
        raise ValueError("Anatomical overlap requires a whole-neuron basis in canonical body-ID order")
    superclass = np.fromfile(path, dtype="u1", offset=8+31*n, count=n)
    side = np.fromfile(path, dtype="u1", offset=8+32*n, count=n)
    strata = superclass.astype(np.int64) * 256 + side
    results = []
    for g, name in enumerate(("A", "B", "AB")):
        mask = json.loads((ROOT / f"config/three_cue_masks/{name}.json").read_text())
        group = np.flatnonzero(np.isin(ids, np.asarray(mask["body_ids"], dtype=np.int64)))
        if len(group) != len(mask["body_ids"]):
            raise ValueError(f"Unknown or repeated IDs in {name}")
        labels, counts = np.unique(strata[group], return_counts=True)
        pools = [(np.flatnonzero(strata == label), count) for label, count in zip(labels, counts)]
        rng = np.random.default_rng(np.random.SeedSequence([1031, g]))
        observed = basis[:,group].mean(axis=1)
        null = np.empty((args.permutations, len(basis)))
        for i in range(len(null)):
            selection = np.concatenate([rng.choice(pool, count, replace=False) for pool, count in pools])
            null[i] = basis[:,selection].mean(axis=1)
        for k, val in enumerate(observed):
            tail = np.count_nonzero(null[:,k] >= val)
            results.append([name, k+1, len(group), val, null[:,k].mean(),
                            *np.quantile(null[:,k], [0.025, 0.975]), tail,
                            (1+tail)/(1+len(null))])
    raw = np.array([r[-1] for r in results])
    order = np.argsort(raw)
    adjusted = np.zeros_like(raw)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(raw[order]*np.arange(len(raw),0,-1)))
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mask","component","cells","mean_loading","null_mean","null_low95","null_high95",
                    "draws_at_least_observed","p_upper","p_holm"])
        for row, adj in zip(results, adjusted):
            w.writerow([*row, adj])


if __name__ == "__main__":
    main()
