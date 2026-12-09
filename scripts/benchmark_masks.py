"""Build a union of body-ID masks or a disjoint random mask matched by side and superclass."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_campaign import DATA


def build(paths, seed, exclusions):
    n = json.loads((DATA / "meta.json").read_text())["N"]
    raw = (DATA / "neurons.bin").read_bytes()
    ids = np.frombuffer(raw,"<i8",n,8)
    sides = np.frombuffer(raw,"u1",n,8+32*n)
    classes = np.frombuffer(raw,"u1",n,8+31*n)
    by_id = {str(v):i for i,v in enumerate(ids)}
    def load(files):
        return {by_id[str(b)] for p in files for b in json.loads(p.read_text())["body_ids"]}
    selected = load(paths)
    if not selected:
        raise ValueError("Empty lesion")
    if seed is not None:
        excluded = selected | load(exclusions)
        rng = random.Random(seed)
        strata = Counter((sides[i],classes[i]) for i in selected)
        selected = set()
        for (s,c),k in sorted(strata.items()):
            pool = sorted(set(np.flatnonzero((sides==s)&(classes==c))) - excluded)
            selected.update(rng.sample(pool,k))
    return [str(ids[i]) for i in sorted(selected)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("masks",nargs="+",type=Path)
    p.add_argument("--random-seed",type=int)
    p.add_argument("--exclude",type=Path,action="append",default=[])
    a=p.parse_args()
    result=build(a.masks,a.random_seed,a.exclude)
    with a.output.open("x") as f:
        json.dump(dict(name=a.output.stem,body_ids=result,draw_seed=a.random_seed),f,indent=1)
