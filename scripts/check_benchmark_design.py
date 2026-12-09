"""Audit factorial coverage, graph identity and the fixed matched-random visual lesions."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from benchmark_campaign import CONDITIONS, DATA, ROOT, graph_arrays, graph_info


def check(plan, pilot=False):
    rows=plan["trials"]
    actual={(r["benchmark"],r["spec"],r["seed"],r["arm"],r["state"],r["cue"]) for r in rows}
    if len(actual)!=len(rows) or len({r["key"] for r in rows})!=len(rows):
        raise ValueError("Duplicate trial or output key")
    expected=set()
    for spec in plan["draws"]:
        for bench,(cues,states) in CONDITIONS.items():
            seeds=sorted({r["seed"] for r in rows})
            arms=list(plan["masks"])
            if pilot:
                if (spec=="native")==(bench=="vinegar"):
                    continue
                seeds=[{"looming":703,"pursuit":704,"vinegar":701}[bench]]
                arms=["intact","LPLC2"] if bench=="looming" else ["intact"]
                if bench=="looming":
                    cues=["expansion","loomBlank"]
            expected.update(product([bench],[spec],seeds,arms,states,cues))
    if actual != expected:
        raise ValueError(f"Incomplete design (missing {len(expected-actual)}, unexpected {len(actual-expected)})")
    arrays=graph_arrays()
    for spec,d in plan["draws"].items():
        if graph_info(spec,arrays)!=(d["wiring"],d["indices"],d["weights"]):
            raise ValueError(f"Draw differs from manifest {spec}")
    raw=(DATA/"neurons.bin").read_bytes()
    n=json.loads((DATA/"meta.json").read_text())["N"]
    ids=np.frombuffer(raw,"<i8",n,8)
    sc=np.frombuffer(raw,"u1",n,8+31*n)
    side=np.frombuffer(raw,"u1",n,8+32*n)
    indices={str(b):i for i,b in enumerate(ids)}
    def mask(name):
        return {indices[str(b)] for b in json.loads((ROOT/plan["masks"][name]).read_text())["body_ids"]}
    union=mask("visualUnion")
    if union!=mask("LC10a")|mask("LPLC2"):
        raise ValueError("Incorrect visual union")
    for arm in ["LPLC2","LC10a","visualUnion"]:
        reference,control=mask(arm),mask("random"+arm)
        strata=lambda cells: Counter((sc[i],side[i]) for i in cells)
        if control & union or strata(control)!=strata(reference):
            raise ValueError(f"Unmatched random lesion {arm}")
    print(f"Verified {len(actual)} conditions on {len(plan['draws'])} distinct graph inputs.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    check(json.loads(args.manifest.read_text()),args.pilot)
