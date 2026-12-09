"""Summaries with independent graphs and seeds as the units of comparison."""
from collections import defaultdict

import numpy as np


def family_contrasts(contrasts, draws):
    per_draw = defaultdict(lambda: defaultdict(list))
    for item in contrasts:
        if item["contrast"] != "wiring_minus_native":
            continue
        bench, spec, seed, arm, state, cue = item["condition"]
        key = bench, draws[spec]["family"], arm, state, cue
        per_draw[key][spec].append(item["values"]["primary"])
    return [dict(condition=k, draw_means={s:float(np.mean(x)) for s,x in v.items()},
                 independent_draws=len(v), mean=float(np.mean([np.mean(x) for x in v.values()])),
                 draw_sd=float(np.std([np.mean(x) for x in v.values()],ddof=1)) if len(v)>1 else None)
            for k,v in per_draw.items()]


def dissociation(contrasts, seeds):
    # Prespecified held-out test on the native downstream population rate.
    # Each seed must have intact, reciprocal and matched-random arms in both tasks.
    if not seeds:
        return {"status":"unevaluated", "reason":"No held-out seeds designated"}
    by_key = {tuple(c["condition"]):c["values"]["downstream"] for c in contrasts
              if c["contrast"]=="stimulus_minus_blank"}
    outcomes=[]
    for seed in sorted(seeds):
        effects={}
        for bench,state,cue,target,reciprocal in [
            ("looming","baseline","expansion","LPLC2","LC10a"),
            ("pursuit","courtshipProxy","moving","LC10a","LPLC2")]:
            arms = ["intact",target,reciprocal,"random"+target,"random"+reciprocal]
            keys=[(bench,"native",seed,a,state,cue) for a in arms]
            if any(k not in by_key for k in keys):
                return {"status":"unevaluated","reason":"Incomplete held-out reciprocal or random controls"}
            baseline,lesioned,spared,random_target,random_other = [by_key[k] for k in keys]
            if baseline < 1.0:
                return {"status":"unevaluated","reason":"Intact downstream response below 1 spike/s/cell"}
            effects[bench]=dict(intact=baseline, target_loss=1-lesioned/baseline,
                                reciprocal_change=spared/baseline-1,
                                random_target_change=random_target/baseline-1,
                                random_reciprocal_change=random_other/baseline-1)
        passed=all(e["target_loss"]>=.5 and max(abs(e[k]) for k in
                   ("reciprocal_change","random_target_change","random_reciprocal_change"))<=.2 for e in effects.values())
        outcomes.append(dict(seed=seed,effects=effects,pass_criteria=passed))
    return dict(status="evaluated",passed=all(x["pass_criteria"] for x in outcomes),per_seed=outcomes)
