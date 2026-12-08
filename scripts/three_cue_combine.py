"""Combine complete per-graph lesion contrasts from one prespecified production plan.

python scripts/three_cue_combine.py PLAN.json INPUT_DIRECTORY OUTPUT_DIRECTORY
Place one behavioral CSV per graph below INPUT_DIRECTORY. The decision criteria are
optional and must be chosen on independent calibration data before testing.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

CUES = ("food", "loom", "female")
ARMS = ("A", "B", "AB", "rA1", "rB1", "rAB1")


def load_blocks(root, plan):
    blocks = {}
    for path in sorted(root.rglob("*.csv")):
        with path.open() as f:
            rows = csv.DictReader(f)
            if not rows.fieldnames or "deficit_cm_A" not in rows.fieldnames:
                continue
            for row in rows:
                key = (row["family"], row["graph"], int(row["seed"]))
                block = blocks.setdefault(key, {})
                cue = row["cue"]
                if cue in block or cue not in CUES:
                    raise ValueError(f"Duplicate or invalid cue {key}/{cue}")
                metrics = {arm: float(row["deficit_cm_"+arm]) for arm in ARMS}
                metrics["intact"] = float(row["intact_cm"])
                if not all(map(math.isfinite, metrics.values())):
                    raise ValueError(f"Nonfinite effect at {key}")
                block[cue] = metrics
    expected = set()
    for family, graphs in plan["families"].items():
        count = plan["trials_per_cell"] // len(graphs)
        for i in range(len(graphs)):
            start = plan["first_seed"] + i * count
            expected.update((family, f"g{i:05d}", s) for s in range(start, start + count))
    if expected != blocks.keys() or any(set(b) != set(CUES) for b in blocks.values()):
        raise ValueError("Graph/seed/cue coverage differs from the frozen plan")
    return blocks


def effect_values(block, scales):
    values = {}
    for cue, vals in block.items():
        for key, value in vals.items():
            values[f"{cue}.{key}"] = value
        values[f"{cue}.joint_minus_additive"] = vals["AB"] - vals["A"] - vals["B"]
        values[f"{cue}.random_joint_minus_additive"] = vals["rAB1"] - vals["rA1"] - vals["rB1"]
        values[f"{cue}.joint_minus_random_joint"] = (values[f"{cue}.joint_minus_additive"] -
                                                     values[f"{cue}.random_joint_minus_additive"])
    if scales:
        values["food_loom.crossover"] = ((block["food"]["A"] - block["food"]["B"]) / scales["food"] -
                                         (block["loom"]["A"] - block["loom"]["B"]) / scales["loom"])
    return values


def summarize(samples):
    a = np.array(samples, dtype=np.float64)
    mean = float(a.mean())
    if len(a) < 2:
        return dict(mean=mean, low90=None, high90=None, low95=None, high95=None)
    se = a.std(ddof=1) / math.sqrt(len(a))
    h90, h95 = (t.ppf([0.95, 0.975], len(a)-1) * se).tolist()
    return dict(mean=mean, low90=mean-h90, high90=mean+h90, low95=mean-h95, high95=mean+h95)


def decisions(interval, settings):
    out = {}
    for cue, target, spared in (("food", "A", "B"), ("loom", "B", "A")):
        deficit = interval[f"{cue}.{target}"]
        off = interval[f"{cue}.{spared}"]
        margin = settings[cue]["spared_margin_cm"]
        out[f"{cue}_intact_dynamic_range"] = interval[f"{cue}.intact"]["low90"] > settings[cue]["intact_floor_cm"]
        out[f"{cue}_impaired"] = deficit["low90"] > settings[cue]["impairment_min_cm"]
        out[f"{cue}_spared"] = off["low90"] > -margin and off["high90"] < margin
    out["positive_crossover"] = interval["food_loom.crossover"]["low90"] > 0
    return {**out, "all_numeric_criteria_met": all(out.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--criteria", type=Path,
                   help="JSON keyed by food and loom: scale_cm, intact_floor_cm, impairment_min_cm, spared_margin_cm")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    settings = json.loads(args.criteria.read_text()) if args.criteria else None
    scales = {}
    if settings is not None:
        for cue in ("food", "loom"):
            for key in ("scale_cm", "intact_floor_cm", "impairment_min_cm", "spared_margin_cm"):
                if not math.isfinite(settings[cue][key]) or settings[cue][key] <= 0:
                    raise ValueError(f"Expected a positive prespecified {cue}.{key}")
            scales[cue] = settings[cue]["scale_cm"]
    blocks = load_blocks(args.inputs, plan)
    ref = [family for family, graphs in plan["families"].items() if graphs == ["native"]]
    if len(ref) != 1:
        raise ValueError("A unique native reference family is required")
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (family, graph, seed), block in blocks.items():
        values = effect_values(block, scales)
        baseline = effect_values(blocks[ref[0], "g00000", seed], scales)
        for metric, value in values.items():
            data[family, "within_wiring"][metric][graph].append(value)
            if family != ref[0]:
                data[family, "minus_seed_matched_native"][metric][graph].append(value - baseline[metric])

    args.out.mkdir(parents=True, exist_ok=True)
    verdict = {}
    with (args.out / "combined.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wiring_family","comparison","effect","independent_unit","n","mean","low90","high90","low95","high95"])
        for (family, comparison), metrics in sorted(data.items()):
            intervals = {}
            for metric, graphs in sorted(metrics.items()):
                if len(graphs) == 1:
                    samples = next(iter(graphs.values()))
                    unit = "paired seed, fixed graph"
                else:
                    samples = [np.mean(values) for values in graphs.values()]
                    unit = "graph mean"
                bounds = summarize(samples)
                w.writerow([family,comparison,metric,unit,len(samples),*bounds.values()])
                intervals[metric] = bounds
            if settings and comparison == "within_wiring" and intervals["food_loom.crossover"]["low90"] is not None:
                verdict[family] = decisions(intervals, settings)
    (args.out / "decision.json").write_text(json.dumps(
        {"criteria": settings, "per_family": verdict, "multiplicity": "per prespecified family; exploratory comparisons unadjusted"},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
