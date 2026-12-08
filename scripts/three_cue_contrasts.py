"""Calculate seed-paired behavior and optional NMF lesion effects on one graph."""
import argparse
import csv
import json
import math
from pathlib import Path

CUES = ("loom", "female", "food", "blank")
ARMS = ("intact", "A", "B", "AB", "rA1", "rB1", "rAB1")


def endpoint(trial, blank):
    poses = [p for p in trial["poses"] if p["ms"] >= 0]
    baseline = [p for p in blank["poses"] if p["ms"] >= 0]
    expected = list(range(0, 1001, 50))
    if any([p["ms"] for p in track] != expected for track in (poses, baseline)):
        raise ValueError("Incomplete response window")
    blank_target = blank["target"]
    if trial["cue"] == "food" and "foodSource" in trial:
        blank_target = blank.get("foodSource")
    if poses[0] != baseline[0] or trial["target"] != blank_target:
        raise ValueError("Cue and blank differ at onset")
    if trial["cue"] == "loom":
        return max(p["xyz_cm"][2] for p in poses) - max(p["xyz_cm"][2] for p in baseline)
    target = (trial["target"]["x"], trial["target"]["y"])
    return math.dist(baseline[-1]["xyz_cm"][:2], target) - math.dist(poses[-1]["xyz_cm"][:2], target)


def nmf_means(path, wiring, seeds, arms):
    # One projection shard per invocation, with its own frozen basis. Keep pre/post sums
    # and bin coverage only; the raw per-bin file remains available for time-course analysis.
    sums, seen = {}, {}
    with path.open() as f:
        reader = csv.DictReader(f)
        factors = [col for col in reader.fieldnames if col.startswith("factor_")]
        if not factors:
            raise ValueError("No NMF factors")
        for row in reader:
            key = (int(row["seed"]), row["lesion"], row["cue"])
            if row["wiring"] != wiring or key[0] not in seeds or key[1] not in arms:
                continue
            t = int(row["bin_end_ms"])
            times = seen.setdefault(key, set())
            if t not in range(-950, 1001, 50) or t in times:
                raise ValueError(f"Unexpected or repeated bin {key}/{t}")
            times.add(t)
            values = sums.setdefault(key, [0.] * len(factors))
            for i, name in enumerate(factors):
                value = float(row[name])
                if not math.isfinite(value):
                    raise ValueError(f"Invalid latent score {key}/{name}")
                values[i] += value / 20 if t > 0 else -value / 20
    for key in sums:
        if len(seen[key]) != 40:
            raise ValueError(f"Incomplete NMF record {key}")
    return factors, sums


def contrasts(scores, arms):
    deficits = {arm: scores["intact"] - scores[arm] for arm in arms[1:] if arm in scores}
    joint = deficits["AB"] - deficits["A"] - deficits["B"] if "AB" in deficits else ""
    random_joint = ""
    if "rAB1" in arms:
        random_joint = deficits["rAB1"] - deficits["rA1"] - deficits["rB1"]
    return [scores["intact"], *(deficits.get(a, "") for a in arms[1:]), joint, random_joint]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first-seed", required=True, type=int)
    parser.add_argument("--seeds", required=True, type=int)
    parser.add_argument("--wiring", required=True, help="Recorded graph basename")
    parser.add_argument("--targeted-only", action="store_true", help="Estimate A, B and AB without random-mask controls")
    parser.add_argument("--dry-run", action="store_true", help="Use the explicit dry_run.json targeted-trial schedule")
    parser.add_argument("--intact-dir", type=Path, help="Intact native pilot trials recorded with the original runner")
    parser.add_argument("--latent-scores", type=Path, help="One score file for these trials projected using a single basis")
    args = parser.parse_args()
    if args.seeds < 1 or (args.intact_dir and args.wiring != "native"):
        parser.error("Require positive seed count; separate historical intact controls apply only to native")
    arms = ARMS[:4] if args.targeted_only else ARMS
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    scheduled = None
    if args.dry_run:
        if not args.targeted_only:
            parser.error("A targeted dry-run manifest requires --targeted-only")
        manifest = json.loads((args.graph_dir / "dry_run.json").read_text())
        scheduled = {(t["seed"], t["lesion"], t["cue"]) for t in manifest["trials"] if t["graph"] == args.wiring}
        for seed in seeds:
            needed = {(seed, a, c) for a in ("A","B") for c in CUES} | {(seed,"AB","blank")}
            if not needed.issubset(scheduled):
                raise ValueError("Dry run requires both single lesions on every cue and a joint-lesion blank")
    factors, means = nmf_means(args.latent_scores, args.wiring, seeds, arms) if args.latent_scores else ([], {})
    identity = ["family", "graph", "seed", "cue", "bearing", "onset_behavior"]
    partial = args.out.with_suffix(".partial.csv")
    latent_path = args.out.with_suffix(".latent.csv")
    from contextlib import ExitStack
    with ExitStack() as stack:
        writer = csv.writer(stack.enter_context(partial.open("w", newline="")))
        writer.writerow(identity + ["intact_cm"] + ["deficit_cm_"+a for a in arms[1:]] +
                        ["joint_minus_additive_cm", "random_joint_minus_additive_cm"])
        if factors:
            latent_partial = latent_path.with_suffix(".partial.csv")
            latent_writer = csv.writer(stack.enter_context(latent_partial.open("w", newline="")))
            latent_writer.writerow(identity + ["component", "intact"] + ["deficit_"+a for a in arms[1:]] +
                                   ["joint_minus_additive", "random_joint_minus_additive"])
        for seed in seeds:
            outcomes = {cue: {} for cue in CUES if cue != "blank"}
            bearings = {}
            reference = None
            index_hash = None
            for arm in arms:
                trials = {}
                for cue in CUES:
                    if scheduled is not None and arm != "intact" and (seed, arm, cue) not in scheduled:
                        continue
                    name = f"{args.wiring}-{seed}-{cue}" + (f"-{arm}" if arm != "intact" else "")
                    historical = arm == "intact" and args.intact_dir is not None
                    folder = args.intact_dir if historical else args.graph_dir
                    trial = json.loads((folder / name / "trial.json").read_text())
                    if (trial["seed"], trial["cue"], trial.get("lesion", "intact"), trial["wiring"]) != (seed, cue, arm, args.wiring):
                        raise ValueError(f"Mislabeled trial {name}")
                    if not historical:
                        index_hash = index_hash or trial["indices_sha256"]
                        if trial["indices_sha256"] != index_hash:
                            raise ValueError(f"Graph topology differs for {name}")
                    pre = ([p for p in trial["poses"] if p["ms"] <= 0], trial["weights_sha256"], trial["neuron_ids_sha256"])
                    if reference is None:
                        reference = pre
                    elif pre != reference:
                        raise ValueError(f"Unmatched graph or pre-cue state for {name}")
                    trials[cue] = trial
                for cue in outcomes:
                    if cue in trials:
                        if arm == "intact":
                            trial = trials[cue]
                            bearings[cue] = trial["bearing"]
                            if cue == "food" and "foodSource" in trial:
                                pose = next(p for p in trial["poses"] if p["ms"] == 0)
                                x, y = pose["xyz_cm"][:2]
                                angle = math.atan2(trial["target"]["y"] - y, trial["target"]["x"] - x)
                                bearings[cue] = math.remainder(angle - pose["yaw_rad"], 2 * math.pi)
                        outcomes[cue][arm] = endpoint(trials[cue], trials["blank"])
            for cue, scores in outcomes.items():
                key = [args.graph_dir.parent.name, args.graph_dir.name, seed, cue,
                       bearings[cue], reference[0][-1]["behavior"]]
                writer.writerow(key + contrasts(scores, arms))
                for i, name in enumerate(factors):
                    per_arm = {a: means[seed, a, cue][i] - means[seed, a, "blank"][i] for a in scores}
                    latent_writer.writerow(key + [name] + contrasts(per_arm, arms))
    partial.replace(args.out)
    if factors:
        latent_partial.replace(latent_path)


if __name__ == "__main__":
    main()
