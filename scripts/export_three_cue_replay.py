"""Export compact replay data from the ten-trial manifest and matched controls."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from run_three_cue_dry import PILOT, ROOT, SMOKE
from three_cue_contrasts import endpoint


def load_trial(directory, name):
    path = directory / name
    meta = json.loads((path / "trial.json").read_text())
    counts = gzip.decompress((path / "counts.u8.gz").read_bytes())
    bins, neurons = meta["shape"]
    if len(counts) != bins * neurons or bins != 40 or meta["binMs"] != 50:
        raise ValueError(f"Unexpected recording dimensions in {path}")
    return {
        "meta": meta,
        "poses": [[p["ms"], *p["xyz_cm"], p["yaw_rad"], p["behavior"]] for p in meta["poses"]],
        "spikes": [sum(counts[i:i+neurons]) for i in range(0, len(counts), neurons)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=SMOKE)
    parser.add_argument("--intact", type=Path, default=PILOT)
    parser.add_argument("--scores", type=Path, default=SMOKE / "nmf_scores.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "site/public/three-cue/replay-data.js")
    args = parser.parse_args()
    scores = {}
    with args.scores.open() as stream:
        for row in csv.DictReader(stream):
            scores.setdefault(row["trial"], []).append(
                (int(row["bin_end_ms"]), [float(row[f"factor_{i}"]) for i in range(1, 5)])
            )
    recordings, steps = {}, []
    manifest = json.loads((args.trials / "dry_run.json").read_text())
    for task in manifest["trials"]:
        prefix = f"{task['graph']}-{task['seed']}"
        arm, cue = task["lesion"], task["cue"]
        intact, name = f"{prefix}-{cue}", f"{prefix}-{cue}-{arm}"
        blank, intact_blank = f"{prefix}-blank-{arm}", f"{prefix}-blank"
        for directory, key in ((args.trials, name), (args.trials, blank),
                               (args.intact, intact), (args.intact, intact_blank)):
            if key in recordings:
                continue
            trial = load_trial(directory, key)
            projected = sorted(scores[key])
            if [t for t, _ in projected] != list(range(-950, 1001, 50)):
                raise ValueError(f"Unexpected NMF bin times for {key}")
            trial["factors"] = [v for _, v in projected]
            recordings[key] = trial
        selected, reference = recordings[name], recordings[intact]
        if selected["meta"]["mujoco"] != reference["meta"]["mujoco"]:
            raise ValueError(f"Cannot pair different MuJoCo versions for {name}")
        steps.append({
            "trial": name, "intact": intact, "blank": blank, "intactBlank": intact_blank,
            "cue": cue, "arm": arm, "cutEdges": selected["meta"]["cut_edges"],
            "cells": len(selected["meta"]["lesion_body_ids"]), "seed": task["seed"],
            "version": selected["meta"]["mujoco"],
            "target": selected["meta"]["target"],
            "score": endpoint(selected["meta"], recordings[blank]["meta"]) if cue != "blank" else None,
            "intactScore": endpoint(reference["meta"], recordings[intact_blank]["meta"]) if cue != "blank" else None,
        })
    for trial in recordings.values():
        del trial["meta"]
    payload = json.dumps({"steps": steps, "recordings": recordings}, separators=(",", ":"), allow_nan=False)
    args.output.write_text(f"window.threeCueReplay = {payload};\n")


if __name__ == "__main__":
    main()
