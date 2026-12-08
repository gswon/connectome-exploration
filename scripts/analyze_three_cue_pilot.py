"""Summarize a paired, single-seed pilot recorded by site/scripts/three_cue_trial.mjs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CUES = ("loom", "female", "food")
WIRINGS = ("native", "global")
ROOT = Path(__file__).resolve().parents[1]


def read_trial(root, wiring, seed, cue):
    path = root / f"{wiring}-{seed}-{cue}"
    record = json.loads((path / "trial.json").read_text())
    if (record["wiring"], record["seed"], record["cue"]) != (wiring, seed, cue):
        raise ValueError(f"Mislabeled trial {path}")
    counts = np.frombuffer(gzip.decompress((path / "counts.u8.gz").read_bytes()), dtype=np.uint8)
    if record["shape"] != [40, record["N"]] or record["binMs"] != 50:
        raise ValueError(f"Unexpected binning in {path}")
    return record, counts.reshape(record["shape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    features, rows, changes, paths, headings = [], [], [], [], []
    blank_paths = {}
    meta = json.loads((ROOT / "site/public/data/meta.json").read_text())
    n = meta["N"]
    neuron_file = ROOT / "site/public/data/neurons.bin"
    ids = np.fromfile(neuron_file, dtype="<i8", count=n, offset=8)
    expected_hash = hashlib.sha256(ids.tobytes()).hexdigest()
    for wiring in WIRINGS:
        sham, blank = read_trial(args.root, wiring, args.seed, "blank")
        blank_pos = np.array([p["xyz_cm"][:2] for p in sham["poses"][20:]])
        heading = sham["poses"][20]["yaw_rad"]
        rotation = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
        blank_paths[wiring] = (blank_pos - blank_pos[0]) @ rotation
        for cue in CUES:
            trial, counts = read_trial(args.root, wiring, args.seed, cue)
            if (trial["neuron_ids_sha256"] != expected_hash or sham["neuron_ids_sha256"] != expected_hash or
                    trial["weights_sha256"] != sham["weights_sha256"] or
                    not np.array_equal(counts[:20], blank[:20]) or trial["poses"][:21] != sham["poses"][:21]):
                raise ValueError(f"Unmatched cell order, graph, or baseline for {wiring}/{cue}")
            diff = counts[20:].astype(np.float32) - blank[20:]
            features.append(diff)
            delta = diff.sum(axis=0).astype(np.int32)
            changes.append(delta)
            if not all(p["alive"] for p in trial["poses"]):
                raise ValueError(f"Fly died during {wiring}/{cue}")
            pos = np.array([p["xyz_cm"] for p in trial["poses"][20:]])
            times = [p["ms"] for p in trial["poses"][20:]]
            if times != list(range(0, 1001, 50)) or not np.isfinite(pos).all():
                raise ValueError("Invalid movement record")
            target = np.array([trial["target"]["x"], trial["target"]["y"]])
            paths.append((pos[:,:2] - pos[0,:2]) @ rotation)
            headings.append((target - pos[0,:2]) @ rotation)
            progress = np.linalg.norm(pos[0,:2] - target) - np.linalg.norm(pos[-1,:2] - target)
            blank_progress = np.linalg.norm(blank_pos[0] - target) - np.linalg.norm(blank_pos[-1] - target)
            rows.append([wiring, cue, int(np.count_nonzero(counts[20:].any(axis=0))),
                         int((delta > 0).sum()), int((delta < 0).sum()),
                         float(np.linalg.norm(np.diff(pos[:,:2], axis=0), axis=1).sum()),
                         float(progress) if cue != "loom" else "",
                         float(progress - blank_progress) if cue != "loom" else "",
                         float(pos[:,2].max()-pos[0,2])])
    with (args.root / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wiring","cue","cells_fired","cells_above_blank","cells_below_blank",
                         "horizontal_path_cm","toward_target_cm","toward_target_above_blank_cm","peak_height_gain_cm"])
        writer.writerows(rows)
    with gzip.open(args.root / "neuron_responses.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index","body_id","type"] + [f"{w}_{c}_minus_blank_spikes" for w,c,*_ in rows])
        writer.writerows(zip(range(n), ids, meta["types"], *changes, strict=True))

    # Aggregate by anatomical type without discarding either silent or inhibited cells.
    types, type_index, type_size = np.unique(np.array(meta["types"], dtype=str),
                                             return_inverse=True, return_counts=True)
    with (args.root / "cell_types.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wiring", "cue", "type", "cells", "mean_delta_hz", "cells_above_blank", "cells_below_blank"])
        for (wiring, cue, *_), delta in zip(rows, changes, strict=True):
            totals = np.bincount(type_index, weights=delta)
            inc = np.bincount(type_index[delta > 0], minlength=len(types))
            dec = np.bincount(type_index[delta < 0], minlength=len(types))
            writer.writerows((wiring, cue, t, count, total / count, up, down)
                             for t, count, total, up, down in zip(types, type_size, totals, inc, dec, strict=True))

    # Each observation is one 50 ms bin. Fit all preprocessing and PCA axes on native only.
    x = np.concatenate(features)
    native_bins = len(CUES)*20
    x -= x[:native_bins].mean(axis=0)
    train = x[:native_bins]
    values, vectors = np.linalg.eigh(train @ train.T)
    if values[-2] <= 0:
        raise ValueError("Fewer than two native PCA dimensions")
    basis = train.T @ (vectors[:, -2:][:, ::-1] / np.sqrt(values[-2:][::-1]))
    coords = (x @ basis).reshape(len(rows),20,2)
    variance = values[-2:][::-1] / values.clip(0).sum()
    with (args.root / "dimensions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wiring", "pooled_bins", "participation_ratio", "components_for_90pct", "own_PC1_fraction", "own_PC2_fraction"])
        for i, wiring in enumerate(WIRINGS):
            block = x[i * native_bins:(i + 1) * native_bins]
            centered = block - block.mean(axis=0)
            eigenvalues = np.linalg.eigvalsh(centered @ centered.T)[::-1].clip(0)
            if eigenvalues.sum() == 0:
                writer.writerow([wiring, len(block), "", "", "", ""])
                continue
            fractions = eigenvalues / eigenvalues.sum()
            rank90 = int(np.searchsorted(np.cumsum(fractions), 0.9)) + 1
            writer.writerow([wiring, len(block), 1 / (fractions @ fractions), rank90, *fractions[:2]])
    fig, panels = plt.subplots(2, 2, figsize=(9, 7.5), sharex="row", sharey="row", layout="constrained")
    axes = panels[0]
    with (args.root / "latent.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wiring","cue","bin_end_ms","native_PC1","native_PC2"])
        for i,(wiring,cue,*_) in enumerate(rows):
            ax = axes[WIRINGS.index(wiring)]
            z = coords[i]
            line, = ax.plot(*z.T, label=cue, alpha=.85, lw=1.4)
            ax.scatter(*z[0], marker="o", facecolors="white", edgecolors=line.get_color())
            ax.scatter(*z[-1], marker="s", color=line.get_color(), s=24)
            writer.writerows((wiring,cue,(b+1)*50,*v) for b,v in enumerate(z))
            body = panels[1, WIRINGS.index(wiring)]
            body.plot(*paths[i].T, color=line.get_color(), lw=1.4)
            body.scatter(*paths[i][-1], marker="s", color=line.get_color(), s=24)
            if cue in ("food", "female"):
                body.scatter(*headings[i], marker="x", color=line.get_color(), label=f"{cue} source at onset")
    for ax,w in zip(axes,WIRINGS):
        ax.set_title("Native" if w == "native" else "One weight shuffle")
        ax.set_xlabel(f"Native PC1 ({variance[0]:.1%})")
    axes[0].set_ylabel(f"Native PC2 ({variance[1]:.1%})")
    axes[1].legend()
    for body, wiring in zip(panels[1], WIRINGS):
        body.plot(*blank_paths[wiring].T, color="gray", linestyle=":", label="blank movement")
        body.scatter(0, 0, facecolors="white", edgecolors="black", s=24)
        body.set_aspect("equal", adjustable="box")
        body.set_xlabel("Forward from onset (cm)")
    # Equal data scales and square panels keep paths comparable at both wiring levels.
    body_ax = panels[1, 0]
    xmin, xmax = body_ax.get_xlim()
    ymin, ymax = body_ax.get_ylim()
    half = max(xmax - xmin, ymax - ymin) / 2
    body_ax.set_xlim((xmin + xmax) / 2 - half, (xmin + xmax) / 2 + half)
    body_ax.set_ylim((ymin + ymax) / 2 - half, (ymin + ymax) / 2 + half)
    panels[1, 0].set_ylabel("Left from onset (cm)")
    panels[1, 1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), fontsize=8)
    fig.suptitle(f"Neural responses relative to blank and freely moving body paths · seed ({args.seed})\nNeural paths begin in the first 50 ms bin. Squares mark the 1 s endpoint.")
    fig.savefig(args.root / "latent.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
