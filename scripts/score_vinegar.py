"""Score recorded gamma-KC pulse responses against Aragon et al. Figure 6."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Fixed before scoring. GCaMP6s-like shape approximation with unit-area discrete kernel.
RISE_S, DECAY_S = 0.15, 1.0


def biological(folder):
    groups = {}
    with (folder / "aragon.csv").open() as stream:
        for row in csv.DictReader(stream):
            rois = [float(row[f"gamma{i}"]) for i in (2, 3, 4, 5)]
            groups.setdefault(row["fly"], []).append([float(row["seconds"]), np.mean(rois)])
    times = np.array(groups["1"])[:, 0]
    if set(groups) != {"1", "2", "3"} or not np.allclose(times, np.linspace(-2, 6, 41)):
        raise ValueError("Incomplete Figure 6 time series")
    flies = []
    for fly in sorted(groups):
        t, y = np.array(groups[fly]).T
        if not np.array_equal(t, times):
            raise ValueError("Different imaging time grids")
        flies.append(y - y[t < 0].mean())
    return times, np.array(flies)


def gamma_counts(counts, meta, path):
    gamma_ids = np.array(meta["gammaBodyIds"], dtype="<i8")
    if not gamma_ids.size or len(np.unique(gamma_ids)) != gamma_ids.size:
        raise ValueError(f"Invalid gamma Kenyon-cell IDs in {path}")
    population = meta.get("countPopulation")
    if population is None and counts.shape[1] == gamma_ids.size:
        # The original pilot archived only the gamma cells, in gammaBodyIds order.
        return counts
    if population != "all" or counts.shape[1] != meta["N"]:
        raise ValueError(f"Unexpected neuron count in {path}")
    ids = np.fromfile(ROOT / "site/public/data/neurons.bin", "<i8", offset=8, count=meta["N"])
    if ids.size != meta["N"] or hashlib.sha256(ids.tobytes()).hexdigest() != meta["neuron_ids_sha256"]:
        raise ValueError(f"Neuron column order differs from the recording in {path}")
    gamma = np.isin(ids, gamma_ids)
    if np.count_nonzero(gamma) != gamma_ids.size:
        raise ValueError(f"Gamma Kenyon-cell IDs missing from {path}")
    return counts[:, gamma]


def model(folder, graph, seed, cue, times):
    path = folder / f"{graph}-{seed}-{cue}"
    m = json.loads((path / "trial.json").read_text())
    raw = gzip.decompress((path / "counts.u8.gz").read_bytes())
    if (m["wiring"], m["seed"], m["cue"], m["mujoco"], m["lesion"]) != (graph, seed, cue, "3.13.0", "intact"):
        raise ValueError(f"Unexpected recording {path}")
    if hashlib.sha256(raw).hexdigest() != m["counts_sha256"] or not all(p["alive"] for p in m["poses"]):
        raise ValueError(f"Invalid recording {path}")
    bins, n = m["shape"]
    if bins != 200 or m["firstBinStartMs"] != -4000 or m["binMs"] != 50:
        raise ValueError(f"Unexpected recording dimensions {path}")
    counts = np.frombuffer(raw, dtype=np.uint8).reshape(bins, n)
    ends = np.arange(-3950, 6050, 50)
    log = m["driveLog"]
    if len(log) != bins:
        raise ValueError("Incomplete antennal log")
    for row, end in zip(log, ends):
        expected = int(cue == "pulse" and 0 < end <= 3000)
        rates = row["ratesHz"]
        if row["binEndMs"] != end or row["strength"] != expected or not rates["left"] or rates["left"] != rates["right"]:
            raise ValueError(f"Invalid bilateral stimulus in {path}")
    dt = 0.05
    lag = np.arange(bins) * dt
    kernel = np.exp(-lag / DECAY_S) - np.exp(-lag / RISE_S)
    predicted = np.convolve(gamma_counts(counts, m, path).mean(axis=1) / dt, kernel / kernel.sum())[:bins]
    y = np.interp(times, ends / 1000, predicted)
    return y - y[times < 0].mean(), counts[ends <= 0], m


def correlation(x, y):
    if min(np.std(x), np.std(y)) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def score(folder, graph, seeds):
    times, flies = biological(folder)
    pulses, blanks = [], []
    for seed in seeds:
        pulse, pre, meta = model(folder, graph, seed, "pulse", times)
        blank, sham_pre, sham = model(folder, graph, seed, "pulseBlank", times)
        if not np.array_equal(pre, sham_pre) or any(meta[k] != sham[k] for k in
                ("gammaBodyIds", "weights_sha256", "indices_sha256", "neuron_ids_sha256")):
            raise ValueError(f"Unmatched blank for {seed}")
        pulses.append(pulse)
        blanks.append(blank)
    primary = times >= 0
    early = (times > 0) & (times <= 1)
    observed, predicted = flies.mean(axis=0), np.mean(pulses, axis=0)
    return dict(graph=graph, seeds=seeds, gammaCells=len(meta["gammaBodyIds"]), seconds=times.tolist(),
                flies=flies.tolist(), pulses=np.array(pulses).tolist(), blanks=np.array(blanks).tolist(),
                pearson=correlation(observed[primary], predicted[primary]),
                perFlyPearson=[correlation(f[primary], predicted[primary]) for f in flies],
                realEarly=float(observed[early].mean()), modelEarly=float(predicted[early].mean()),
                blankEarly=float(np.mean(blanks, axis=0)[early].mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/vinegar")
    parser.add_argument("--graph", default="native")
    parser.add_argument("--seeds", type=int, nargs="+", default=[701, 702])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each simulation seed must be distinct")
    args.output.write_text(json.dumps(score(args.folder, args.graph, args.seeds), allow_nan=False) + "\n")
