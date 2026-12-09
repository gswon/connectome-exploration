"""Fit a pilot NMF basis to nonnegative neural counts and project trials in that basis.

fit OUT_DIR TRIAL_DIR...       Provide only the selected training trials.
project BASIS.npz OUT.csv TRIAL_DIR...   One output row per trial and 50 ms bin.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[1]


def load_trial(path, expected_ids):
    meta = json.loads((path / "trial.json").read_text())
    if (meta["neuron_ids_sha256"] != expected_ids or meta["binMs"] != 50 or
            meta["shape"][1] != meta["N"] or meta["firstBinStartMs"] >= 0 or meta["firstBinStartMs"] % 50):
        raise ValueError(f"Incompatible neuron order or time axis in {path}")
    raw = gzip.decompress((path / "counts.u8.gz").read_bytes())
    return meta, csr_matrix(np.frombuffer(raw, np.uint8).reshape(meta["shape"]), dtype=np.float32)


def update(factors, products, gram):
    # Nonnegative coordinate descent, one component at a time.
    for j in range(len(gram)):
        step = (products[:, j] - factors @ gram[:, j]) / max(gram[j, j], 1e-12)
        factors[:, j] = np.maximum(0, factors[:, j] + step)


def encode(x, basis):
    products = x @ basis.T
    gram = basis @ basis.T
    scores = np.zeros_like(products)
    for _ in range(100):
        last = scores.copy()
        update(scores, products, gram)
        if np.linalg.norm(scores - last) <= 1e-5 * max(1., np.linalg.norm(scores)):
            break
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    fit = mode.add_parser("fit")
    fit.add_argument("out", type=Path)
    fit.add_argument("--rank", type=int, default=4)
    fit.add_argument("--exclude-mask", type=Path, action="append", default=[],
                     help="Exclude these body IDs when fitting a downstream-only basis; repeatable")
    fit.add_argument("--steps", type=int, default=150)
    project = mode.add_parser("project")
    project.add_argument("basis", type=Path)
    project.add_argument("out", type=Path)
    for sub in (fit, project):
        sub.add_argument("trials", nargs="+", type=Path)
    project.add_argument("--held-out", action="store_true", help="Require every projection seed to be absent from training")
    args = parser.parse_args()
    if len({p.resolve() for p in args.trials}) != len(args.trials):
        parser.error("Duplicate trial path")
    n = json.loads((ROOT / "site/public/data/meta.json").read_text())["N"]
    ids = np.fromfile(ROOT / "site/public/data/neurons.bin", "<i8", offset=8, count=n)
    digest = hashlib.sha256(ids.tobytes()).hexdigest()
    if args.mode == "fit":
        if args.rank < 1 or args.steps < 1:
            parser.error("rank and steps must be positive")
        # Sample a bounded discovery set before calling fit; project the full study by shard.
        records = [load_trial(p, digest) for p in args.trials]
        trials = [x[-m["firstBinStartMs"] // 50:] for m, x in records]
        training_seeds = sorted({m["seed"] for m, _ in records})
        exclude = {int(i) for path in args.exclude_mask for i in json.loads(path.read_text())["body_ids"]}
        keep = ~np.isin(ids, list(exclude))
        if np.count_nonzero(~keep) != len(exclude):
            raise ValueError("Unknown body ID in excluded mask")
        x = vstack(trials, format="csr")[:, keep]
        if args.rank > min(x.shape):
            parser.error("rank exceeds training matrix dimensions")
        rng = np.random.default_rng(701)
        basis = rng.random((args.rank, x.shape[1]), dtype=np.float32)
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        scores = np.ones((x.shape[0], args.rank), dtype=np.float32)
        for _ in range(args.steps):
            update(scores, x @ basis.T, basis @ basis.T)
            update(basis.T, x.T @ scores, scores.T @ scores)
            scale = np.linalg.norm(basis, axis=1)
            if np.any(scale == 0):
                raise ValueError("Empty NMF component; reduce rank or change training sample")
            basis /= scale[:, None]
            scores *= scale
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / "basis.npz", basis=basis, body_ids=ids[keep], training_seeds=training_seeds)
        (args.out / "fit.json").write_text(json.dumps({
            "rank": args.rank, "steps": args.steps, "rng_seed": 701, "training_trials": [str(p) for p in args.trials],
            "training_window": "onset through end of recording", "features": "spikes per neuron per 50 ms", "neuron_ids_sha256": digest,
        }, indent=2) + "\n")
        return
    with np.load(args.basis) as model:
        if args.held_out:
            seeds = {json.loads((p / "trial.json").read_text())["seed"] for p in args.trials}
            if "training_seeds" not in model or seeds.intersection(model["training_seeds"]):
                raise ValueError("Held-out projection needs a basis fitted on disjoint seeds")
        basis = model["basis"]
        keep = np.isin(ids, model["body_ids"])
        if not np.array_equal(model["body_ids"], ids[keep]):
            raise ValueError("Basis and recording use different neuron orders")
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "wiring", "lesion", "seed", "cue", "bin_end_ms", "relative_error"] +
                        [f"factor_{i+1}" for i in range(len(basis))])
        for path in args.trials:
            meta, x = load_trial(path, digest)
            x = x[:, keep]
            scores = encode(x, basis)
            for i, score in enumerate(scores):
                observed = x.getrow(i).toarray()[0]
                norm = np.linalg.norm(observed)
                error = np.linalg.norm(observed - score @ basis) / norm if norm else ""
                writer.writerow([path.name, meta["wiring"], meta.get("lesion", "intact"),
                                 meta["seed"], meta["cue"], meta["firstBinStartMs"] + (i+1)*50, error, *score])


if __name__ == "__main__":
    main()
