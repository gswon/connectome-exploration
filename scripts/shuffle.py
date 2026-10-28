"""Shuffle a network and write a detailed change report. One run = one directory.

usage:
  shuffle.py --net circuit:CX --kind strength --sweeps 64 --seed 1
  shuffle.py --net browser --kind strength --sweeps 64 --seed 7 --export-site   # also feeds the website
kinds: strength (W-strength MCMC), histogram (W-histogram), rewire (equal-weight target swaps)
--target (strength only): uniform | hypergeometric  (the declared stationary distribution)
writes results/shuffles/<net>_<kind>_<blocks>_s<seed>/: weights.npz, changed_edges.parquet,
       neurons.parquet, neurons_top500.csv, blocks.csv, summary.json, run.json
"""
import argparse
import json
import time

import numpy as np

from mcns_nulls.changes import change_report, format_summary, write_report
from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.networks import BROWSER_DATA, load_net
from mcns_nulls.nulls import make_null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="circuit:CX")
    ap.add_argument("--kind", default="strength", choices=["strength", "histogram", "rewire"])
    ap.add_argument("--blocks", default=None, help="none | superclass | family (default: family for circuits)")
    ap.add_argument("--sweeps", type=float, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--target", default="uniform", choices=["uniform", "hypergeometric"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--export-site", action="store_true", help="browser net only: write site/public/data/nulls/<kind>.u16")
    args = ap.parse_args()

    cfg = load_config()
    blocks = args.blocks or ("family" if args.net.startswith("circuit:") else "superclass")
    t0 = time.time()
    net = load_net(args.net, cfg)
    src, dst, w, stats = make_null(net, args.kind, blocks, args.sweeps, args.seed, args.target)
    rep = change_report(net, w, src, dst, block_scheme=blocks)
    tag = f"_{args.target}" if args.kind == "strength" and args.target != "uniform" else ""
    run_id = args.out or f"{args.net.replace(':', '-')}_{args.kind}{tag}_{blocks}_s{args.seed}"
    out = PROJECT / "results/shuffles" / run_id
    write_report(rep, out)
    np.savez_compressed(out / "weights.npz", src=src, dst=dst, weight=w, native_dst=net.dst, native_weight=net.weight,
                        bodyId=net.nodes.bodyId.to_numpy())
    run = {"net": args.net, "kind": args.kind, "target": args.target, "blocks": blocks, "sweeps": args.sweeps, "seed": args.seed,
           "lower_bound": net.lower_bound, "move_stats": stats, "seconds": round(time.time() - t0, 1)}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    if args.export_site:
        if args.net != "browser" or args.kind == "rewire":
            raise SystemExit("--export-site needs --net browser and a fixed-support kind")
        if w.max() > np.iinfo(np.uint16).max:
            raise SystemExit("null weight exceeds Uint16; cannot export")
        w.astype(np.uint16).tofile(BROWSER_DATA / "nulls" / f"{args.kind}.u16")
    print(format_summary(rep["summary"]))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
