"""Native-free convergence check for the W-strength sampler.

Four chains start from deliberately different valid weightings (native, two 'concentrated',
one 'spread'; all share every margin) and run the reversible sampler. At each checkpoint we
record statistics that never refer to native, then compute rank-normalised split R-hat on the
second half of every chain. Mixed means all R-hat < 1.01 and traces overlap; distance from native
is NOT a convergence measure. Writes results/mixing/<net>_<target>.json and .png.

usage: 07_mixing.py --net circuit:CX --target uniform --sweeps 256 --every 4
"""
import argparse
import json
import time

import numpy as np

from mcns_nulls.diagnostics import check_invariants, split_rhat, state_stats
from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.networks import load_net
from mcns_nulls.nulls import StrengthSampler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="circuit:CX")
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--target", default="uniform", choices=["uniform", "hypergeometric"])
    ap.add_argument("--sweeps", type=float, default=256)
    ap.add_argument("--every", type=float, default=4)
    ap.add_argument("--start-sweeps", type=float, default=20)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    net = load_net(args.net, load_config())
    blocks = args.blocks or ("family" if args.net.startswith("circuit:") else "superclass")
    stratum = net.strata(blocks)
    sampler = StrengthSampler(net.src, net.dst, stratum, net.lower_bound)
    E = len(net.weight)
    big = np.argsort(-np.bincount(stratum[stratum >= 0]))[:5]

    t0 = time.time()
    s0 = int(args.start_sweeps * E)
    conc1, _ = sampler.run(net.weight, s0, args.seed + 1, "concentrate")
    conc2, _ = sampler.run(net.weight, s0, args.seed + 2, "concentrate")
    flat, _ = sampler.run(net.weight, s0, args.seed + 3, "spread")
    starts = {"native": net.weight, "concentrated_a": conc1, "concentrated_b": conc2, "spread": flat}
    for name, w in starts.items():
        inv = check_invariants(net.src, net.dst, stratum, net.weight, w, net.node_sign, None, net.lower_bound)
        assert inv["lower_bound_ok"] and all(v == 0 for k, v in inv.items() if k.endswith("max_err")), name

    n_ck = int(round(args.sweeps / args.every))
    step = int(args.every * E)
    traces = {name: [state_stats(w, stratum, net.lower_bound, big)] for name, w in starts.items()}
    state = dict(starts)
    for c in range(n_ck):
        for i, name in enumerate(starts):
            state[name], _ = sampler.run(state[name], step, args.seed * 1000 + 10 * c + i, args.target)
            traces[name].append(state_stats(state[name], stratum, net.lower_bound, big))
        if (c + 1) % max(1, n_ck // 8) == 0:
            print(f"{(c + 1) * args.every:.0f} sweeps, {time.time() - t0:.0f}s", flush=True)

    keys = list(traces["native"][0])
    rhat_by_ck, first_ok = [], None
    for c in range(4, n_ck + 1):
        lo = (c + 1) // 2
        r = {k: split_rhat(np.array([[t[k] for t in traces[n][lo:c + 1]] for n in starts])) for k in keys}
        rhat_by_ck.append({"sweeps": c * args.every, **r})
        if first_ok is None and max(r.values()) < 1.01:
            first_ok = c * args.every
    final = rhat_by_ck[-1]
    report = {"net": args.net, "blocks": blocks, "target": args.target, "edges": E, "sweeps": args.sweeps,
              "every": args.every, "starts": list(starts), "tracked_strata": big.tolist(),
              "rhat_final": final, "max_rhat_final": max(v for k, v in final.items() if k != "sweeps"),
              "first_sweeps_all_rhat_below_1.01": first_ok, "rhat_trace": rhat_by_ck,
              "traces": {n: t for n, t in traces.items()}, "seconds": round(time.time() - t0, 1)}
    out = PROJECT / "results/mixing"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.net.replace(':', '-')}_{args.target}"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3))
    xs = np.arange(n_ck + 1) * args.every
    for ax, k in zip(axes, keys):
        for n in starts:
            ax.plot(xs, [t[k] for t in traces[n]], label=n)
        ax.set_title(k, fontsize=8); ax.set_xlabel("sweeps")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{args.net} {args.target}: final max R-hat {report['max_rhat_final']:.3f}")
    fig.tight_layout(); fig.savefig(out / f"{stem}.png", dpi=120)
    print(json.dumps({k: report[k] for k in ["max_rhat_final", "first_sweeps_all_rhat_below_1.01", "seconds"]}))


if __name__ == "__main__":
    main()
