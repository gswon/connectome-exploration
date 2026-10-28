"""Native vs shuffled frozen-core benchmark (NeuroGym DMS / PDM / context DM).

usage:
  06_benchmark.py --validate                 # native + baselines only: stability, responsiveness, sanity
  06_benchmark.py --draws 10                 # pilot: native + 10 draws of each null + reservoir
  06_benchmark.py --summarize                # tables + plots from saved per-network results
Results: results/benchmark/<run>/networks/<condition>_<draw>.json (resumable), summary.json, *.png
"""
import argparse
import json
import time

import numpy as np

from mcns_nulls import bench
from mcns_nulls.changes import change_report
from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.networks import load_net
from mcns_nulls.nulls import make_null

CFG = json.loads((PROJECT / "config/benchmark.json").read_text())


def setup(cfg):
    net = load_net(cfg["network"], load_config())
    is_input = net.nodes.type.fillna("").str.startswith(cfg["input_type_prefix"]).to_numpy()
    pool = np.flatnonzero(is_input)
    rng = np.random.default_rng(cfg["input_seed"])
    pool = rng.permutation(pool)
    k = cfg["inputs_per_channel"]
    in_idx = [pool[d * k:(d + 1) * k] for d in range(5)]          # up to 5 observation channels
    readout_idx = np.flatnonzero(~is_input)
    W0 = bench.recurrent_matrix(net.n, net.src, net.dst, net.weight, net.node_sign, net.sign_names)
    gain = cfg["native_spectral_radius"] / bench.spectral_radius(W0)
    return net, in_idx, readout_idx, W0, gain


def trial_sets(cfg):
    s, out = cfg["trial_seed"], {}
    n_main = cfg["train_pool"] + cfg["test_trials"]
    for i, t in enumerate(cfg["tasks"]):
        out[t] = bench.make_trials(t, n_main, s + i)
    n_sw = cfg["sweep_train"] + cfg["sweep_test"]
    for j, d in enumerate(cfg["dms_delays"]):
        out[f"dms@delay{d}"] = bench.make_trials("dms", n_sw, s + 100 + j, timing={"delay": d})
    for j, sg in enumerate(cfg["pdm_sigmas"]):
        out[f"pdm@sigma{sg}"] = bench.make_trials("pdm", n_sw, s + 200 + j, sigma=sg)
    return out


def evaluate(features_fn, trials, cfg):
    res = {}
    for name, tr in trials.items():
        F, stats = features_fn(tr)
        y, nc = tr["label"], tr["n_actions"]
        if "@" not in name:
            ntr = cfg["train_pool"]
            curve = bench.learning_curve(F[:ntr], y[:ntr], F[ntr:], y[ntr:], nc, cfg["grid"], cfg["readout_seeds"], cfg["ridge_lambda"])
            res[name] = bench.summarize_curve(curve, cfg["grid"], cfg["criterion"]) | stats
        else:
            ntr = cfg["sweep_train"]
            accs = [float((bench.ridge_fit_predict(F[np.random.default_rng(s).permutation(ntr)], y[:ntr][np.random.default_rng(s).permutation(ntr)],
                                                   F[ntr:], nc, cfg["ridge_lambda"]) == y[ntr:]).mean()) for s in cfg["readout_seeds"]]
            res[name] = {"acc": float(np.mean(accs)), "acc_per_seed": accs} | stats
    return res


def network_for(cond, draw, net, cfg):
    spec = cfg["conditions"][cond]
    seed = cfg["null_seed_base"] + draw
    if cond == "native":
        return net.src, net.dst, net.weight, None
    if spec["kind"] == "reservoir":   # random sparse core: same n, edge count, weight multiset, neuron signs
        rng = np.random.default_rng(seed)
        keys = rng.choice(net.n * net.n, size=int(len(net.weight) * 1.2), replace=False)
        keys = keys[keys // net.n != keys % net.n][:len(net.weight)]
        return (keys // net.n).astype(np.int32), (keys % net.n).astype(np.int32), rng.permutation(net.weight), None
    src, dst, w, stats = make_null(net, spec["kind"], cfg["blocks"], spec.get("sweeps", 0), seed)
    s = change_report(net, w, src, dst, block_scheme=cfg["blocks"], top=5)["summary"]
    keep = ["status_counts", "edges_changed_frac_of_native", "l1_rel", "log_weight_corr_on_shared", "weight_hist_ks", "invariants"]
    return src, dst, w, {k: s[k] for k in keep} | {"move_stats": stats}


def run(args):
    cfg = CFG
    out = PROJECT / "results/benchmark" / args.run
    (out / "networks").mkdir(parents=True, exist_ok=True)
    net, in_idx, readout_idx, W0, gain = setup(cfg)
    dev = bench.device()
    trials = trial_sets(cfg)
    meta = {"config": cfg, "gain": gain, "rho_native_raw": cfg["native_spectral_radius"] / gain, "n": net.n,
            "edges": len(net.weight), "inputs": int(sum(len(i) for i in in_idx)), "readout": len(readout_idx), "device": str(dev)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    jobs = [("memoryless", 0), ("native", 0)]
    if not args.validate:
        jobs += [(c, d) for d in range(args.draws) for c in cfg["conditions"] if c != "native"]
    for cond, draw in jobs:
        path = out / "networks" / f"{cond}_{draw}.json"
        if path.exists():
            continue
        t0 = time.time()
        if cond == "memoryless":   # current input only: mean observation during the decision period
            fn = lambda tr: ((tr["obs"] * tr["mask"][..., None]).sum(1) / tr["mask"].sum(1, keepdims=True), {})
            rec = {"condition": cond, "draw": draw}
        else:
            src, dst, w, changes = network_for(cond, draw, net, cfg)
            W = bench.recurrent_matrix(net.n, src, dst, w, net.node_sign, net.sign_names)
            core = bench.Core(W, gain, in_idx, cfg["input_weight"], cfg, dev)
            fn = lambda tr: core.run(tr, cfg["noise_seed"], readout_idx=readout_idx)
            rec = {"condition": cond, "draw": draw, "rho_scaled": bench.spectral_radius(W) * gain, "changes": changes}
        rec["results"] = evaluate(fn, trials, cfg)
        rec["seconds"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(rec, indent=1) + "\n")
        r = rec["results"]
        print(f"{cond}#{draw} {rec['seconds']}s rho={rec.get('rho_scaled', float('nan')):.2f} "
              + " ".join(f"{t}: auc {r[t]['auc_log2']:.3f} final {r[t]['final']:.3f}" for t in cfg["tasks"])
              + f" | dms delays {[round(r[f'dms@delay{d}']['acc'], 2) for d in cfg['dms_delays']]}"
              + (f" | sat {r['dms'].get('frac_saturated', 0):.3f} rate {r['dms'].get('mean_rate', 0):.3f}" if cond != "memoryless" else ""), flush=True)


def summarize(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = PROJECT / "results/benchmark" / args.run
    recs = [json.loads(p.read_text()) for p in sorted((out / "networks").glob("*.json"))]
    cfg = CFG
    conds = [c for c in ["memoryless", "native", "strength", "histogram", "rewire", "reservoir"] if any(r["condition"] == c for r in recs)]
    table = {}
    for c in conds:
        rs = [r for r in recs if r["condition"] == c]
        row = {"networks": len(rs)}
        for t in cfg["tasks"]:
            auc = np.array([r["results"][t]["auc_log2"] for r in rs])
            fin = np.array([r["results"][t]["final"] for r in rs])
            ttc = [h for r in rs for h in r["results"][t]["trials_to_criterion"]]
            row[t] = {"auc_mean": float(auc.mean()), "auc_sd_across_networks": float(auc.std(ddof=1)) if len(auc) > 1 else None,
                      "final_mean": float(fin.mean()), "final_min": float(fin.min()), "final_max": float(fin.max()),
                      "criterion_runs_reached": f"{sum(h is not None for h in ttc)}/{len(ttc)}",
                      "median_trials_to_criterion_reached": float(np.median([h for h in ttc if h is not None])) if any(h is not None for h in ttc) else None}
        row["dms_delay_acc"] = {d: float(np.mean([r["results"][f"dms@delay{d}"]["acc"] for r in rs])) for d in cfg["dms_delays"]}
        row["pdm_sigma_acc"] = {s: float(np.mean([r["results"][f"pdm@sigma{s}"]["acc"] for r in rs])) for s in cfg["pdm_sigmas"]}
        table[c] = row
    native = next((r for r in recs if r["condition"] == "native"), None)
    if native:   # paired difference vs native per null network (graph is the replication unit)
        for c in conds:
            if c in ("native", "memoryless"):
                continue
            rs = [r for r in recs if r["condition"] == c]
            for t in cfg["tasks"]:
                d = np.array([r["results"][t]["auc_log2"] - native["results"][t]["auc_log2"] for r in rs])
                p = (1 + int((d >= 0).sum())) / (len(d) + 1)   # share of nulls at least as good as native
                table[c][t]["auc_minus_native"] = {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max()),
                                                   "monte_carlo_p_native_better": p}
    (out / "summary.json").write_text(json.dumps(table, indent=2) + "\n")

    colors = {"memoryless": "#888", "native": "#111", "strength": "#e69500", "histogram": "#9b59b6", "rewire": "#2a9d8f", "reservoir": "#c0392b"}
    fig, axes = plt.subplots(1, len(cfg["tasks"]) + 1, figsize=(5 * (len(cfg["tasks"]) + 1), 4))
    for ax, t in zip(axes, cfg["tasks"]):
        for c in conds:
            for i, r in enumerate([r for r in recs if r["condition"] == c]):
                ax.plot(cfg["grid"], r["results"][t]["curve_mean"], color=colors[c], alpha=1 if c in ("native", "memoryless") else 0.35,
                        lw=2 if c == "native" else 1, label=c if i == 0 else None)
        ax.set_xscale("log", base=2); ax.set_title(f"{t}: held-out accuracy vs training trials"); ax.set_xlabel("training trials")
        ax.axhline(cfg["criterion"], ls=":", color="k", lw=0.8)
    ax = axes[-1]
    for c in conds:
        for i, r in enumerate([r for r in recs if r["condition"] == c]):
            ax.plot(cfg["dms_delays"], [r["results"][f"dms@delay{d}"]["acc"] for d in cfg["dms_delays"]], "o-", color=colors[c],
                    alpha=1 if c in ("native", "memoryless") else 0.35, label=c if i == 0 else None)
    ax.set_xscale("log"); ax.set_title("DMS accuracy vs delay (ms)"); ax.set_xlabel("delay (ms)")
    axes[0].legend(fontsize=8); axes[0].set_ylabel("accuracy")
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=130)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cx-pilot")
    ap.add_argument("--draws", type=int, default=CFG["n_null_draws"])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize(a) if a.summarize else run(a)
