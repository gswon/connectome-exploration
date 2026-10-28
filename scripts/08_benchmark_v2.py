"""Benchmark v2: native vs exchangeable nulls on the frozen CX core (config/benchmark_v2.json).

stages (resumable; every network writes results/benchmark/<run>/networks/<cond>_<draw>.json):
  --stage gate     controls (memoryless, zero core, 3 ESNs) + native -> gate.json (which tasks count)
  --stage nulls    Besag-Clifford strength/rewire nulls, histogram permutations, random reservoirs
  --summarize      Monte Carlo p-values, effects, equivalence, plots -> summary.json, *.png
"""
import argparse
import json
import time
import warnings

import numpy as np

from mcns_nulls import bench
from mcns_nulls.changes import change_report
from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.networks import load_net
from mcns_nulls.nulls import make_nulls

warnings.filterwarnings("ignore", message=".*encountered in matmul")   # spurious Accelerate flags; finite checks guard
CFG = json.loads((PROJECT / "config/benchmark_v2.json").read_text())
CLS = CFG["classification_tasks"]
TASKS = CLS + ["mc"]


def setup():
    net = load_net(CFG["network"], load_config())
    is_input = net.nodes.type.fillna("").str.startswith(CFG["input_type_prefix"]).to_numpy()
    pool = np.random.default_rng(CFG["input_seed"]).permutation(np.flatnonzero(is_input))
    k = CFG["inputs_per_channel"]
    in_idx = [pool[d * k:(d + 1) * k] for d in range(5)]
    readout_idx = np.flatnonzero(~is_input)
    W0 = bench.recurrent_matrix(net.n, net.src, net.dst, net.weight, net.node_sign, net.sign_names)
    return net, in_idx, readout_idx, W0, bench.spectral_radius(W0)


def make_task_data():
    s, n = CFG["trial_seed"], CFG["train_pool"] + CFG["test_trials"]
    data = {t: bench.make_trials(t, n, s + i) for i, t in enumerate(CLS)}
    m = CFG["mc"]
    u = np.random.default_rng(s + 99).random((m["sequences"], m["steps"])).astype(np.float32)
    obs = np.zeros((m["sequences"], m["steps"], 1), np.float32)
    obs[..., 0] = u
    data["mc"] = {"obs": obs, "u": u}
    return data


def score_features(F, tr, lam_grid):
    y, nc, ntr = tr["label"], tr["n_actions"], CFG["train_pool"]
    lam, cv = bench.cv_lambda(F[:ntr], y[:ntr], nc, lam_grid, CFG["cv_folds"])
    curve = bench.learning_curve(F[:ntr], y[:ntr], F[ntr:], y[ntr:], nc, CFG["grid"], CFG["readout_seeds"], lam)
    return {"score": float(curve.mean()), "final": float(curve[:, -1].mean()), "lambda": lam, "curve": curve.mean(0).tolist()}


def score_mc(states, data):
    m = CFG["mc"]
    mc, per_lag = bench.memory_capacity(states, data["mc"]["u"], m["washout"], m["train"], m["val"], m["max_lag"], CFG["ridge_lambdas"])
    return {"score": mc, "per_lag": per_lag}


def evaluate_core(W, rho_native, in_idx, readout_idx, data, dev, tasks=None):
    rho = bench.spectral_radius(W) if np.abs(W).sum() > 0 else 0.0
    out = {"rho_raw": rho}
    for regime in CFG["gain_regimes"]:
        gain = CFG["target_radius"] / (rho_native if regime == "common" else (rho or rho_native))
        per_seed = []
        for ns in CFG["noise_seeds"]:
            core = bench.Core(W, gain, in_idx, CFG["input_weight"], CFG, dev)
            res, act = {}, {}
            for t in CLS:
                if tasks is None or t in tasks:
                    F, act[t] = core.run(data[t], ns, readout_idx=readout_idx)
                    res[t] = score_features(F, data[t], CFG["ridge_lambdas"])
            if tasks is None or "mc" in tasks:
                res["mc"] = score_mc(core.trajectory(data["mc"]["obs"], ns, readout_idx), data)
            per_seed.append({"tasks": res, "activity": act})
        out[regime] = {"gain": gain, "rho_scaled": rho * gain,
                       "score": {t: float(np.mean([p["tasks"][t]["score"] for p in per_seed])) for t in per_seed[0]["tasks"]},
                       "per_noise_seed": per_seed}
    return out


def evaluate_memoryless(data):
    res = {}
    for t in CLS:
        tr = data[t]
        F = (tr["obs"] * tr["mask"][..., None]).sum(1) / tr["mask"].sum(1, keepdims=True)
        res[t] = score_features(F, tr, CFG["ridge_lambdas"])
    res["mc"] = score_mc(data["mc"]["obs"], data)
    scores = {t: res[t]["score"] for t in TASKS}
    return {regime: {"score": scores, "detail": res} for regime in CFG["gain_regimes"]}


def esn_matrix(n, seed):
    return np.random.default_rng(seed).normal(0, 1, (n, n)).astype(np.float32)


def run_stage(args):
    out = PROJECT / "results/benchmark" / args.run
    (out / "networks").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(CFG, indent=2) + "\n")
    net, in_idx, readout_idx, W0, rho0 = setup()
    data, dev = make_task_data(), bench.device()
    jobs, tasks = [], None
    if args.stage == "nulls":
        g = json.loads((out / "gate.json").read_text())
        tasks = [t for t in TASKS if g[t]["confirmatory"]]
        print("gated tasks:", tasks, flush=True)
        if not tasks:
            raise SystemExit("no task passed the control gate; nothing to compare")
    if args.stage == "gate":
        jobs = [("memoryless", 0, None), ("zero", 0, np.zeros_like(W0)), ("native", 0, W0)]
        jobs += [("esn", i, esn_matrix(net.n, 900 + i)) for i in range(CFG["baselines"]["esn"])]
    else:
        for kind, spec in CFG["nulls"].items():
            cache = out / f"nulls_{kind}.npz"
            if cache.exists():
                z = np.load(cache, allow_pickle=True)
                draws, meta = list(zip(z["src"], z["dst"], z["w"])), json.loads(str(z["meta"]))
            else:
                t0 = time.time()
                draws, meta = make_nulls(net, kind, CFG["blocks"], spec.get("sweeps_per_leg", 0), spec["draws"],
                                         CFG["null_seed"], spec.get("target", "uniform"))
                meta["seconds"] = round(time.time() - t0, 1)
                np.savez_compressed(cache, src=np.stack([d[0] for d in draws]), dst=np.stack([d[1] for d in draws]),
                                    w=np.stack([d[2] for d in draws]), meta=json.dumps(meta))
                print(f"generated {len(draws)} {kind} nulls in {meta['seconds']}s: {meta}", flush=True)
            for i, (s, d, w) in enumerate(draws):
                jobs.append((kind, i, (s, d, w, meta)))
        for i in range(CFG["baselines"]["reservoir"]):
            rng = np.random.default_rng(7000 + i)
            keys = rng.choice(net.n * net.n, size=int(len(net.weight) * 1.2), replace=False)
            keys = keys[keys // net.n != keys % net.n][:len(net.weight)]
            jobs.append(("reservoir", i, ((keys // net.n).astype(np.int32), (keys % net.n).astype(np.int32), rng.permutation(net.weight), None)))

    for cond, i, spec in jobs:
        path = out / "networks" / f"{cond}_{i}.json"
        if path.exists():
            continue
        t0 = time.time()
        rec = {"condition": cond, "draw": i}
        if cond == "memoryless":
            rec["regimes"] = evaluate_memoryless(data)
        else:
            if isinstance(spec, tuple):
                s, d, w, meta = spec
                W = bench.recurrent_matrix(net.n, s, d, w, net.node_sign, net.sign_names)
                if meta is not None:
                    summ = change_report(net, w, s, d, block_scheme=CFG["blocks"], top=3)["summary"]
                    rec["changes"] = {k: summ[k] for k in ["status_counts", "edges_changed_frac_of_native", "l1_rel",
                                                           "log_weight_corr_on_shared", "weight_hist_ks", "invariants"]}
                    rec["generation"] = meta
            else:
                W = spec
            rec["regimes"] = evaluate_core(W, rho0, in_idx, readout_idx, data, dev, tasks)
        rec["seconds"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(rec) + "\n")
        sc = {r: {t: round(v, 3) for t, v in rec["regimes"][r]["score"].items()} for r in CFG["gain_regimes"]}
        print(f"{cond}#{i} {rec['seconds']}s {sc}", flush=True)
    if args.stage == "gate":
        gate(out)


def load(out):
    return [json.loads(p.read_text()) for p in sorted((out / "networks").glob("*.json"))]


def gate(out):
    recs = load(out)
    get = lambda c: [r for r in recs if r["condition"] == c]
    g = {}
    for t in TASKS:
        margin = 1.0 if t == "mc" else 0.05
        ok = {}
        for regime in CFG["gain_regimes"]:
            esn = np.mean([r["regimes"][regime]["score"][t] for r in get("esn")])
            neg = max(get("memoryless")[0]["regimes"][regime]["score"][t], get("zero")[0]["regimes"][regime]["score"][t])
            ok[regime] = {"esn": esn, "best_negative_control": neg, "native": get("native")[0]["regimes"][regime]["score"][t],
                          "passes": bool(esn >= neg + margin)}
        g[t] = {"regimes": ok, "confirmatory": all(v["passes"] for v in ok.values())}
    (out / "gate.json").write_text(json.dumps(g, indent=2) + "\n")
    print(json.dumps({t: g[t]["confirmatory"] for t in g}), flush=True)
    return g


def summarize(args):
    out = PROJECT / "results/benchmark" / args.run
    recs, g = load(out), json.loads((out / "gate.json").read_text())
    native = next(r for r in recs if r["condition"] == "native")
    summary, pvals = {"gate": {t: g[t]["confirmatory"] for t in g}}, []
    for kind in list(CFG["nulls"]) + ["reservoir"]:
        rs = [r for r in recs if r["condition"] == kind]
        if not rs:
            continue
        summary[kind] = {}
        for regime in CFG["gain_regimes"]:
            for t in [t for t in TASKS if t in rs[0]["regimes"][regime]["score"]]:
                nul = np.array([r["regimes"][regime]["score"][t] for r in rs])
                nat = native["regimes"][regime]["score"][t]
                med = np.median(nul)
                p = (1 + int((np.abs(nul - med) >= abs(nat - med)).sum())) / (len(nul) + 1)
                margin = CFG["inference"]["equivalence_margin"]["mc" if t == "mc" else "classification_auc"]
                diff = nat - nul.mean()
                row = {"native": nat, "null_mean": float(nul.mean()), "null_lo": float(np.quantile(nul, 0.025)),
                       "null_hi": float(np.quantile(nul, 0.975)), "native_minus_null_mean": float(diff),
                       "native_rank_from_top": int((nul > nat).sum()) + 1, "B": len(nul), "p_two_sided": p,
                       "p_floor": 1 / (len(nul) + 1), "within_equivalence_margin": bool(abs(diff) < margin),
                       "gated": g[t]["confirmatory"]}
                summary[kind][f"{regime}/{t}"] = row
                if kind == "strength" and g[t]["confirmatory"]:
                    pvals.append((f"{regime}/{t}", p))
    order = sorted(pvals, key=lambda x: x[1])   # Holm across the primary family
    m, running = len(order), 0.0
    summary["primary_holm"] = {}
    for j, (name, p) in enumerate(order):
        running = max(running, min(1.0, (m - j) * p))
        summary["primary_holm"][name] = {"p": p, "p_holm": running}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = [k for k in list(CFG["nulls"]) + ["reservoir", "esn"] if any(r["condition"] == k for r in recs)]
    fig, axes = plt.subplots(len(CFG["gain_regimes"]), len(TASKS), figsize=(4.2 * len(TASKS), 3.6 * len(CFG["gain_regimes"])), squeeze=False)
    for a, regime in enumerate(CFG["gain_regimes"]):
        for b, t in enumerate(TASKS):
            ax = axes[a][b]
            for j, k in enumerate(kinds):
                v = [r["regimes"][regime]["score"][t] for r in recs if r["condition"] == k and t in r["regimes"][regime]["score"]]
                ax.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(v)), v, s=12, alpha=0.7)
            for name, c in [("native", "k"), ("memoryless", "0.6"), ("zero", "r")]:
                rr = [r for r in recs if r["condition"] == name]
                if rr:
                    ax.axhline(rr[0]["regimes"][regime]["score"][t], color=c, ls="-" if name == "native" else ":", label=name)
            ax.set_xticks(range(len(kinds)), kinds, rotation=30, fontsize=8)
            ax.set_title(f"{t} ({regime} gain){'' if g[t]['confirmatory'] else ' - not gated'}", fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "nulls_vs_native.png", dpi=120)
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cx-v2")
    ap.add_argument("--stage", choices=["gate", "nulls"], default="gate")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize(a) if a.summarize else run_stage(a)
