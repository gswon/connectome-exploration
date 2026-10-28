"""Sample nulls on the exact graph the fly-brain browser model simulates (MaleCNS, w >= 3).

Reads site/public/data/{graph_w3.bin, neurons.bin, meta.json} (CSR sorted by (pre, post)),
builds strata (source sign, superclass src, superclass dst), and writes per-edge Uint16 weight
files aligned with that CSR, so site/src/data.js can swap them in with ?weights=<name>:

  site/public/data/nulls/strength.u16    W-strength MCMC draw (lower bound 3 keeps the w>=3 graph valid)
  site/public/data/nulls/histogram.u16   W-histogram per-stratum shuffle
  site/public/data/nulls/summary.json    invariants, actual dose, trace, strength errors
  site/public/data/nulls/landing.json    heaviest edges (native vs nulls) for the landing page

usage: 04_export_browser_nulls.py [--sweeps 1 4 16 64] [--seed 7]
"""
import argparse
import json
import time

import numpy as np

from mcns_nulls.diagnostics import check_invariants, perturbation, strength_errors
from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.nulls import StrengthSampler, histogram_shuffle

DATA = PROJECT / "site/public/data"
LOWER = 3


def read_browser_graph():
    meta = json.loads((DATA / "meta.json").read_text())
    raw = np.fromfile(DATA / f"graph_w{meta['minWeight']}.bin", np.uint8)
    n, e = (int(x) for x in raw[:8].view(np.uint32))
    o = 8
    indptr = raw[o:o + 4 * (n + 1)].view(np.uint32).astype(np.int64)
    o += 4 * (n + 1)
    dst = raw[o:o + 4 * e].view(np.int32).copy()
    o += 4 * e
    w = raw[o:o + 2 * e].view(np.uint16).astype(np.int32)
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    nb = np.fromfile(DATA / "neurons.bin", np.uint8)
    o = 8 + n * 8 + n * 12 + n * 4 * 2 + n * 2   # header, bodyIds, soma, indeg, outdeg, cls
    nt, sc = nb[o:o + n], nb[o + n:o + 2 * n]
    return meta, src, dst, w, nt, sc.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", type=float, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--top", type=int, default=4000)
    args = ap.parse_args()

    cfg = load_config()
    meta, src, dst, w, nt, sc = read_browser_graph()
    sign_of = dict(cfg["sign_map"], unknown=cfg["missing_nt_sign"])
    sign_names = sorted(set(sign_of.values()))
    node_sign = np.array([sign_names.index(sign_of[name]) for name in meta["nts"]], np.int8)[nt]
    nb = len(meta["superclasses"])
    stratum_key = (node_sign[src].astype(np.int64) * nb + sc[src]) * nb + sc[dst]
    _, stratum = np.unique(stratum_key, return_inverse=True)
    stratum = stratum.astype(np.int32)
    stratum[src == dst] = -1

    t0 = time.time()
    sampler = StrengthSampler(src, dst, stratum, LOWER)
    trace, state, done = [], w.copy(), 0.0
    for i, sweeps in enumerate(args.sweeps):
        state, stats = sampler.run(state, int((sweeps - done) * len(w)), seed=args.seed * 100 + i)
        done = sweeps
        trace.append({"sweeps": sweeps, **stats, **perturbation(w, state)})
        print(json.dumps(trace[-1]), flush=True)
    hist = histogram_shuffle(w, stratum, np.random.default_rng(args.seed))
    if max(state.max(), hist.max()) > 65535:
        raise OverflowError("null weight exceeds Uint16")

    out = DATA / "nulls"
    out.mkdir(exist_ok=True)
    state.astype(np.uint16).tofile(out / "strength.u16")
    hist.astype(np.uint16).tofile(out / "histogram.u16")

    summary = {"source": "fly-brain public/data graph_w3.bin (MaleCNS v1.0, Traced, w>=3)",
               "edges": int(len(w)), "neurons": int(meta["N"]), "lower_bound": LOWER, "seed": args.seed,
               "strata": int(stratum.max() + 1), "sign_names": sign_names,
               "sign_map": sign_of, "seconds": round(time.time() - t0, 1)}
    for name, null in [("strength", state), ("histogram", hist)]:
        summary[name] = {**perturbation(w, null),
                         "invariants": check_invariants(src, dst, stratum, w, null, node_sign, sc, LOWER),
                         "strength_errors": strength_errors(src, dst, w, null, node_sign, sign_names).to_dict(orient="records")}
    summary["strength"]["trace"] = trace
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # landing page: union of heaviest edges under each condition
    pick = np.unique(np.concatenate([np.argpartition(x, -args.top)[-args.top:] for x in (w, state, hist)]))
    landing = {"src": src[pick].tolist(), "dst": dst[pick].tolist(), "sign": node_sign[src[pick]].tolist(),
               "native": w[pick].tolist(), "strength": state[pick].tolist(), "histogram": hist[pick].tolist(),
               "sign_names": sign_names,
               "weight_hist": {k: np.bincount(np.minimum(x, 200), minlength=201).tolist()
                               for k, x in [("native", w), ("strength", state), ("histogram", hist)]}}
    (out / "landing.json").write_text(json.dumps(landing, separators=(",", ":")))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("strength", "histogram")}), flush=True)
    for name in ("strength", "histogram"):
        print(name, json.dumps({k: v for k, v in summary[name].items() if k not in ("strength_errors", "trace")}))


if __name__ == "__main__":
    main()
