"""Landing-page data for every shuffle the site offers (site/index.html, page 1).

Rebuilds site/public/data/nulls/landing.json from the files already exported by scripts 04 and 09:
  pairs   union of the heaviest connections (pre, post) under each condition
  <cond>  synapse count of each listed pair under that condition (0 = pair absent after rewiring)
  weight_hist  synapses-per-connection histogram per weight condition
  stats   per condition: connections changed, synapses moved, typical change of neuron totals

usage: 10_export_landing.py [--top 4000]
"""
import argparse
import importlib.util
import json

import numpy as np

from mcns_nulls.graph import PROJECT, load_config
from mcns_nulls.surrogates import MIN_EFFECTIVE

DATA = PROJECT / "site/public/data"
OUT = DATA / "nulls"
_spec = importlib.util.spec_from_file_location("export04", PROJECT / "scripts/04_export_browser_nulls.py")
export04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export04)

# same order as the site's COND table (site/src/nulls/charts.js)
CONDITIONS = ["strength", "histogram", "global", "binary", "strength6", "motif", "typepair", "typemean",
              "variability", "rewire", "rewirerecip"]


def load(name, e):
    """(dst, weight) of one condition; topology conditions keep the native weights."""
    if (OUT / f"{name}.dst.u32").exists():
        return np.fromfile(OUT / f"{name}.dst.u32", np.uint32).astype(np.int64), None
    w = np.fromfile(OUT / f"{name}.u16", np.uint16).astype(np.int64)
    if len(w) != e:
        raise ValueError(f"{name}: {len(w)} != {e}")
    return None, w


def strength_change(src, dst, w, nd, nw, sign, n, lower):
    """Median relative change of each neuron's total output and input (per sign, neurons with >50
    synapses), counting only connections with >= lower synapses."""
    a_live, b_live = w >= lower, nw >= lower
    ks_a, ks_b = sign[src[a_live]], sign[src[b_live]]
    res = {}
    for key, (ia, ib) in {"out": (src, src), "in": (dst, nd)}.items():
        a = np.bincount(ia[a_live] * 4 + ks_a, w[a_live], n * 4)
        b = np.bincount(ib[b_live] * 4 + ks_b, nw[b_live], n * 4)
        m = a > 50
        res[key] = float(np.median(np.abs(a[m] - b[m]) / a[m]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=4000)
    args = ap.parse_args()

    cfg = load_config()
    meta, src, dst, w, nt, sc = export04.read_browser_graph()
    src, dst, w = src.astype(np.int64), dst.astype(np.int64), w.astype(np.int64)
    n, e = int(meta["N"]), len(w)
    sign_of = dict(cfg["sign_map"], unknown=cfg["missing_nt_sign"])
    sign_names = sorted(set(sign_of.values()))
    node_sign = np.array([sign_names.index(sign_of[x]) for x in meta["nts"]], np.int64)[nt]

    conds = {"native": (dst, w)}
    for c in CONDITIONS:
        nd, nw = load(c, e)
        conds[c] = (dst if nd is None else nd, w if nw is None else nw)

    # union of each condition's heaviest pairs
    keys = []
    for d_, w_ in conds.values():
        top = np.argpartition(w_, -args.top)[-args.top:]
        keys.append(src[top] * n + d_[top])
    pairs = np.unique(np.concatenate(keys))
    landing = {"src": (pairs // n).tolist(), "dst": (pairs % n).tolist(), "sign": node_sign[pairs // n].tolist(),
               "sign_names": sign_names, "conditions": ["native", *CONDITIONS], "weight_hist": {}, "stats": {}}
    total = float(w.sum())
    for c, (d_, w_) in conds.items():
        k = src * n + d_
        order = np.argsort(k)
        ks = k[order]
        pos = np.minimum(np.searchsorted(ks, pairs), e - 1)
        landing[c] = np.where(ks[pos] == pairs, w_[order][pos], 0).tolist()
        if c == "native":
            landing["weight_hist"][c] = np.bincount(np.minimum(w_, 200), minlength=201).tolist()
            continue
        if d_ is dst:
            landing["weight_hist"][c] = np.bincount(np.minimum(w_, 200), minlength=201).tolist()
            changed = w_ != w
            moved = float(np.abs(w_ - w).sum()) / 2 / total
        else:   # rewiring moves whole connections: count each moved connection's synapses once
            changed = d_ != dst
            moved = float(w[changed].sum()) / total
        landing["stats"][c] = {"changed_frac": float(changed.mean()), "moved_frac": moved,
                               "rewired": d_ is not dst,
                               "total_change": strength_change(src, dst, w, d_, w_, node_sign, n, MIN_EFFECTIVE)}
        print(c, json.dumps(landing["stats"][c]), flush=True)
    (OUT / "landing.json").write_text(json.dumps(landing, separators=(",", ":")))
    print("pairs", len(pairs))


if __name__ == "__main__":
    main()
