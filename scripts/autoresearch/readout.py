"""Task-sensitive readout (no new simulations): scene response profiles and scene decoding.

usage: .venv/bin/python scripts/autoresearch/readout.py experiments/E11_readout.json

Features: mean firing rate per cell type over the run (internal neurons only; types with >= 1 neuron).
For each contrast scene S vs the baseline scene (default) and each condition:
  delta        trial-averaged response profile: mean over eval seeds of rate(S, seed) - rate(base, seed),
               paired by seed (same seed -> same null draw and same noise seed in both scenes)
  profile_r    Pearson r of delta vs the reference delta (real wiring, ref seeds) over all types
  top_r        same over the fixed set of reference top responders (top 2% |reference delta|)
  gain         regression slope of delta on the reference delta over the top responders
  95% CIs by bootstrap over eval seeds (2000 resamples). Real wiring at the eval seeds is the ceiling.
Decoding (scenes = all scenes in the config):
  own_decode       leave-one-seed-out nearest-centroid accuracy of the condition's own runs, with the
                   200 most scene-discriminative types (F statistic) chosen inside each training fold
  transfer_decode  accuracy when the classifier is trained on real wiring at the ref seeds and applied
                   to the condition's runs (does the brain land in the real brain's scene clusters?)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_experiment import DATA, RES, RUNS, SITE, git_hash, regions  # noqa: E402
from mcns_nulls.ladder import load_site_graph  # noqa: E402


def type_features(G):
    internal = ~G["gated"]
    u, inv = np.unique(G["type_code"][internal], return_inverse=True)
    n = np.bincount(inv)
    return internal, inv, n, u


def load_rates(exp, name, internal, inv, n, secs):
    x = np.fromfile(RES / exp / "spikes" / f"{name}.spikes.u32", np.uint32).astype(float) / secs
    return np.bincount(inv, x[internal]) / n


def profile_scores(d, ref, top):
    r = np.corrcoef(d, ref)[0, 1]
    rt = np.corrcoef(d[top], ref[top])[0, 1]
    g = (d[top] * ref[top]).sum() / (ref[top] ** 2).sum()
    return r, rt, g


def fselect(X, y, k):
    cls = np.unique(y)
    mu = X.mean(0)
    between = sum((y == c).sum() * (X[y == c].mean(0) - mu) ** 2 for c in cls)
    within = sum(((X[y == c] - X[y == c].mean(0)) ** 2).sum(0) for c in cls) + 1e-9
    return np.argsort(-(between / within))[:k]


def nc_fit(X, y, k):
    f = fselect(X, y, k)
    Z = np.log1p(X[:, f])
    cent = {c: Z[y == c].mean(0) for c in np.unique(y)}
    sd = np.concatenate([Z[y == c] - cent[c] for c in cent]).std(0) + 1e-6
    return f, cent, sd


def nc_predict(model, X):
    f, cent, sd = model
    Z = np.log1p(X[:, f])
    cs = list(cent)
    d = np.array([(((Z - cent[c]) / sd) ** 2).sum(1) for c in cs])
    return np.array(cs)[d.argmin(0)]


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
    internal, inv, n, utypes = type_features(G)
    secs, base, scenes = cfg["secs"], cfg["baseline"], cfg["scenes"]
    ev, refs = cfg["seeds"], cfg["ref_seeds"]
    rng = np.random.default_rng(0)
    F = {sc: {c: np.array([load_rates(exp, f"{c}_s{s}", internal, inv, n, secs) for s in ev]) for c in cfg["conditions"]}
         for sc, exp in scenes.items()}
    Fref = {sc: np.array([load_rates(exp, f"ref_native_s{s}", internal, inv, n, secs) for s in refs]) for sc, exp in scenes.items()}
    # region groups of types (a type belongs to a region if any of its internal neurons does)
    R = regions(G)
    groups = {"all": np.ones(len(n), bool)}
    for gname, regs in cfg.get("type_groups", {}).items():
        m = np.zeros(G["n"], bool)
        for r in regs:
            m |= R[r]
        groups[gname] = np.bincount(inv, m[internal].astype(float), len(n)) > 0
    out = {"experiment": cfg["id"], "git": git_hash(), "contrasts": {}, "decoding": {}}
    rows = []
    md = [f"### {cfg['id']}: task-sensitive readout", "",
          f"Features: mean rate of {len(n)} cell types (internal neurons). Reference = real wiring at seeds {refs}; eval seeds {ev}; 95% bootstrap CIs over eval seeds.", ""]
    for sc in cfg["contrasts"]:
        dref = Fref[sc].mean(0) - Fref[base].mean(0)
        res = {}
        for gname, gm in groups.items():
            top = gm & (np.abs(dref) >= np.quantile(np.abs(dref[gm]), 1 - cfg.get("top_frac", 0.02)))
            for c in cfg["conditions"]:
                D = F[sc][c] - F[base][c]                       # paired by seed
                pt = profile_scores(D.mean(0)[gm], dref[gm], top[gm])
                bs = []
                for _ in range(cfg.get("n_boot", 2000)):
                    i = rng.integers(0, len(ev), len(ev))
                    bs.append(profile_scores(D[i].mean(0)[gm], dref[gm], top[gm]))
                bs = np.array(bs)
                ci = np.percentile(bs, [2.5, 97.5], axis=0)
                res[(gname, c)] = {"profile_r": pt[0], "top_r": pt[1], "gain": pt[2],
                                   "profile_r_ci": ci[:, 0].tolist(), "top_r_ci": ci[:, 1].tolist(), "gain_ci": ci[:, 2].tolist(),
                                   "n_types": int(gm.sum()), "n_top": int(top.sum())}
                rows.append({"experiment": cfg["id"], "condition": c, "seed": ev, "contrast": f"{sc}-{base}", "type_group": gname, **res[(gname, c)]})
        out["contrasts"][sc] = {f"{g}/{c}": v for (g, c), v in res.items()}
        md += [f"**{sc} − {base}** (response-profile correlation with real reference)", "",
               "| type group | condition | profile r [95% CI] | top-responder r [95% CI] | gain [95% CI] | types / top |", "|---|---|---|---|---|---|"]
        for (g, c), v in res.items():
            f = lambda k: f"{v[k]:.3f} [{v[k + '_ci'][0]:.3f}, {v[k + '_ci'][1]:.3f}]"
            md.append(f"| {g} | {c} | {f('profile_r')} | {f('top_r')} | {f('gain')} | {v['n_types']} / {v['n_top']} |")
        md.append("")
    # decoding
    scs = list(scenes)
    k = cfg.get("decode_features", 200)
    Xr = np.concatenate([Fref[s] for s in scs])
    yr = np.repeat(scs, len(refs))
    model_ref = nc_fit(Xr, yr, k)
    md += ["**Scene decoding** (chance = %.2f)" % (1 / len(scs)), "", "| condition | own LOO decode | transfer decode (trained on real refs) |", "|---|---|---|"]
    for c in cfg["conditions"]:
        X = np.concatenate([F[s][c] for s in scs])
        y = np.repeat(scs, len(ev))
        seed_of = np.tile(np.arange(len(ev)), len(scs))
        hits = []
        for i in range(len(ev)):
            tr, te = seed_of != i, seed_of == i
            hits += list(nc_predict(nc_fit(X[tr], y[tr], k), X[te]) == y[te])
        own = float(np.mean(hits))
        trans = float((nc_predict(model_ref, X) == y).mean())
        out["decoding"][c] = {"own": own, "transfer": trans, "n": int(len(y))}
        rows.append({"experiment": cfg["id"], "condition": c, "seed": ev, "decode_own": own, "decode_transfer": trans})
        md.append(f"| {c} | {own:.3f} | {trans:.3f} |")
    hits = []
    for i in range(len(refs)):                                   # real-ref self-decoding for reference
        tr = np.tile(np.arange(len(refs)), len(scs)) != i
        hits += list(nc_predict(nc_fit(Xr[tr], yr[tr], k), Xr[~tr]) == yr[~tr])
    md.append(f"| real (ref seeds, LOO) | {np.mean(hits):.3f} | — |")
    with RUNS.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r, git=out["git"], time=time.strftime("%Y-%m-%dT%H:%M:%S")), default=float) + "\n")
    od = RES / cfg["id"]
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (od / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
