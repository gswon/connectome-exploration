"""Autoresearch re-analysis: score saved spike vectors at the cell-type level (no new simulations).

usage: .venv/bin/python scripts/autoresearch/rescore_types.py experiments/E03_type_level.json

Neuron-level activation accuracy penalises any null that retargets edges even when it keeps each
cell type's response, because *which* neurons of a type fire then changes. This splits the error:

  type_acc   1 - sum_t n_t |f_t - f_t_ref| / sum_t n_t over the region's cell types, where f_t is the
             fraction of type t active. It is the best neuron-level accuracy reachable given the
             per-type active fractions (an upper bound on `acc`), so
  identity   = type_acc - acc is the part of the error due only to *which* neurons within each type fire.
  frac_err   |fraction active - reference| for the whole region (coarsest, identity-free).
  type_corr  Pearson r of per-type fraction active vs reference (types with >= min_type_size neurons).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from mcns_nulls.ladder import load_site_graph  # noqa: E402
from run_experiment import DATA, RES, RUNS, SITE, git_hash, regions  # noqa: E402


def type_scores(act, ref_act, tcode, mask, min_size):
    t = tcode[mask]
    _, inv = np.unique(t, return_inverse=True)
    n = np.bincount(inv)
    f = np.bincount(inv, act[mask]) / n
    fr = np.bincount(inv, ref_act[mask]) / n
    type_acc = 1 - (n * np.abs(f - fr)).sum() / n.sum()
    big = n >= min_size
    corr = float(np.corrcoef(f[big], fr[big])[0, 1]) if big.sum() > 2 and f[big].std() > 0 and fr[big].std() > 0 else float("nan")
    acc = float((act[mask] == ref_act[mask]).mean())
    return {"acc": acc, "type_acc": float(type_acc), "identity": float(type_acc - acc),
            "frac_err": float(abs(act[mask].mean() - ref_act[mask].mean())), "type_corr": corr}


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
    R = regions(G)
    regs = cfg["report_regions"]
    rows = [json.loads(l) for l in RUNS.read_text().splitlines()]
    out = {"experiment": cfg["id"], "git": git_hash(), "sources": {}}
    log = []
    for src in cfg["sources"]:
        exp = src["experiment"]
        sdir = RES / exp / "spikes"
        ref = np.array([np.fromfile(sdir / f"ref_native_s{s}.spikes.u32", np.uint32) for s in src["ref_seeds"]])
        ref_act = (ref >= cfg["active_min_spikes"]).sum(0) * 2 > len(ref)
        res = {}
        for cond in src["conditions"]:
            per = []
            for seed in src["seeds"]:
                sp = np.fromfile(sdir / f"{cond}_s{seed}.spikes.u32", np.uint32)
                act = sp >= cfg["active_min_spikes"]
                m = {r: type_scores(act, ref_act, G["type_code"], R[r], cfg["min_type_size"]) for r in regs}
                per.append(m)
                log.append({"experiment": cfg["id"], "condition": f"{exp}/{cond}", "cond_spec": {"rescore_of": exp, "condition": cond},
                            "seed": seed, "scenario": None, "secs": None, "config_hash": None, "git": out["git"],
                            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "regions": m})
            res[cond] = {r: {k: {"mean": float(np.nanmean([p[r][k] for p in per])), "sd": float(np.nanstd([p[r][k] for p in per], ddof=1))}
                             for k in per[0][r]} for r in regs}
        out["sources"][exp] = res
    with RUNS.open("a") as fh:
        for r in log:
            fh.write(json.dumps(r) + "\n")
    od = RES / cfg["id"]
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=1))
    L = [f"### {cfg['id']}: neuron-level vs type-level activation accuracy (mean ± sd over seeds)", ""]
    for key, title in [("acc", "neuron-level accuracy"), ("type_acc", "type-level accuracy (upper bound on neuron-level)"),
                       ("identity", "identity loss = type_acc - acc"), ("frac_err", "|fraction active - reference|"),
                       ("type_corr", "per-type fraction-active correlation with reference")]:
        L += [f"**{title}**", "", "| condition | " + " | ".join(regs) + " |", "|---" * (len(regs) + 1) + "|"]
        for exp, res in out["sources"].items():
            for cond, m in res.items():
                L.append(f"| {exp.split('_')[0]}/{cond} | " + " | ".join(f"{m[r][key]['mean']:.3f} ± {m[r][key]['sd']:.3f}" for r in regs) + " |")
        L.append("")
    (od / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
