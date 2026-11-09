"""Autoresearch analysis: stimulus-evoked response similarity (no new simulations).

usage: .venv/bin/python scripts/autoresearch/evoked.py experiments/E08_evoked_threat.json

For each condition and seed: delta_i = spikes_i(stimulus scene) - spikes_i(control scene), from paired
runs with the same wiring, seed and start pose (the scenes differ only after stimulus onset).
Reference delta = native, averaged over ref seeds. Per region:
  evoked_r      Pearson r of delta (this seed) vs reference delta over the region's neurons
  evoked_r_top  same, restricted to the region's top-decile |reference delta| responders
  sign_acc      among reference responders (|ref delta| >= resp_min), fraction whose delta has the same sign
  gain          regression slope of delta on reference delta (1 = native-sized response)
Native at the evaluation seeds is the noise ceiling.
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


def load(exp, name):
    return np.fromfile(RES / exp / "spikes" / f"{name}.spikes.u32", np.uint32).astype(np.float64)


def scores(d, ref, m, resp_min):
    x, y = d[m], ref[m]
    r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    top = np.abs(y) >= np.quantile(np.abs(y), 0.9)
    rt = float(np.corrcoef(x[top], y[top])[0, 1]) if top.sum() > 2 and x[top].std() > 0 and y[top].std() > 0 else float("nan")
    resp = np.abs(y) >= resp_min
    sa = float((np.sign(x[resp]) == np.sign(y[resp])).mean()) if resp.any() else float("nan")
    gain = float((x * y).sum() / (y * y).sum()) if (y * y).sum() > 0 else float("nan")
    return {"evoked_r": r, "evoked_r_top": rt, "sign_acc": sa, "gain": gain, "n_resp": int(resp.sum())}


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
    R = regions(G)
    regs = cfg["report_regions"]
    stim, ctrl = cfg["stimulus_experiment"], cfg["control_experiment"]
    ref = np.mean([load(stim, f"ref_native_s{s}") - load(ctrl, f"ref_native_s{s}") for s in cfg["ref_seeds"]], 0)
    out = {"experiment": cfg["id"], "git": git_hash(), "ref_seeds": cfg["ref_seeds"], "conditions": {},
           "reference": {r: {"n": int(R[r].sum()), "n_resp": int((np.abs(ref[R[r]]) >= cfg["resp_min"]).sum()),
                             "mean_abs_delta": float(np.abs(ref[R[r]]).mean())} for r in regs}}
    rows = []
    for cond in cfg["conditions"]:
        per = []
        for s in cfg["seeds"]:
            d = load(stim, f"{cond}_s{s}") - load(ctrl, f"{cond}_s{s}")
            m = {r: scores(d, ref, R[r], cfg["resp_min"]) for r in regs}
            per.append(m)
            rows.append({"experiment": cfg["id"], "condition": cond, "cond_spec": {"evoked": [stim, ctrl], "condition": cond},
                         "seed": s, "scenario": f"{stim}-{ctrl}", "secs": None, "config_hash": None, "git": out["git"],
                         "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "regions": m})
        out["conditions"][cond] = {r: {k: {"mean": float(np.nanmean([p[r][k] for p in per])), "sd": float(np.nanstd([p[r][k] for p in per], ddof=1))}
                                       for k in per[0][r]} for r in regs}
    with RUNS.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    od = RES / cfg["id"]
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=1))
    L = [f"### {cfg['id']}: evoked response (stimulus − control) vs native reference, mean ± sd over seeds {cfg['seeds']}", "",
         "Reference responders (|Δ| ≥ %d spikes): " % cfg["resp_min"] + ", ".join(f"{r} {out['reference'][r]['n_resp']}/{out['reference'][r]['n']}" for r in regs), ""]
    for key in ["evoked_r", "evoked_r_top", "sign_acc", "gain"]:
        L += [f"**{key}**", "", "| condition | " + " | ".join(regs) + " |", "|---" * (len(regs) + 1) + "|"]
        for cond, m in out["conditions"].items():
            L.append(f"| {cond} | " + " | ".join(f"{m[r][key]['mean']:.3f} ± {m[r][key]['sd']:.3f}" for r in regs) + " |")
        L.append("")
    (od / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
