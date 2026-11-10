"""Autoresearch runner: one experiment config -> nulls -> closed-loop sims -> per-region metrics.

usage: .venv/bin/python scripts/autoresearch/run_experiment.py experiments/<id>.json [--force]

Every (condition, seed) run is appended to results/autoresearch/runs.jsonl with the config, seed,
metrics, git hash and timings, and skipped on re-invocation if already logged with the same config
hash (resumable). Reference: native wiring at `ref_seeds`; a neuron's reference state is "active"
when it fires >= active_min_spikes in a majority of reference runs. Per region we score every run
against that reference:
  acc       activation accuracy: fraction of the region's neurons whose active/inactive state matches
  bal_acc   balanced accuracy (mean of hit rate on reference-active and on reference-silent neurons)
  frac      fraction active;  rate_corr  Pearson r of log(1+rate) vs the reference mean rate
Native wiring at the evaluation seeds gives the noise ceiling for each metric.
Writes results/autoresearch/<id>/summary.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mcns_nulls.ladder import invariants, ladder_null, load_site_graph, strength_matched_shuffle  # noqa: E402

SITE = ROOT / "site"
DATA = SITE / "public/data"
RES = ROOT / "results/autoresearch"
RUNS = RES / "runs.jsonl"


def git_hash():
    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "site/src"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return h + ("-dirty" if dirty else "")


def regions(G):
    m = G["meta"]
    C = np.asarray(m["classes"])[G["cls"]]
    S = np.asarray(m["superclasses"])[G["sc"]]
    R = {
        "motor": np.isin(S, ["cb_motor", "vnc_motor"]),
        "MB": np.isin(C, ["Kenyon_Cell", "MBON", "DAN"]),
        "KC": C == "Kenyon_Cell", "MBON": C == "MBON", "DAN": C == "DAN",
        "ALPN": C == "ALPN", "DN": S == "descending_neuron", "CX": C == "CX",
        "VPN": S == "visual_projection", "ol_intrinsic": S == "ol_intrinsic",
        "cb_intrinsic": S == "cb_intrinsic", "vnc_intrinsic": S == "vnc_intrinsic",
    }
    R["all_internal"] = ~G["gated"]
    R["MB_R"] = sub_mask(G, "MB_R")
    R["walk_T1R"] = sub_mask(G, "walk_T1R")
    R["KC_R"] = R["KC"] & R["MB_R"]
    R["MBON_R"] = R["MBON"] & R["MB_R"]
    return R


# ---------------------------------------------------------------- conditions
def build_condition(G, cond, seed, out: Path):
    """Write the condition's override files into `out`; return (dir or None, invariants dict)."""
    kind = cond["kind"]
    if kind == "native":
        return None, {}
    out.mkdir(parents=True, exist_ok=True)
    if kind == "file":      # an existing shipped null (fixed draw; seed only changes the sim noise)
        src = DATA / "nulls" / cond["file"]
        name = "indices.u32" if cond["file"].endswith(".dst.u32") else "weights.u16"
        (out / name).symlink_to(src)
        if name == "weights.u16":
            w = np.fromfile(src, np.uint16)
            inv = invariants(G, G["dst"], w)
        else:
            inv = invariants(G, np.fromfile(src, np.uint32).astype(np.int64), G["w"])
        return out, inv
    nseed = seed + cond.get("null_seed_offset", 0)
    if kind == "strength_matched":
        w, gain = strength_matched_shuffle(G, nseed)
        w.astype(np.uint16).tofile(out / "weights.u16")
        gain.astype(np.float32).tofile(out / "edgegain.f32")
        return out, invariants(G, G["dst"], w, gain)
    if kind == "ladder":
        dst, w, st = ladder_null(G, cond["level"], cond.get("sweeps", 4), nseed, cond.get("dist_bins", 16))
        dst.astype(np.uint32).tofile(out / "indices.u32")
        w.astype(np.uint16).tofile(out / "weights.u16")
        inv = invariants(G, dst, w)
        inv["chain"] = st
        return out, inv
    if kind == "subcircuit":
        return build_subcircuit(G, cond, nseed, out)
    raise ValueError(kind)


def cached_build(G, cond, seed, out, shared):
    """build_condition, optionally through a cache shared across experiments (same null graph for every
    scene of a multi-scene readout): results/autoresearch/cache/shared/<spec hash>_s<seed>/."""
    if not shared:
        return build_condition(G, cond, seed, out)
    spec = {k: v for k, v in cond.items() if k not in ("note", "name")}
    h = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    d = RES / "cache" / "shared" / f"{h}_s{seed}"
    if (d / "invariants.json").exists():
        return (d if any(d.glob("*.u*")) or any(d.glob("*.f32")) else None), json.loads((d / "invariants.json").read_text())
    cdir, inv = build_condition(G, cond, seed, d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "invariants.json").write_text(json.dumps(inv, default=float))
    return cdir, inv


_MASKS = {}


def sub_mask(G, name):
    from mcns_nulls.subcircuit import subcircuit_mask
    if name not in _MASKS:
        _MASKS[name] = subcircuit_mask(G, name, DATA, ROOT / "data/raw/body-annotations.feather")
    return _MASKS[name]


def build_subcircuit(G, cond, seed, out: Path):
    """Subcircuit null embedded in the full brain, S_in re-matched (see src/mcns_nulls/subnulls.py)."""
    from mcns_nulls import subnulls
    from mcns_nulls.subcircuit import embed, write_condition
    m = sub_mask(G, cond["sub"])
    meth = cond["method"]
    if meth in ("swap", "n7"):
        (s, d, w), info = subnulls.swap_or_n7(G, m, seed, meth == "n7", cond["steps"], cond["batch"],
                                              **cond.get("n7", {}))
        info.pop("trajectory", None)
    elif meth == "maxent":
        D, lam = None, cond.get("lam")
        if cond["model"] == "BDDCM":
            idx = np.flatnonzero(m)
            P = G["soma"][idx]
            D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
        (s, d, w), info = subnulls.maxent_sample(G, m, seed, cond["model"], D, lam)
    elif meth == "lowrank":
        (s, d, w), info = subnulls.lowrank_residual(G, m, seed, cond["r"])
    else:
        raise ValueError(meth)
    emb = embed(G, m, s, d, w, match_sin=cond.get("match_sin", True))
    write_condition(out, emb)
    info["sin_unmatched_frac"] = emb["sin_unmatched_frac"]
    info["edgegain_pct"] = np.percentile(emb["edgegain"][emb["edgegain"] != 1], [5, 50, 95]).tolist() if (emb["edgegain"] != 1).any() else [1, 1, 1]
    return out, info


def simulate(prefix: Path, scenario, seed, secs, cond_dir):
    cmd = ["node", "scripts/autoresearch/sim.mjs", str(prefix), scenario, str(seed), str(secs)]
    if cond_dir is not None:
        cmd.append(str(cond_dir))
    r = subprocess.run(cmd, cwd=SITE, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    spikes = np.fromfile(f"{prefix}.spikes.u32", np.uint32)
    info = json.loads(Path(f"{prefix}.json").read_text())
    return spikes, info


# ---------------------------------------------------------------- metrics
def behaviour(info):
    tl = info["timeline"]
    xy = np.array([[t[2], t[3]] for t in tl])
    labels = [t[1] for t in tl]
    path = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0
    fr = {k: labels.count(k) / len(labels) for k in sorted(set(labels))}
    return {"path_len": path, "final_xy": xy[-1].tolist(), "label_frac": fr,
            "mean_active_per_window": float(np.mean([t[5] for t in tl]))}


def region_metrics(spikes, ref_active, ref_lograte, R, thr, secs):
    act = spikes >= thr
    lr = np.log1p(spikes / secs)
    out = {}
    for name, m in R.items():
        a, r = act[m], ref_active[m]
        pos, neg = r.sum(), (~r).sum()
        tpr = (a & r).sum() / pos if pos else np.nan
        tnr = (~a & ~r).sum() / neg if neg else np.nan
        x, y = lr[m], ref_lograte[m]
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        out[name] = {"acc": float((a == r).mean()), "bal_acc": float(np.nanmean([tpr, tnr])),
                     "frac": float(a.mean()), "rate": float((spikes[m] / secs).mean()), "rate_corr": corr}
    return out


def logged(cfg):
    """Runs already in the log for this experiment with the same condition spec, task and length
    (matched per condition, so editing one condition of a config only reruns that condition)."""
    specs = {c["name"]: c for c in cfg["conditions"]}
    done = {}
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            r = json.loads(line)
            if (r["experiment"] == cfg["id"] and specs.get(r["condition"]) == r["cond_spec"]
                    and r["scenario"] == cfg["scenario"] and r["secs"] == cfg["secs"]):
                done[(r["condition"], r["seed"])] = r
    return done


class Reuse:
    """Spike vectors from earlier experiments (cfg["reuse_from"]) with the same scene, length, seed and
    condition spec (ignoring "note") are linked instead of re-simulated; the sim is deterministic."""

    def __init__(self, cfg):
        self.cfg, self.rows = cfg, []
        src = set(cfg.get("reuse_from", []))
        if src and RUNS.exists():
            self.rows = [r for r in map(json.loads, RUNS.read_text().splitlines())
                         if r.get("experiment") in src and r.get("scenario") == cfg["scenario"] and r.get("secs") == cfg["secs"]]

    @staticmethod
    def _spec(c):
        return {k: v for k, v in (c or {}).items() if k != "note"}

    def link_run(self, cond, seed, prefix):
        for r in self.rows:
            f = RES / r["experiment"] / "spikes" / f"{r['condition']}_s{seed}.spikes.u32"
            if r["seed"] == seed and self._spec(r.get("cond_spec")) == self._spec(cond) and f.exists():
                Path(f"{prefix}.spikes.u32").symlink_to(f.resolve())
                return r
        return None

    def link_ref(self, seed, prefix):
        for e in self.cfg.get("reuse_from", []):
            f = RES / e / "spikes" / f"ref_native_s{seed}.spikes.u32"
            cfgs = [json.loads(p.read_text()) for p in (ROOT / "experiments").glob("*.json")]
            same = [c for c in cfgs if c.get("id") == e and c.get("scenario") == self.cfg["scenario"] and c.get("secs") == self.cfg["secs"]]
            if same and f.exists():
                Path(f"{prefix}.spikes.u32").symlink_to(f.resolve())
                return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    chash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    exp = cfg["id"]
    out_dir = RES / exp
    spk_dir = out_dir / "spikes"
    spk_dir.mkdir(parents=True, exist_ok=True)
    cache = RES / "cache" / exp
    G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
    R = regions(G)
    scen, secs, thr = cfg["scenario"], cfg["secs"], cfg.get("active_min_spikes", 1)
    done = {} if args.force else logged(cfg)
    ghash = git_hash()

    reuse = Reuse(cfg)
    # reference: native at held-out seeds
    ref = []
    for s in cfg["ref_seeds"]:
        p = spk_dir / f"ref_native_s{s}"
        if not Path(f"{p}.spikes.u32").exists() and not reuse.link_ref(s, p):
            simulate(p, scen, s, secs, None)
        ref.append(np.fromfile(f"{p}.spikes.u32", np.uint32))
    ref = np.array(ref)
    ref_active = (ref >= thr).sum(0) * 2 > len(ref)
    ref_lograte = np.log1p(ref / secs).mean(0)

    with RUNS.open("a") as fh:
        for cond in cfg["conditions"]:
            for seed in cfg["seeds"]:
                if (cond["name"], seed) in done:
                    continue
                t0 = time.time()
                prefix = spk_dir / f"{cond['name']}_s{seed}"
                old_rec = reuse.link_run(cond, seed, prefix)
                if old_rec is not None:      # identical run already simulated in another experiment
                    spikes = np.fromfile(f"{prefix}.spikes.u32", np.uint32)
                    cdir = None
                    rec = {"experiment": exp, "condition": cond["name"], "cond_spec": cond, "seed": seed,
                           "scenario": scen, "secs": secs, "config_hash": chash, "git": ghash,
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "reused_from": old_rec["experiment"],
                           "invariants": old_rec.get("invariants", {}),
                           "regions": region_metrics(spikes, ref_active, ref_lograte, R, thr, secs),
                           "behaviour": old_rec.get("behaviour")}
                else:
                    cdir, inv = cached_build(G, cond, seed, cache / f"{cond['name']}_s{seed}", cfg.get("shared_cache", False))
                    t1 = time.time()
                    spikes, info = simulate(prefix, scen, seed, secs, cdir)
                    rec = {"experiment": exp, "condition": cond["name"], "cond_spec": cond, "seed": seed,
                           "scenario": scen, "secs": secs, "config_hash": chash, "git": ghash,
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "build_s": round(t1 - t0, 1),
                           "sim_s": info["sim_s"], "invariants": inv,
                           "regions": region_metrics(spikes, ref_active, ref_lograte, R, thr, secs),
                           "behaviour": behaviour(info)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[(cond["name"], seed)] = rec
                if Path(f"{prefix}.json").exists():
                    Path(f"{prefix}.json").unlink()   # timeline is in the log; keep only spikes
                if cdir is not None and not cfg.get("shared_cache", False):
                    shutil.rmtree(cdir)
                m = rec["regions"]
                print(f"{cond['name']:>18s} s{seed}  motor acc {m['motor']['acc']:.3f}  MB acc {m['MB']['acc']:.3f}  "
                      f"KC {m['KC']['acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    summarise(cfg, done, out_dir, chash, ghash)


def summarise(cfg, done, out_dir, chash, ghash):
    regs = cfg.get("report_regions", ["motor", "MB", "KC", "MBON", "DAN", "ALPN", "DN", "CX", "all_internal"])
    summ = {"experiment": cfg["id"], "config_hash": chash, "git": ghash, "scenario": cfg["scenario"],
            "secs": cfg["secs"], "seeds": cfg["seeds"], "ref_seeds": cfg["ref_seeds"], "conditions": {}}
    for cond in cfg["conditions"]:
        rs = [done[(cond["name"], s)] for s in cfg["seeds"] if (cond["name"], s) in done]
        if not rs:
            continue
        c = {"n": len(rs), "regions": {}, "behaviour": {}}
        for reg in rs[0]["regions"]:
            c["regions"][reg] = {}
            for k in rs[0]["regions"][reg]:
                v = np.array([r["regions"][reg][k] for r in rs], float)
                c["regions"][reg][k] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                                        "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
        pl = np.array([r["behaviour"]["path_len"] for r in rs])
        c["behaviour"]["path_len"] = {"mean": float(pl.mean()), "sd": float(pl.std(ddof=1)) if len(pl) > 1 else 0.0}
        c["invariants"] = {k: v for k, v in rs[0]["invariants"].items() if k != "chain"}
        summ["conditions"][cond["name"]] = c
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    lines = [f"### {cfg['id']}: activation accuracy vs native reference (mean ± sd over {len(cfg['seeds'])} seeds)",
             f"scenario `{cfg['scenario']}`, {cfg['secs']} s, eval seeds {cfg['seeds']}, reference = native majority over seeds {cfg['ref_seeds']}, config {chash}, git {ghash[:10]}", "",
             "| condition | " + " | ".join(regs) + " | path len |", "|---" * (len(regs) + 2) + "|"]
    for name, c in summ["conditions"].items():
        cells = [f"{c['regions'][r]['acc']['mean']:.3f} ± {c['regions'][r]['acc']['sd']:.3f}" for r in regs]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {c['behaviour']['path_len']['mean']:.2f} ± {c['behaviour']['path_len']['sd']:.2f} |")
    lines += ["", "Fraction active (mean over seeds):", "", "| condition | " + " | ".join(regs) + " |", "|---" * (len(regs) + 1) + "|"]
    for name, c in summ["conditions"].items():
        lines.append(f"| {name} | " + " | ".join(f"{c['regions'][r]['frac']['mean']:.3f}" for r in regs) + " |")
    lines += ["", "Balanced accuracy (mean ± sd):", "", "| condition | " + " | ".join(regs) + " |", "|---" * (len(regs) + 1) + "|"]
    for name, c in summ["conditions"].items():
        lines.append(f"| {name} | " + " | ".join(f"{c['regions'][r]['bal_acc']['mean']:.3f} ± {c['regions'][r]['bal_acc']['sd']:.3f}" for r in regs) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
