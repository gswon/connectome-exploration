"""E13: shuffled-vs-native equivalence test, data collection (see analysis/prereg.md).

usage:
  .venv/bin/python scripts/autoresearch/equiv.py panel                       # native reference panel (seeds 101-105)
  .venv/bin/python scripts/autoresearch/equiv.py build configs/E13_equiv/<cond>.json --phase pilot|main
  .venv/bin/python scripts/autoresearch/equiv.py run   configs/E13_equiv/<cond>.json --phase pilot|main
  .venv/bin/python scripts/autoresearch/equiv.py variance --phase pilot      # between- vs within-graph SD

Design (phases in configs/E13_equiv/phases.json):
  * A null graph replaces only the internal effective edges of one subcircuit (walk_T1R or MB_R) and is
    embedded in the full brain with every subcircuit neuron's effective E/I in-strength re-matched by
    edgeGain (subcircuit.embed, the repo convention since E10).
  * Every graph draws from its own RNG stream, SeedSequence(ROOT_ENTROPY, spawn_key=(phase, circuit,
    null, graph index)), and has its own graph_id. Sim noise seeds are separate from graph streams.
  * Seeds: phase seed list S = [s_1..s_N] (N native runs). Null graph i runs seeds s_i and s_(i mod N)+1,
    so every null condition uses exactly the same seed multiset as native (each seed twice).
  * Native wiring is one brain for every circuit (circuit "none"); its runs are scored on every region,
    including the left mirrors walk_T1L / MB_L.
  * Reference panel: native at seeds 101-105 per scene (never used as test seeds).

Outputs (results/E13_equiv/):
  runs.csv     append-only, one row per run x metric x region (columns in RUN_COLS)
  graphs.csv   one row per graph x circuit (columns in GRAPH_COLS)
  rates/<run_id>.npy   float32 mean rate per cell type (internal neurons; order in rates/types.json)
  graphs/<graph_id>.npz   the null's internal edge list (git-ignored; regenerable from the config)
  spikes/<run_id>.spikes.u32   per-neuron spike counts (git-ignored)
and one record per run in results/autoresearch/runs.jsonl (experiment E13_equiv_<phase>).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_experiment import DATA, RES, ROOT, RUNS, SITE, git_hash, regions, simulate, sub_mask  # noqa: E402
from rescore_types import type_scores  # noqa: E402
from readout import nc_fit, profile_scores  # noqa: E402
from mcns_nulls.ladder import MIN_EFFECTIVE, load_site_graph  # noqa: E402
from mcns_nulls.subcircuit import INH_GAIN, embed, internal_edges, local_index, write_condition  # noqa: E402

OUT = Path(os.environ.get("E13_OUT", ROOT / "results/E13_equiv"))
CFG_DIR = ROOT / "configs/E13_equiv"
ROOT_ENTROPY = 20261110_13
PANEL_SEEDS = (101, 102, 103, 104, 105)
SECS = 2
SCENES = ("nearodor", "threat")
CIRCUITS = ("walk_T1R", "MB_R")
MIRRORS = ("walk_T1L", "MB_L")
NULL_IDX = {"native": 0, "c": 1, "bdcm": 2, "b": 3, "a": 4}
PHASE_IDX = {"pilot": 0, "main": 1}
RUN_COLS = ["run_id", "null_type", "graph_id", "seed", "circuit", "scenario", "metric", "region", "value",
            "sampler", "sweeps", "jaccard_to_native", "eff_edges", "git_sha", "timestamp"]
GRAPH_COLS = ["graph_id", "null_type", "circuit", "jaccard_to_native", "eff_edges", "E_mass", "I_mass",
              "spectral_radius", "sweeps", "plateau_flag"]
TYPE_GROUPS = {"all": None, "motor+DN": ["motor", "DN"], "MB": ["MB"], "CX": ["CX"],
               "walk_T1R": ["walk_T1R"], "MB_R": ["MB_R"]}
ESCAPE_LABELS = ("escape jump", "taking off", "flying")
LOOM_ONSET_S = 0.5
PLATEAU_TOL = 0.005


# ------------------------------------------------------------------ shared state
class Ctx:
    def __init__(self):
        self.G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
        G = self.G
        self.R = regions(G)
        for m in MIRRORS:
            self.R[m] = sub_mask(G, m)
        self.internal = ~G["gated"]
        self.utypes, self.tinv = np.unique(G["type_code"][self.internal], return_inverse=True)
        self.tn = np.bincount(self.tinv)
        self.groups = {}
        for g, regs in TYPE_GROUPS.items():
            if regs is None:
                self.groups[g] = np.ones(len(self.tn), bool)
                continue
            m = np.zeros(G["n"], bool)
            for r in regs:
                m |= self.R[r]
            self.groups[g] = np.bincount(self.tinv, m[self.internal].astype(float), len(self.tn)) > 0
        self.git = git_hash()

    def rates(self, spikes):
        return (np.bincount(self.tinv, spikes[self.internal].astype(float) / SECS) / self.tn).astype(np.float32)


def phases():
    return json.loads((CFG_DIR / "phases.json").read_text())


def seed_list(ph):
    p = phases()[ph]
    return list(range(p["seed_start"], p["seed_start"] + p["n_native"]))


def graph_seeds(ph, i):
    """Graph i (1-based) runs seeds s_i and s_(i mod N)+1 of the phase seed list."""
    S = seed_list(ph)
    N = len(S)
    return S[(i - 1) % N], S[i % N]


def graph_id(ph, null, circuit, i):
    return f"E13{ph[0].upper()}-{null}-{circuit}-g{i:02d}" if null != "native" else f"E13{ph[0].upper()}-native"


def stream(ph, null, circuit, i):
    ci = (CIRCUITS + MIRRORS).index(circuit) if circuit in CIRCUITS + MIRRORS else 9
    return np.random.SeedSequence(ROOT_ENTROPY, spawn_key=(PHASE_IDX[ph], ci, NULL_IDX[null], i))


# ------------------------------------------------------------------ graph builders
def internal_signed(G, src, dst, w, gain, mask):
    """Sparse signed matrix W[post, pre] of internal edges (local ids), as the kernel sees it."""
    import scipy.sparse as sp
    idx, loc = local_index(mask)
    sc = G["sign_class"][src]
    val = np.where(sc == 0, 1.0, np.where(sc == 1, -INH_GAIN, 0.0)) * w.astype(float) * gain
    n = len(idx)
    return sp.csr_matrix((val, (loc[dst], loc[src])), shape=(n, n))


def spectral_radius(W):
    import scipy.sparse.linalg as sla
    try:
        v = sla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-8)
        return float(np.abs(v).max())
    except Exception:
        return float(np.abs(np.linalg.eigvals(W.toarray())).max())


def swap_chain(G, mask, ss, level, sweeps):
    """Subcircuit target-swap chain at ladder level a/b/c; sweep = one proposal per internal edge.
    Returns (src, dst, w) global ids and the Jaccard trajectory at doubling sweep counts."""
    from mcns_nulls.n7 import SubSwap
    st = SubSwap(G, mask, np.random.default_rng(ss), level)
    m = len(st.s)
    traj, done, accepted = [], 0, 0
    marks = sorted({s for s in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64) if s <= sweeps} | {sweeps})
    for mk in marks:
        target = int(round(mk * m))
        while done < target:
            p = st.propose()
            done += 1
            if p is not None:
                st.apply(*p)
                accepted += 1
        traj.append({"sweeps": mk, "jaccard": st.jaccard(), "accepted_per_edge": accepted / m})
    s, d, w = st.global_edges(G, mask)
    if level == "a":                       # (a): one permutation of internal weights over all edges
        w = w[st.rng.permutation(len(w))]
    return (s, d, w), traj


_BDCM = {}


def bdcm_states(G, mask, circuit):
    from mcns_nulls import maxent as me
    from mcns_nulls.subcircuit import binary_adjacency
    if circuit not in _BDCM:
        f = OUT / "cache" / f"bdcm_P_{circuit}.npy"
        if f.exists():
            P = np.load(f)
        else:
            idx, _ = local_index(mask)
            t = time.time()
            P, info = me.fit_bdcm(binary_adjacency(G, mask), G["type_code"][idx])
            print(f"BDCM fit {circuit}: {time.time() - t:.0f} s, max constraint err {info.get('max_constraint_err')}", flush=True)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, P)
        _BDCM[circuit] = P
    return _BDCM[circuit]


def bdcm_draw(G, mask, circuit, ss):
    """Independent draw from the fitted block-DCM (binary topology); native internal weights assigned by
    sampling within source sign (without replacement while the pool allows: subnulls.maxent_sample)."""
    from mcns_nulls import maxent as me
    rng = np.random.default_rng(ss)
    A2 = me.sample_states(me.dcm_states(bdcm_states(G, mask, circuit)), rng)
    idx, _ = local_index(mask)
    i, j = np.nonzero(A2)
    src, dst = idx[i], idx[j]
    e = internal_edges(G, mask)
    w_nat, sc_nat = G["w"][e], G["sign_class"][G["src"][e]]
    sc_new = G["sign_class"][src]
    w = np.empty(len(src), G["w"].dtype)
    for s in np.unique(sc_new):
        pool = w_nat[sc_nat == s]
        if len(pool) == 0:
            pool = w_nat
        k = np.flatnonzero(sc_new == s)
        w[k] = rng.choice(pool, len(k), replace=len(k) > len(pool))
    return src, dst, w


def jaccard_edges(G, mask, src, dst):
    e = internal_edges(G, mask)
    a = set((G["src"][e] * G["n"] + G["dst"][e]).tolist())
    b = set((np.asarray(src) * G["n"] + np.asarray(dst)).tolist())
    return len(a & b) / len(a | b)


def graph_props(ctx, mask, src, dst, w):
    """graphs.csv properties of an internal edge list (native if src is None), plus the embedding."""
    G = ctx.G
    if src is None:
        e = internal_edges(G, mask)
        src, dst, w = G["src"][e], G["dst"][e], G["w"][e]
        gain = np.ones(len(e))
        emb_info = {}
    else:
        emb = embed(G, mask, src, dst, w)
        nw = emb["is_new"]
        src, dst, w, gain = emb["src"][nw], emb["indices"][nw], emb["weights"][nw], emb["edgegain"][nw].astype(float)
        emb_info = {"sin_unmatched_frac": emb["sin_unmatched_frac"],
                    "edgegain_pct": np.percentile(gain, [5, 50, 95]).tolist()}
    live = (np.asarray(w) >= MIN_EFFECTIVE) & ~G["gated"][dst]
    sc = G["sign_class"][src]
    W = internal_signed(G, src[live], dst[live], np.asarray(w)[live], gain[live], mask)
    p = {"jaccard_to_native": jaccard_edges(G, mask, src[live], dst[live]), "eff_edges": int(live.sum()),
         "E_mass": int(np.asarray(w, np.int64)[live & (sc == 0)].sum()),
         "I_mass": int(np.asarray(w, np.int64)[live & (sc == 1)].sum()),
         "E_mass_delivered": float((np.asarray(w)[live & (sc == 0)] * gain[live & (sc == 0)]).sum()),
         "I_mass_delivered": float((np.asarray(w)[live & (sc == 1)] * gain[live & (sc == 1)]).sum()),
         "spectral_radius": spectral_radius(W), **emb_info}
    return p


def append_csv(path, cols, rows):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        wr = csv.DictWriter(fh, cols)
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in cols})


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def cmd_build(cfg, ph, ctx):
    """Build (or confirm built) every graph of a condition for a phase; append graphs.csv rows."""
    G = ctx.G
    have = {r["graph_id"] + "|" + r["circuit"] for r in read_csv(OUT / "graphs.csv")}
    null = cfg["null_type"]
    n_graphs = phases()[ph]["n_graphs"]
    if null == "native":
        for circ in CIRCUITS + MIRRORS:
            gid = graph_id(ph, "native", circ, 0)
            if f"{gid}|{circ}" in have:
                continue
            p = graph_props(ctx, sub_mask(G, circ), None, None, None)
            append_csv(OUT / "graphs.csv", GRAPH_COLS, [dict(p, graph_id=gid, null_type="native", circuit=circ,
                                                             sweeps=0, plateau_flag="na")])
            print(gid, circ, {k: p[k] for k in ("eff_edges", "E_mass", "I_mass", "spectral_radius")}, flush=True)
        return
    for circ in cfg["circuits"]:
        mask = sub_mask(G, circ)
        for i in range(1, n_graphs + 1):
            gid = graph_id(ph, null, circ, i)
            f = OUT / "graphs" / f"{gid}.npz"
            if f"{gid}|{circ}" in have and f.exists():
                continue
            t = time.time()
            ss = stream(ph, null, circ, i)
            traj = None
            if cfg["sampler"] == "swap":
                (s, d, w), traj = swap_chain(G, mask, ss, cfg["level"], cfg["sweeps"])
                j = [r["jaccard"] for r in traj]
                plateau = bool(len(j) >= 2 and abs(j[-1] - j[-2]) < PLATEAU_TOL)
                sweeps = cfg["sweeps"]
            elif cfg["sampler"] == "bdcm":
                s, d, w = bdcm_draw(G, mask, circ, ss)
                plateau, sweeps = "na", 0          # independent exact draws: no chain
            else:
                raise ValueError(cfg["sampler"])
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, src=s, dst=d, w=w)
            p = graph_props(ctx, mask, s, d, w)
            rec = dict(p, graph_id=gid, null_type=null, circuit=circ, sweeps=sweeps, plateau_flag=plateau)
            append_csv(OUT / "graphs.csv", GRAPH_COLS, [rec])
            with RUNS.open("a") as fh:
                fh.write(json.dumps({"experiment": f"E13_equiv_{ph}", "kind": "graph", "condition": cfg["condition"],
                                     **rec, "trajectory": traj, "spawn_key": list(ss.spawn_key),
                                     "entropy": ROOT_ENTROPY, "build_s": round(time.time() - t, 1), "git": ctx.git,
                                     "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, default=float) + "\n")
            print(gid, f"{time.time() - t:.0f}s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                                   if k in ("jaccard_to_native", "eff_edges", "spectral_radius", "plateau_flag")}, flush=True)


# ------------------------------------------------------------------ reference panel
class Panel:
    def __init__(self, ctx):
        d = OUT / "panel"
        self.spk = {sc: np.array([np.fromfile(d / f"{sc}_s{s}.spikes.u32", np.uint32) for s in PANEL_SEEDS]) for sc in SCENES}
        self.act = {sc: (x >= 1).sum(0) * 2 > len(x) for sc, x in self.spk.items()}
        self.rates = {sc: np.array([ctx.rates(x) for x in X]) for sc, X in self.spk.items()}
        self.dref = self.rates["nearodor"].mean(0) - self.rates["threat"].mean(0)
        X = np.concatenate([self.rates[sc] for sc in SCENES])
        y = np.repeat(SCENES, len(PANEL_SEEDS))
        self.decoder = nc_fit(X, y, 200)


def cmd_panel(ctx):
    """Native reference panel, seeds 101-105 per scene. Bit-identical earlier runs are copied when they exist
    (the sim is deterministic; checked by re-simulating one of them)."""
    d = OUT / "panel"
    d.mkdir(parents=True, exist_ok=True)
    src_dirs = {"nearodor": ["E11_readout_nearodor", "E01_strength_diagnostic"], "threat": ["E06_threat_replication"]}
    checked = False
    for sc in SCENES:
        for s in PANEL_SEEDS:
            f = d / f"{sc}_s{s}.spikes.u32"
            if f.exists():
                continue
            old = [RES / e / "spikes" / f"ref_native_s{s}.spikes.u32" for e in src_dirs[sc]]
            old = [o for o in old if o.exists()]
            if old and checked:
                shutil.copyfile(old[0].resolve(), f)
                print("panel", sc, s, "copied from", old[0].parent.parent.name, flush=True)
                continue
            spikes, info = simulate(d / f"{sc}_s{s}", sc, s, SECS, None)
            Path(f"{d / f'{sc}_s{s}'}.json").unlink()
            if old:
                same = np.array_equal(spikes, np.fromfile(old[0], np.uint32))
                print("panel", sc, s, "re-simulated; identical to", old[0].parent.parent.name, ":", same, flush=True)
                if not same:
                    raise SystemExit("determinism check failed: do not reuse earlier panel runs")
                checked = True
            else:
                print("panel", sc, s, f"simulated ({info['sim_s']:.0f}s)", flush=True)


# ------------------------------------------------------------------ per-run metrics
def behaviour_metrics(info, scene):
    tl = info["timeline"]
    t = np.array([r[0] for r in tl]) / 1000.0
    xy = np.array([[r[2], r[3]] for r in tl])
    yaw = np.unwrap(np.array([r[4] for r in tl]))
    lab = [r[1] for r in tl]
    dt = np.diff(t)
    d = np.diff(xy, axis=0)
    fwd = (d[:, 0] * np.cos(yaw[:-1]) + d[:, 1] * np.sin(yaw[:-1])) / dt
    out = {"forward_speed": float(fwd.mean()), "turning_bias": float((np.diff(yaw) / dt).mean()),
           "PER_prob": float(np.mean([("proboscis" in x) or x == "feeding" for x in lab]))}
    if scene == "threat":
        hit = [ti for ti, x in zip(t, lab) if ti >= LOOM_ONSET_S and x in ESCAPE_LABELS]
        out["escape_latency"] = float(hit[0] - LOOM_ONSET_S) if hit else float("nan")   # nan = censored at SECS
        out["escape_flag"] = float(bool(hit))
    return out


def decode(panel, r):
    f, cent, sd = panel.decoder
    z = np.log1p(r[f])
    dist = {c: float((((z - cent[c]) / sd) ** 2).sum()) for c in cent}
    return dist


def run_rows(ctx, panel, spikes, scene, info):
    """(metric, region, value) for one run."""
    G = ctx.G
    rows = []
    act = spikes >= 1
    for reg, m in ctx.R.items():
        ts = type_scores(act, panel.act[scene], G["type_code"], m, 5)
        rows += [("acc", reg, ts["acc"]), ("type_acc", reg, ts["type_acc"])]
    r = ctx.rates(spikes)
    dist = decode(panel, r)
    other = [c for c in dist if c != scene][0]
    rows.append(("decode_correct", "all", float(dist[scene] < dist[other])))
    rows.append(("decode_margin", "all", (dist[other] - dist[scene]) / (dist[other] + dist[scene])))
    rows += [(k, "body", v) for k, v in behaviour_metrics(info, scene).items()]
    return rows, r


def contrast_rows(ctx, panel, r_odour, r_threat):
    """Task-sensitive readout per (graph, seed): odour - threat type-rate profile vs the panel's (E11, paired)."""
    D = r_odour.astype(float) - r_threat.astype(float)
    rows = []
    for g, gm in ctx.groups.items():
        top = gm & (np.abs(panel.dref) >= np.quantile(np.abs(panel.dref[gm]), 0.98))
        pr, tr, gain = profile_scores(D[gm], panel.dref[gm], top[gm])
        rows += [("readout_profile_r", g, pr), ("readout_top_r", g, tr), ("readout_gain", g, gain)]
    return rows


def cmd_run(cfg, ph, ctx, max_fail=3):
    G = ctx.G
    panel = Panel(ctx)
    done = {r["run_id"] for r in read_csv(OUT / "runs.csv")}
    gprops = {(r["graph_id"], r["circuit"]): r for r in read_csv(OUT / "graphs.csv")}
    null = cfg["null_type"]
    jobs = []      # (graph_id, circuit, seeds)
    if null == "native":
        jobs.append((graph_id(ph, "native", "none", 0), "none", seed_list(ph)))
    else:
        for circ in cfg["circuits"]:
            for i in range(1, phases()[ph]["n_graphs"] + 1):
                jobs.append((graph_id(ph, null, circ, i), circ, list(graph_seeds(ph, i))))
    (OUT / "rates").mkdir(parents=True, exist_ok=True)
    (OUT / "spikes").mkdir(parents=True, exist_ok=True)
    tj = OUT / "rates" / "types.json"
    if not tj.exists():
        names = np.unique(np.asarray([t if t else f"__untyped_{i}" for i, t in enumerate(G["meta"]["types"])]))
        tj.write_text(json.dumps([str(names[t]) for t in ctx.utypes]))     # type_code = index into sorted names (ladder.load_site_graph)
    fails = 0
    for gid, circ, seeds in jobs:
        todo = [(s, sc) for s in seeds for sc in SCENES if f"{gid}_s{s}_{sc}" not in done] + \
               [(s, "contrast") for s in seeds if f"{gid}_s{s}_contrast" not in done]
        if not todo:
            continue
        gp = gprops.get((gid, circ), {}) if circ != "none" else {}
        common = dict(null_type=null, graph_id=gid, circuit=circ, sampler=cfg["sampler"], sweeps=cfg.get("sweeps", 0),
                      jaccard_to_native=gp.get("jaccard_to_native", 1.0 if circ == "none" else ""),
                      eff_edges=gp.get("eff_edges", ""), git_sha=ctx.git)
        cdir = None
        if circ != "none":
            z = np.load(OUT / "graphs" / f"{gid}.npz")
            cdir = OUT / "tmp_cond"
            if cdir.exists():
                shutil.rmtree(cdir)
            write_condition(cdir, embed(G, sub_mask(G, circ), z["src"], z["dst"], z["w"]))
        for s in seeds:
            rates = {}
            for sc in SCENES:
                rid = f"{gid}_s{s}_{sc}"
                if rid in done:
                    rates[sc] = np.load(OUT / "rates" / f"{rid}.npy")
                    continue
                t0 = time.time()
                try:
                    spikes, info = simulate(OUT / "spikes" / rid, sc, s, SECS, cdir)
                except Exception as ex:      # noqa: BLE001
                    fails += 1
                    print(f"FAILED {rid}: {str(ex)[-500:]}", flush=True)
                    with RUNS.open("a") as fh:
                        fh.write(json.dumps({"experiment": f"E13_equiv_{ph}", "kind": "run", "run_id": rid, "status": "failed",
                                             "error": str(ex)[-2000:], "git": ctx.git, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                    if fails >= max_fail:
                        raise SystemExit(f"stopping: {fails} consecutive failed runs")
                    continue
                fails = 0
                Path(OUT / "spikes" / f"{rid}.json").unlink()
                rows, r = run_rows(ctx, panel, spikes, sc, info)
                np.save(OUT / "rates" / f"{rid}.npy", r)
                rates[sc] = r
                ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                append_csv(OUT / "runs.csv", RUN_COLS, [dict(common, run_id=rid, seed=s, scenario=sc, metric=m, region=g,
                                                             value=v, timestamp=ts) for m, g, v in rows])
                with RUNS.open("a") as fh:
                    fh.write(json.dumps({"experiment": f"E13_equiv_{ph}", "kind": "run", "status": "ok", "run_id": rid,
                                         "condition": cfg["condition"], **common, "seed": s, "scenario": sc, "secs": SECS,
                                         "sim_s": info["sim_s"], "wall_s": round(time.time() - t0, 1), "time": ts,
                                         "metrics": {f"{m}/{g}": v for m, g, v in rows}}, default=float) + "\n")
                done.add(rid)
                acc = {g: v for m, g, v in rows if m == "type_acc"}
                print(f"{rid:40s} type_acc motor {acc['motor']:.3f} MB {acc['MB']:.3f} {circ} "
                      f"{acc.get(circ, float('nan')):.3f}  ({time.time() - t0:.0f}s)", flush=True)
            rid = f"{gid}_s{s}_contrast"
            if rid not in done and all(sc in rates for sc in SCENES):
                ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                rows = contrast_rows(ctx, panel, rates["nearodor"], rates["threat"])
                append_csv(OUT / "runs.csv", RUN_COLS, [dict(common, run_id=rid, seed=s, scenario="nearodor-threat", metric=m,
                                                             region=g, value=v, timestamp=ts) for m, g, v in rows])
                done.add(rid)
        if cdir is not None:
            shutil.rmtree(cdir)


# ------------------------------------------------------------------ pilot variance decomposition
def cmd_variance(ph):
    """Per (null, circuit, scenario, metric, region): within-graph SD (pooled SD of the 2 seeds of each graph),
    between-graph SD (SD of graph means, corrected: var(means) - within_var / 2), and native seed SD."""
    import pandas as pd
    df = pd.read_csv(OUT / "runs.csv")
    df = df[df.graph_id.str.startswith(f"E13{ph[0].upper()}")]
    df["value"] = pd.to_numeric(df.value, errors="coerce")
    out = []
    for key, g in df.groupby(["null_type", "circuit", "scenario", "metric", "region"]):
        if key[0] == "native":
            v = g.value.dropna()
            out.append(dict(zip(["null_type", "circuit", "scenario", "metric", "region"], key), mean=v.mean(),
                            sd_within=v.std(ddof=1), sd_between=0.0, sd_between_raw=0.0, n_graphs=1, n_runs=len(v)))
            continue
        per = g.groupby("graph_id").value
        m, var, cnt = per.mean(), per.var(ddof=1), per.count()
        within = var[cnt == 2].mean()
        vm = m.var(ddof=1)
        out.append(dict(zip(["null_type", "circuit", "scenario", "metric", "region"], key), mean=g.value.mean(),
                        sd_within=np.sqrt(within), sd_between=np.sqrt(max(vm - within / 2, 0.0)),
                        sd_between_raw=np.sqrt(vm), n_graphs=int(m.notna().sum()), n_runs=int(g.value.notna().sum())))
    res = pd.DataFrame(out)
    res.to_csv(OUT / f"variance_{ph}.csv", index=False)
    print(res.to_string(max_rows=400))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["panel", "build", "run", "variance"])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--phase", default="pilot", choices=list(PHASE_IDX))
    a = ap.parse_args()
    if a.cmd == "variance":
        cmd_variance(a.phase)
        return
    ctx = Ctx()
    if a.cmd == "panel":
        cmd_panel(ctx)
        return
    cfg = json.loads(Path(a.config).read_text())
    {"build": cmd_build, "run": cmd_run}[a.cmd](cfg, a.phase, ctx)


if __name__ == "__main__":
    main()
