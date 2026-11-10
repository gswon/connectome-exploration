"""Autoresearch analyses that need no closed-loop simulation (subcircuit / graph statistics).

usage: .venv/bin/python scripts/autoresearch/subcircuit_analysis.py experiments/<id>.json
The config's "kind" selects the analysis:
  mixing    Jaccard-to-real trajectories of the swap chains (full graph levels, subcircuit chains)
  maxent    canonical model fits: log-likelihood, AIC, BIC per rung; analytic motif z-scores
  spectral  spectral diagnostics for real vs nulls on subcircuits (+ full-brain SLQ / radius)
  eigvec    eigenvector-randomisation ceiling: same spectrum, random eigenvectors -> I/O map similarity
  n7        spectrum-matched vs unconstrained swap chains (trajectories)
Every result row is appended to results/autoresearch/runs.jsonl; summaries go to results/autoresearch/<id>/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_experiment import DATA, RES, ROOT, RUNS, SITE, git_hash, sub_mask  # noqa: E402
from mcns_nulls import maxent as me  # noqa: E402
from mcns_nulls import spectral as sp  # noqa: E402
from mcns_nulls.ladder import ladder_trajectory, load_site_graph  # noqa: E402
from mcns_nulls.n7 import run_chain  # noqa: E402
from mcns_nulls.subcircuit import binary_adjacency, internal_edges, local_index, signed_matrix  # noqa: E402
from mcns_nulls import subnulls  # noqa: E402


def log_rows(cfg, rows, git):
    with RUNS.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(dict({"experiment": cfg["id"], "git": git, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, **r), default=float) + "\n")


def distances(G, mask):
    idx = np.flatnonzero(mask)
    P = G["soma"][idx]
    return np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))


# ------------------------------------------------------------------ mixing
def run_mixing(cfg, G, git):
    rows, md = [], [f"### {cfg['id']}: Jaccard to real vs chain length", ""]
    for lev, cps in cfg["full_graph"].items():
        traj = ladder_trajectory(G, lev, cps, cfg.get("seed", 1), plateau_tol=cfg.get("plateau_tol"),
                                 log=lambda l, r: print("full", l, r, flush=True))
        rows.append({"condition": f"full/{lev}", "seed": cfg.get("seed", 1), "trajectory": traj})
        md += [f"**full graph, level {lev}**", "", "| sweeps | Jaccard | retargeted |", "|---|---|---|"]
        md += [f"| {t['sweeps']} | {t['jaccard']:.4f} | {t['retargeted']:.4f} |" for t in traj] + [""]
    for sub, spec in cfg.get("subcircuits", {}).items():
        m = sub_mask(G, sub)
        for lev in spec["levels"]:
            st, traj, _ = run_chain(G, m, cfg.get("seed", 1), spec["steps"], spec["batch"], constrained=False,
                                    checkpoint=spec["checkpoint"], log=lambda r: None, level=lev)
            traj = [{k: t[k] for k in ("step", "swaps_attempted", "jaccard", "sw2", "radius_ratio")} for t in traj]
            rows.append({"condition": f"{sub}/{lev}", "seed": cfg.get("seed", 1), "trajectory": traj})
            n_e = len(internal_edges(G, m))
            md += [f"**{sub}, level {lev} (internal edges {n_e})**", "", "| swaps attempted / edge | Jaccard | sliced W2 / R0 | radius ratio |", "|---|---|---|---|"]
            md += [f"| {t['swaps_attempted'] / n_e:.2f} | {t['jaccard']:.4f} | {t['sw2']:.4f} | {t['radius_ratio']:.3f} |" for t in traj] + [""]
            print(sub, lev, traj[-1], flush=True)
    return rows, md


# ------------------------------------------------------------------ maxent
def run_maxent(cfg, G, git):
    rows, md = [], [f"### {cfg['id']}: canonical (max-entropy) ladder per subcircuit", ""]
    for sub in cfg["subcircuits"]:
        m = sub_mask(G, sub)
        idx, _ = local_index(m)
        A = binary_adjacency(G, m).astype(np.float64)
        n = A.shape[0]
        blocks = G["type_code"][idx]
        D = distances(G, m)
        n_obs = n * (n - 1)
        fits, states = {}, {}
        keep = set(cfg["motif_models"])     # store dyad states only for motif models, lazily (E10b OOM)
        lazy = lambda name, P: states.__setitem__(name, P) if name in keep else None
        t = time.time()
        P, i = me.fit_er(A); fits["ER"] = (me.binary_loglik(A, P), i); lazy("ER", P)
        P, i = me.fit_dcm(A); fits["DCM (a)"] = (me.binary_loglik(A, P), i); lazy("DCM (a)", P)
        st, i = me.fit_rbcm(A); fits["RBCM (a+recip)"] = (me.rbcm_loglik(A, st), i); lazy("RBCM (a+recip)", st)
        P, i = me.fit_bdcm(A, blocks); fits["BDCM (c)"] = (me.binary_loglik(A, P), i); lazy("BDCM (c)", P)
        P, i = me.fit_distance(A, D); fits["DDCM (a+space)"] = (me.binary_loglik(A, P), i); lazy("DDCM (a+space)", P)
        P, i = me.fit_distance(A, D, blocks=blocks); fits["BDDCM (d)"] = (me.binary_loglik(A, P), i); lazy("BDDCM (d)", P)
        print(sub, "fits", round(time.time() - t), "s", flush=True)
        # weights given topology (rung b and its block version)
        e = internal_edges(G, m)
        _, loc = local_index(m)
        Wc = np.zeros((n, n))
        Wc[loc[G["src"][e]], loc[G["dst"][e]]] = G["w"][e]
        wfits = me.fit_weights(Wc, A, 6, blocks)
        del Wc, D, P
        md += [f"**{sub}** ({n} neurons, {int(A.sum())} effective edges, {len(np.unique(blocks))} types)", "",
               "| binary model (rung) | k | log-lik | AIC | BIC | ΔBIC vs DCM | λ (soma units) | max constraint err |", "|---|---|---|---|---|---|---|---|"]
        bic_dcm = me.info_criteria(fits["DCM (a)"][0], fits["DCM (a)"][1]["k"], n_obs)["BIC"]
        for name, (ll, info) in fits.items():
            ic = me.info_criteria(ll, info["k"], n_obs)
            rows.append({"condition": f"{sub}/{name}", "seed": 0, "loglik": ll, **{k: ic[k] for k in ("k", "AIC", "BIC")},
                         "lam": info.get("lam"), "constraint_err": info.get("max_constraint_err")})
            md.append(f"| {name} | {ic['k']} | {ll:.1f} | {ic['AIC']:.1f} | {ic['BIC']:.1f} | {ic['BIC'] - bic_dcm:+.1f} | "
                      f"{info.get('lam', float('nan')):.0f} | {info.get('max_constraint_err', float('nan')):.2g} |")
        md += ["", "| weight model given topology (rung) | k | log-lik | AIC | BIC |", "|---|---|---|---|---|"]
        for name, ic in wfits.items():
            label = {"WG": "WG (one rate)", "WCM": "WCM (b: in/out strength)", "BWCM": "BWCM (b+c: + block strength)"}[name]
            rows.append({"condition": f"{sub}/weights/{name}", "seed": 0, **{k: ic[k] for k in ("loglik", "k", "AIC", "BIC")}})
            md.append(f"| {label} | {ic['k']} | {ic['loglik']:.1f} | {ic['AIC']:.1f} | {ic['BIC']:.1f} |")
        # motifs
        obs = me.motif_stats(me.observed_states(A), need_sigma=False)
        md += ["", f"Analytic motif z-scores (observed − E) / σ, {sub}:", "",
               "| motif | observed | " + " | ".join(cfg["motif_models"]) + " |", "|---" * (len(cfg["motif_models"]) + 2) + "|"]
        z = {}
        for name in cfg["motif_models"]:
            t = time.time()
            st = states.pop(name)
            ms = me.motif_stats(st if isinstance(st, tuple) else me.dcm_states(st))
            del st
            z[name] = {k: ((obs[k] - E) / s if s > 0 else float("nan"), E, s) for k, (E, s) in ms.items()}
            print(sub, "motifs", name, round(time.time() - t), "s", flush=True)
        for k in me.MOTIFS:
            md.append(f"| {k} | {obs[k]:.0f} | " + " | ".join(f"{z[nm][k][0]:+.1f}" for nm in cfg["motif_models"]) + " |")
            rows.append({"condition": f"{sub}/motif/{k}", "seed": 0, "observed": obs[k],
                         **{f"z[{nm}]": z[nm][k][0] for nm in cfg["motif_models"]}, **{f"E[{nm}]": z[nm][k][1] for nm in cfg["motif_models"]}})
        md.append("")
        log_rows(cfg, [r for r in rows if r["condition"].startswith(sub + "/")], git)   # logged per subcircuit
        partial = RES / cfg["id"] / f"partial_{sub}.md"     # survive an interrupted run
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text("\n".join(md) + "\n")
    return rows, md


# ------------------------------------------------------------------ spectral
def null_matrices(G, m, cfg_nulls, seed):
    """Signed internal matrices of nulls (S_in not re-matched here: spectra of the raw null wiring)."""
    from mcns_nulls.subcircuit import embed
    out = {}
    for name, spec in cfg_nulls.items():
        if spec["method"] == "swap":
            st, _, _ = run_chain(G, m, seed, spec["steps"], spec["batch"], constrained=False, log=lambda r: None, level=spec["level"])
            out[name] = st.W.copy()
        elif spec["method"] == "maxent":
            (s, d, w), _ = subnulls.maxent_sample(G, m, seed, spec["model"], distances(G, m) if spec["model"] == "BDDCM" else None, spec.get("lam"))
            out[name] = signed_matrix(G, m, s, d, w.astype(float))
            if spec.get("match_sin"):
                emb = embed(G, m, s, d, w)
                nw = np.isin(emb["src"], np.flatnonzero(m)) & m[emb["indices"]] & (emb["weights"] >= 6)
                out[name + "+Sin"] = signed_matrix(G, m, emb["src"][nw], emb["indices"][nw], emb["weights"][nw].astype(float), emb["edgegain"][nw])
        elif spec["method"] == "lowrank":
            (s, d, w), _ = subnulls.lowrank_residual(G, m, seed, spec["r"])
            out[name] = signed_matrix(G, m, s, d, w.astype(float))
    return out


def run_spectral(cfg, G, git):
    rows, md = [], [f"### {cfg['id']}: spectral diagnostics (mean over {len(cfg['seeds'])} null draws)", ""]
    keys = ["spectral_radius", "circular_radius", "n_outliers", "mean_field_outlier", "henrici_rel", "frac_real_part_positive"]
    for sub in cfg["subcircuits"]:
        m = sub_mask(G, sub)
        W0 = signed_matrix(G, m)
        s0, lam0 = sp.spectrum_summary(W0)
        res = {"real": [s0]}
        w2 = {}
        for seed in cfg["seeds"]:
            for name, W in null_matrices(G, m, cfg["nulls"], seed).items():
                s, lam = sp.spectrum_summary(W, eigs_check=False)
                s["w2_to_real"] = sp.wasserstein2(lam, lam0) / s0["circular_radius"] if len(lam) == len(lam0) else float("nan")
                res.setdefault(name, []).append(s)
                print(sub, name, seed, {k: round(s[k], 3) for k in keys}, flush=True)
        md += [f"**{sub}** (eigs vs dense radius rel. err {s0.get('eigs_vs_dense_radius_relerr', float('nan')):.1e})", "",
               "| matrix | spectral radius | circular-law radius R | # outliers (|λ|>R) | n·mean(W) | Henrici ‖T‖_F/‖W‖_F | frac Re λ>0 | W2 to real / R0 |",
               "|---|---|---|---|---|---|---|---|"]
        for name, ss in res.items():
            mu = {k: np.mean([s[k] for s in ss]) for k in keys + ["w2_to_real"] if k in ss[0]}
            sd = {k: np.std([s[k] for s in ss], ddof=1) if len(ss) > 1 else 0.0 for k in mu}
            rows.append({"condition": f"{sub}/{name}", "seed": cfg["seeds"] if name != "real" else 0, "mean": mu, "sd": sd,
                         "top_real": ss[0]["top"][:5] if name == "real" else None})
            f = lambda k, p=1: f"{mu[k]:.{p}f}" + (f" ± {sd[k]:.{p}f}" if sd[k] else "") if k in mu else "—"
            md.append(f"| {name} | {f('spectral_radius')} | {f('circular_radius')} | {f('n_outliers', 1)} | {f('mean_field_outlier')} | "
                      f"{f('henrici_rel', 3)} | {f('frac_real_part_positive', 3)} | {f('w2_to_real', 3) if 'w2_to_real' in mu else '0'} |")
        md.append("")
    if cfg.get("full_brain"):
        rows_f, md_f = full_brain_spectra(cfg, G)
        rows += rows_f
        md += md_f
    return rows, md


def full_brain_spectra(cfg, G):
    """Singular-value density (SLQ on W^T W) and spectral radius (ARPACK) on the full effective graph."""
    import scipy.sparse as sps
    from scipy.sparse.linalg import eigs
    from mcns_nulls.ladder import ladder_null
    fb = cfg["full_brain"]
    lv = G["live"]
    sgn = np.where(G["sign_class"] == 0, 1.0, np.where(G["sign_class"] == 1, -0.577, 0.0))
    mats = {"real": (G["dst"], G["w"])}
    for lev, sw in fb["levels"].items():
        d, w, _ = ladder_null(G, lev, sw, 1)
        mats[f"level {lev}"] = (d, w)
    rows, md = [], ["**Full brain (165k neurons, effective graph)**", "",
                    "| matrix | spectral radius (ARPACK) | SLQ mean σ² | SLQ σ² 50% | SLQ σ² 99% | top-10 |λ| |", "|---|---|---|---|---|---|"]
    for name, (d, w) in mats.items():
        W = sps.csr_matrix((sgn[G["src"][lv]] * w[lv], (d[lv], G["src"][lv])), shape=(G["n"], G["n"]))
        t = time.time()
        try:
            ev = eigs(W, k=10, which="LM", return_eigenvectors=False, maxiter=3000, tol=1e-4)
            rad, top = float(np.abs(ev).max()), sorted(np.abs(ev).tolist(), reverse=True)
        except Exception as e:
            rad, top = float("nan"), str(e)[:80]
        WT = W.T.tocsr()
        nodes, wts = sp.slq_density(lambda v: WT @ (W @ v), G["n"], n_probe=fb.get("probes", 10), m=fb.get("lanczos", 60))
        o = np.argsort(nodes)
        cdf = np.cumsum(wts[o])
        q = lambda p: float(nodes[o][np.searchsorted(cdf, p)])
        rec = {"radius": rad, "slq_mean": float((nodes * wts).sum()), "slq_q50": q(0.5), "slq_q99": q(0.99)}
        rows.append({"condition": f"full/{name}", "seed": 1, **rec, "top10": top})
        md.append(f"| {name} | {rad:.1f} | {rec['slq_mean']:.1f} | {rec['slq_q50']:.1f} | {rec['slq_q99']:.1f} | "
                  f"{', '.join(f'{x:.0f}' for x in top) if isinstance(top, list) else top} |")
        print("full", name, rec, round(time.time() - t), "s", flush=True)
    return rows, md + [""]


# ------------------------------------------------------------------ eigvec ceiling
def io_sets(G, m, sub):
    idx, loc = local_index(m)
    C = np.asarray(G["meta"]["classes"])[G["cls"]]
    if sub == "MB_R":
        inp, out = np.flatnonzero(C[idx] == "ALPN"), np.flatnonzero(C[idx] == "MBON")
    else:
        # inputs: the 50 subcircuit neurons with the most effective input from descending neurons
        S = np.asarray(G["meta"]["superclasses"])[G["sc"]]
        e = np.flatnonzero(G["live"] & (S[G["src"]] == "descending_neuron") & m[G["dst"]])
        dn_in = np.bincount(loc[G["dst"][e]], G["w"][e].astype(float), len(idx))
        inp = np.argsort(-dn_in)[:50]
        out = np.flatnonzero(S[idx] == "vnc_motor")
    return inp, out


def run_eigvec(cfg, G, git):
    rows, md = [], [f"### {cfg['id']}: eigenvector-randomisation ceiling (linear I/O map, g = {cfg['g']})", ""]
    for sub in cfg["subcircuits"]:
        m = sub_mask(G, sub)
        W0 = signed_matrix(G, m)
        _, B, lam0 = sp.real_block_form(W0)
        rho0 = float(np.abs(lam0).max())
        inp, out = io_sets(G, m, sub)
        H0 = sp.io_map(W0, inp, out, rho0, cfg["g"])
        res = {}
        rng = np.random.default_rng(0)
        for seed in cfg["seeds"]:
            Wq = sp.eigvec_randomise(W0, rng, B)
            mats = {"eigvec-random (same spectrum)": Wq}
            mats.update(null_matrices(G, m, cfg["nulls"], seed))
            for name, W in mats.items():
                lam = np.linalg.eigvals(W)
                stable = bool((cfg["g"] / rho0 * lam.real).max() < 1)
                sim = sp.io_similarity(sp.io_map(W, inp, out, rho0, cfg["g"]), H0) if stable else {"io_r": np.nan, "io_relerr": np.nan, "io_norm_ratio": np.nan}
                fro = np.linalg.norm(W)
                T = None
                rec = dict(sim, stable=stable, radius_ratio=float(np.abs(lam).max() / rho0),
                           henrici_rel=float(np.sqrt(max(fro ** 2 - (np.abs(lam) ** 2).sum(), 0)) / fro),
                           w2_to_real=sp.wasserstein2(lam, lam0) / sp.circular_radius(W0) if len(lam) == len(lam0) else np.nan)
                res.setdefault(name, []).append(rec)
                print(sub, name, seed, {k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        md += [f"**{sub}**: inputs {len(inp)}, outputs {len(out)}, ρ0 = {rho0:.1f}", "",
               "| matrix | I/O map r | I/O rel. error | ‖H‖/‖H_real‖ | stable draws | radius ratio | Henrici rel | W2 to real / R0 |", "|---|---|---|---|---|---|---|---|"]
        md.append("| real | 1 | 0 | 1 | all | 1 | " + f"{np.sqrt(max(np.linalg.norm(W0) ** 2 - (np.abs(lam0) ** 2).sum(), 0)) / np.linalg.norm(W0):.3f} | 0 |")
        for name, rr in res.items():
            f = lambda k, p=3: f"{np.nanmean([r[k] for r in rr]):.{p}f} ± {np.nanstd([r[k] for r in rr], ddof=1):.{p}f}"
            rows.append({"condition": f"{sub}/{name}", "seed": cfg["seeds"], "draws": rr})
            md.append(f"| {name} | {f('io_r')} | {f('io_relerr')} | {f('io_norm_ratio')} | {sum(r['stable'] for r in rr)}/{len(rr)} | "
                      f"{f('radius_ratio')} | {f('henrici_rel')} | {f('w2_to_real')} |")
        md.append("")
    return rows, md


# ------------------------------------------------------------------ N7 chains
def run_n7(cfg, G, git):
    rows, md = [], [f"### {cfg['id']}: spectrum-matched (N7) vs unconstrained type-preserving swaps", ""]
    for sub, spec in cfg["subcircuits"].items():
        m = sub_mask(G, sub)
        n_e = len(internal_edges(G, m))
        for label, constrained in (("N7", True), ("unconstrained", False)):
            for seed in spec["seeds"]:
                st, traj, lam0 = run_chain(G, m, seed, spec["steps"], spec["batch"], constrained=constrained,
                                           checkpoint=spec["checkpoint"], K=spec.get("K", 10), beta=spec.get("beta", 1.0),
                                           log=lambda r: print(sub, label, seed, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True))
                rows.append({"condition": f"{sub}/{label}", "seed": seed, "trajectory": traj})
                md += [f"**{sub} {label}, seed {seed}** ({n_e} internal edges, batch {spec['batch']})", "",
                       "| step | swaps tried / edge | Jaccard | sliced W2/R0 | exact W2/R0 | outlier err | radius ratio | acc |", "|---|---|---|---|---|---|---|---|"]
                md += [f"| {t['step']} | {t['swaps_attempted'] / n_e:.2f} | {t['jaccard']:.4f} | {t['sw2']:.4f} | {t['w2']:.4f} | {t['outlier_err']:.4f} | {t['radius_ratio']:.3f} | {t['acc_rate']:.2f} |" for t in traj] + [""]
    return rows, md


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    G = load_site_graph(DATA, SITE / "public/vision/flyvis_map.json")
    git = git_hash()
    rows, md = {"mixing": run_mixing, "maxent": run_maxent, "spectral": run_spectral, "eigvec": run_eigvec, "n7": run_n7}[cfg["kind"]](cfg, G, git)
    if cfg["kind"] != "maxent":       # maxent logs as it goes
        log_rows(cfg, rows, git)
    od = RES / cfg["id"]
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.md").write_text("\n".join(md) + "\n")
    (od / "summary.json").write_text(json.dumps({"config": cfg, "git": git, "rows": rows}, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
