"""Model check K2 (exploratory): KC recruitment vs number of co-active glomeruli; AL stability under broad input. Background 0 Hz, 5 seeds.
Paired per seed against the group's blank. Responder rule as calib_eval (c - c_blank > 3 sqrt(c_blank + 1)). Pattern overlap = mean pairwise
Jaccard of KC responder sets between the 3 random draws of the same k (same seed). Stability: late (500-1000 ms) all-PN mean and LN mean.
    /opt/anaconda3/bin/python scripts/29_modelcheck_K2_stats.py results/lesion/modelcheck
"""
import json, sys, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np


def main(root, stage="K2"):
    man = json.loads((root / f"manifest/mc_{stage}.json").read_text())
    kc = man["readout"]["sparse_cells"]["KC"]; idx = {c: k for k, c in enumerate(kc)}
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{stage}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    conds = man["groups"][0]["conditions"]
    def vec(r):
        v = np.zeros(len(kc)); s = r["sparse"]["KC"]
        for i, c in zip(s["i"], s["c"]): v[idx[i]] = c
        return v
    hz = lambda r, p: r["pools"][p]["drive_spikes"] / r["pools"][p]["n"]
    late = lambda r, p: r["pools"][p]["bins"][2] / r["pools"][p]["n"] / 0.5
    out = {}
    L = ["# Model check K2: KC recruitment vs co-active glomeruli (+15 Hz per ORN, background 0 Hz, 5 seeds)", "",
         "| setting | cue | k | KC responders | KC eff frac | KC rise Hz | late PN / LN Hz | PN cells ≥5 Hz | MBON / PPL1 / PAM rise | top MBON/DAN types |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in man["groups"]:
        st = g["id"]; blank = by[(st, "blank")]; seeds = sorted(blank); B = {s: vec(blank[s]) for s in seeds}
        o = {"cond": {}, "overlap": {}}; sets = {}
        for c in conds[1:]:
            cid = c["id"]; fr, ef, kr, lp, ll, pnc, mb, pp, pa = [], [], [], [], [], [], [], [], []; sets[cid] = {}
            tys = defaultdict(list)
            for s in seeds:
                r = by[(st, cid)][s]; v = vec(r); e = np.maximum(0, v - B[s]); rs = (v - B[s]) > 3 * np.sqrt(B[s] + 1); sets[cid][s] = rs
                fr.append(rs.mean()); ef.append(e.sum() ** 2 / (e ** 2).sum() / len(kc) if (e ** 2).sum() else 0); kr.append(hz(r, "KC_all") - hz(blank[s], "KC_all"))
                lp.append(late(r, "PN_all")); ll.append(late(r, "LN_all")); pnc.append(sum(1 for x in r["sparse"]["PN"]["c"] if x >= 5))
                mb.append(hz(r, "MBON_all") - hz(blank[s], "MBON_all")); pp.append(hz(r, "PPL1_all") - hz(blank[s], "PPL1_all")); pa.append(hz(r, "PAM_all") - hz(blank[s], "PAM_all"))
                for t in man["mbon_types"] + man["dan_types"]:
                    if t in r["pools"]: tys[t].append(hz(r, t) - hz(blank[s], t))
            top = sorted(((t, np.mean(v)) for t, v in tys.items()), key=lambda x: -x[1])[:4]
            o["cond"][cid] = dict(k=c["meta"]["k"], kc_frac=float(np.mean(fr)), kc_eff=float(np.mean(ef)), kc_rise=float(np.mean(kr)), late_pn=float(np.mean(lp)), late_ln=float(np.mean(ll)),
                                  pn_cells=float(np.mean(pnc)), mbon=float(np.mean(mb)), ppl1=float(np.mean(pp)), pam=float(np.mean(pa)), top=[(t, float(v)) for t, v in top])
            q = o["cond"][cid]
            L.append(f"| {st} | {cid} | {q['k']} | {100*q['kc_frac']:.1f}% | {q['kc_eff']:.3f} | {q['kc_rise']:.2f} | {q['late_pn']:.1f} / {q['late_ln']:.1f} | {q['pn_cells']:.0f} | "
                     f"{q['mbon']:.1f} / {q['ppl1']:.1f} / {q['pam']:.1f} | {', '.join(f'{t} {v:.0f}' for t, v in top)} |")
        for k in (1, 2, 4, 8, 16):
            ids = [c["id"] for c in conds if c["meta"].get("kind") == "random" and c["meta"]["k"] == k]
            js = [float((sets[a][s] & sets[b][s]).sum() / max(1, (sets[a][s] | sets[b][s]).sum())) for a, b in itertools.combinations(ids, 2) for s in seeds if (sets[a][s] | sets[b][s]).sum()]
            o["overlap"][k] = float(np.mean(js)) if js else None
        out[st] = o
    L += ["", "## KC pattern overlap between different random odours of the same k (mean pairwise Jaccard of responder sets)", "", "| setting | k=1 | 2 | 4 | 8 | 16 |", "|---|---|---|---|---|---|"]
    for st, o in out.items():
        L.append(f"| {st} | " + " | ".join("—" if o["overlap"][k] is None else f"{o['overlap'][k]:.2f}" for k in (1, 2, 4, 8, 16)) + " |")
    (root / f"summary_{stage}.json").write_text(json.dumps(out, indent=1)); rep = "\n".join(L) + "\n"; (root / f"report_{stage}.md").write_text(rep); print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:3])
