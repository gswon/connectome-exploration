"""Model check H (hunger state) and O (odour decoding). Exploratory.
H: per model x octopamine state x cue, paired blank-subtracted rises (10 seeds); state effect = starved minus fed at the same seed, 95% t CI; blank rates.
O: per model, blank-subtracted per-cell counts (same seed) for 12 odours x 20 trials; leave-one-trial-out nearest-centroid (Pearson correlation)
   decoding accuracy from PN (686 cells), KC (4064) and KC subsampled to 686 cells (10 draws); centroid-pair correlation (separability).
    /opt/anaconda3/bin/python scripts/34_modelcheck_H_O_stats.py results/lesion/modelcheck H|O
"""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0; return m, m - h, m + h


def load(root, st):
    recs = [json.loads(l) for p in sorted((root / "runs").glob(f"{st}_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in recs: by[(r["method"], r["stim"])][r["seed"]] = r
    return recs, by


def H(root):
    man = json.loads((root / "manifest/mc_H.json").read_text()); recs, by = load(root, "H")
    hz = lambda r, t: r["pools"][t]["drive_spikes"] / r["pools"][t]["n"]
    f = lambda c: f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]"
    cues = [c["id"] for c in man["groups"][0]["conditions"]][1:]
    L = ["# Model check H: hunger state (static octopamine release), background 0 Hz, 10 seeds", "", "## Blank (spontaneous) rates", "",
         "| group | OA cells Hz | IPC Hz | MN9 Hz | leg Hz | PAM Hz | PPL1 Hz | MBON Hz |", "|---|---|---|---|---|---|---|---|"]
    for g in man["groups"]:
        b = by[(g["id"], "blank")]; m = lambda t: np.mean([hz(r, t) for r in b.values()])
        L.append(f"| {g['id']} | {m('OA_all'):.1f} | {m('IPC'):.1f} | {m('MN9'):.1f} | {m('leg'):.2f} | {m('PAM_all'):.2f} | {m('PPL1_all'):.1f} | {m('MBON_all'):.1f} |")
    L += ["", "## Cue responses (rise over own blank) and state effect (state minus fed, same seed)", "",
          "| model | cue | readout | fed | akhr7 − fed | akhr12 − fed | allOA12 − fed |", "|---|---|---|---|---|---|---|"]
    for mid in ("intact", "candA"):
        for cue in cues:
            for t in ("MN9", "PAM_all", "PPL1_all", "MBON_all", "leg", "KC_all"):
                rise = {}
                for sid in ("fed", "akhr7", "akhr12", "allOA12"):
                    gid = f"{mid}|{sid}"; b = by[(gid, "blank")]; c = by[(gid, cue)]; seeds = sorted(b)
                    rise[sid] = np.array([hz(c[s], t) - hz(b[s], t) for s in seeds])
                if max(abs(rise["fed"].mean()), abs(rise["allOA12"].mean())) < 0.5: continue
                L.append(f"| {mid} | {cue} | {t} | {rise['fed'].mean():.1f} | " + " | ".join(f(ci(rise[s] - rise['fed'])) for s in ("akhr7", "akhr12", "allOA12")) + " |")
    rep = "\n".join(L) + "\n"; (root / "report_H.md").write_text(rep); print(rep)


def O(root):
    man = json.loads((root / "manifest/mc_O.json").read_text()); recs, by = load(root, "O")
    rng = np.random.default_rng(7)
    L = ["# Model check O: odour identity decoding (12 random 4-glomerulus odours, 20 trials, blank-subtracted per-cell counts)", "",
         "Chance = 8.3%. Nearest centroid by Pearson correlation, leave-one-trial-out. KC686 = KCs subsampled to the PN count (10 draws).", "",
         "| model | PN acc | KC acc | KC686 acc | PN centroid corr (mean off-diag) | KC centroid corr | KC responders per odour | KC trial reliability (corr to own centroid) | Poisson readout PN / KC (1 s) | Poisson PN / KC (100 ms) |", "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for g in man["groups"]:
        gid = g["id"]; cells = {k: man["readout"]["sparse_cells"][k] for k in ("PN", "KC")}
        X = {}; raw = {}
        for k, cl in cells.items():
            ix = {c: j for j, c in enumerate(cl)}; seeds = sorted(by[(gid, "blank")])
            def vec(r):
                v = np.zeros(len(cl)); s = r["sparse"][k]
                for i, c in zip(s["i"], s["c"]): v[ix[i]] = c
                return v
            arr = np.zeros((12, len(seeds), len(cl))); ra = np.zeros((12, len(seeds), len(cl))); bl = np.zeros((len(seeds), len(cl)))
            for j, sd in enumerate(seeds): bl[j] = vec(by[(gid, "blank")][sd])
            for o in range(12):
                for j, sd in enumerate(seeds): ra[o, j] = vec(by[(gid, f"od{o}")][sd]); arr[o, j] = ra[o, j] - bl[j]
            X[k] = arr; raw[k] = (ra, bl)
        def decode(A):
            nO, nT, _ = A.shape; ok = 0; tot = 0
            for t in range(nT):
                cen = np.stack([np.delete(A[o], t, axis=0).mean(0) for o in range(nO)])
                for o in range(nO):
                    x = A[o, t]; cs = [np.corrcoef(x, c)[0, 1] if x.std() > 0 and c.std() > 0 else -2 for c in cen]
                    ok += int(np.argmax(cs) == o); tot += 1
            return ok / tot
        def cencorr(A):
            cen = A.mean(1); C = np.corrcoef(cen); return float(C[~np.eye(len(C), dtype=bool)].mean())
        pn, kc = decode(X["PN"]), decode(X["KC"])
        # readout-noise robustness: single trials re-drawn as Poisson(count) for odour and blank (counts as means), decoded against noise-free centroids
        R = {k: (raw[k]) for k in raw}
        def pdecode(k, reps=3):
            A, Bk = R[k]; nO, nT, _ = A.shape; ok = tot = 0
            cen = (A - Bk[None]).mean(1)
            for _ in range(reps):
                for o in range(nO):
                    for t in range(nT):
                        x = rng.poisson(A[o, t]) - rng.poisson(Bk[t]); cs = [np.corrcoef(x, c)[0, 1] if x.std() > 0 and c.std() > 0 else -2 for c in cen]
                        ok += int(np.argmax(cs) == o); tot += 1
            return ok / tot
        def pdecode_scaled(k, f, reps=2):   # counts scaled to a 1/f-length readout window before Poisson re-draw
            A, Bk = R[k]; A = A / f; Bk = Bk / f; nO, nT, _ = A.shape; ok = tot = 0; cen = (A - Bk[None]).mean(1)
            for _ in range(reps):
                for o in range(nO):
                    for t in range(nT):
                        x = rng.poisson(A[o, t]) - rng.poisson(Bk[t]); cs = [np.corrcoef(x, c)[0, 1] if x.std() > 0 and c.std() > 0 else -2 for c in cen]
                        ok += int(np.argmax(cs) == o); tot += 1
            return ok / tot
        ppn, pkc, pkc10 = pdecode("PN"), pdecode("KC"), pdecode_scaled("KC", 10)
        ppn10 = pdecode_scaled("PN", 10)
        sub = [decode(X["KC"][:, :, rng.choice(X["KC"].shape[2], X["PN"].shape[2], replace=False)]) for _ in range(10)]
        resp = float(np.mean([(X["KC"][o].mean(0) > 0.5).sum() for o in range(12)]))
        rel = float(np.mean([np.corrcoef(X["KC"][o, t], X["KC"][o].mean(0))[0, 1] for o in range(12) for t in range(X["KC"].shape[1]) if X["KC"][o, t].std() > 0] or [float("nan")]))
        out[gid] = dict(pn=pn, kc=kc, kc686=float(np.mean(sub)), pn_cc=cencorr(X["PN"]), kc_cc=cencorr(X["KC"]), kc_resp=resp, kc_rel=rel, ppn=ppn, pkc=pkc, ppn10=ppn10, pkc10=pkc10)
        q = out[gid]
        L.append(f"| {gid} | {100*q['pn']:.0f}% | {100*q['kc']:.0f}% | {100*q['kc686']:.0f}% | {q['pn_cc']:.2f} | {q['kc_cc']:.2f} | {q['kc_resp']:.0f} | {q['kc_rel']:.2f} | {100*q['ppn']:.0f}% / {100*q['pkc']:.0f}% | {100*q['ppn10']:.0f}% / {100*q['pkc10']:.0f}% |")
    (root / "summary_O.json").write_text(json.dumps(out, indent=1)); rep = "\n".join(L) + "\n"; (root / "report_O.md").write_text(rep); print(rep)


if __name__ == "__main__":
    {"H": H, "O": O}[sys.argv[2]](Path(sys.argv[1]))
