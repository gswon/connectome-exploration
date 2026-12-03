"""Adoption review E3: decision-1 gates 1-5 for the selected N1 model, exactly as frozen in .conn-agents/tasks/adoption-review-plan.md
(R0a), plus the defect ledger. Manifests mc_AS05 / mc_AS025 (stability), mc_AB05 / mc_AB025 (battery), mc_AK (KC), mc_AL (lesions).
Every stage must be complete: exact record count, unique (group, condition, seed) keys; otherwise the script aborts.
A gate that cannot be evaluated counts as a fail.

    /opt/anaconda3/bin/python scripts/47_adopt_E3_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

N1, CTRL, ALL3 = "refitv2_N1_r3_mu", "refitv2_none_mu", ("intact", "refitv2_N1_r3_mu", "refitv2_none_mu")
root = Path(sys.argv[1])


def load(stage):
    man = json.loads((root / f"manifest/mc_{stage}.json").read_text())
    by, seen = defaultdict(dict), set()
    for p in sorted((root / "runs").glob(f"{stage}_task_*.ndjson")):
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l); key = (r["method"], r["stim"], r["seed"])
            assert key not in seen, f"{stage}: duplicate record {key}"
            seen.add(key); by[(r["method"], r["stim"])][r["seed"]] = r
    exp = {(g["id"], c["id"], s) for g in man["groups"] for c in g["conditions"] for s in man["seeds"]}
    assert seen == exp, f"{stage}: {len(seen)} records, expected {len(exp)}; missing {len(exp - seen)}, unexpected {len(seen - exp)}"
    return man, by


def tci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h


hz = lambda r, p: r["pools"][p]["drive_spikes"] / r["pools"][p]["n"] / (r["_drive_s"])
late = lambda r, p: r["pools"][p]["bins"][3] / r["pools"][p]["n"]          # 9-10 s bin, 1 s wide -> Hz
from scipy.stats import beta as _beta
up1 = lambda k, n: 1.0 if k == n else float(_beta.ppf(0.95, k + 1, n - k))   # one-sided 95% Clopper-Pearson upper bound for k/n
fmt = lambda c, nd=1: f"{c[0]:.{nd}f} [{c[1]:.{nd}f}, {c[2]:.{nd}f}]"
gates, L = {}, []


def drive_s(man):
    w = man.get("windows_ms") or {"drive": [700, 1700]}; return (w["drive"][1] - w["drive"][0]) / 1000


# ---------------------------------------------------------------- gate 1: stability
L += ["# Adoption review E3 (decision 1 gates; frozen contract R0a)", "", "## Gate 1: stability (10 s, last second, 60 seeds)", "",
      "| dt | model | protocol | n | (a) PN > 20 | (b) LN-exc > 20 | (c) AL type > 40 | any event | 95% upper | late PN / LN-exc Hz | DLMn > 20 (Hz) | FR1 > 20 (Hz) | SLP314 > 20 |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
g1 = True
for stage, dt in (("AS05", 0.5), ("AS025", 0.25)):
    man, by = load(stage); types = man["al_types"]
    for g in man["groups"]:
        for c in g["conditions"]:
            rs = [by[(g["id"], c["id"])][s] for s in man["seeds"]]; n = len(rs); gl = c["meta"]["gated_ln"]
            a = [late(r, "PN_all") > 20 for r in rs]
            b = [gl and late(r, "LN_exc") > 20 for r in rs]
            cc = [gl and any(late(r, t) > 40 for t in types) for r in rs]
            ev = sum(x or y or z for x, y, z in zip(a, b, cc))
            if g["meta"]["model"] == N1 and ev > 0:
                g1 = False
            k = lambda p: sum(late(r, p) > 20 for r in rs); m = lambda p: np.mean([late(r, p) for r in rs])
            L.append(f"| {dt} | {g['meta']['model']} | {c['meta']['protocol']} | {n} | {sum(a)} | {sum(b) if gl else '—'} | {sum(cc) if gl else '—'} | {ev} | {up1(ev, n):.3f} | "
                     f"{m('PN_all'):.1f} / {m('LN_exc'):.1f} | {k('DLMn')} ({m('DLMn'):.0f}) | {k('FR1')} ({m('FR1'):.0f}) | {k('SLP314')} |")
gates["1_stability"] = g1
L += ["", f"Gate 1 ({N1}, every protocol at dt 0.5 and 0.25, 0/60 events): **{'PASS' if g1 else 'FAIL'}**", ""]

# ---------------------------------------------------------------- gates 2-3: response floors, selectivity
FLOORS = [("sugar100", "MN9", 10), ("loom100", "DNp01", 20), ("dng100", "leg", 5), ("mdn100", "leg_T3", 5), ("DM1+15", "DM1_lPN", 10)]
G2L, G3L = ["## Gate 2: response floors (B0, 12 seeds, paired blank-subtracted; lower 95% bound must exceed the floor)", "",
      "| dt | model | test | rise [95% CI] | floor | pass |", "|---|---|---|---|---|---|"], []
g2 = True; ledger = {}
for stage, dt in (("AB05", 0.5), ("AB025", 0.25)):
    man, by = load(stage); ds = drive_s(man)
    for v in by.values():
        for r in v.values():
            r["_drive_s"] = ds
    rise = lambda mid, cue, p: np.array([hz(by[(mid, cue)][s], p) - hz(by[(mid, "blank")][s], p) for s in man["seeds"]])
    contrast = lambda mid: rise(mid, "mdn100", "leg_T3") - rise(mid, "mdn100", "leg_T1")
    ref = contrast("intact").mean()
    for mid in man["models"]:
        for cue, p, fl in FLOORS:
            c = tci(rise(mid, cue, p)); ok = c[1] > fl
            if mid == N1 and not ok:
                g2 = False
            G2L.append(f"| {dt} | {mid} | {cue}→{p} | {fmt(c)} | {fl} | {'yes' if ok else '**no**'} |")
        c = tci(contrast(mid)); ok = c[1] > 0.5 * ref
        if mid == N1 and not ok:
            g2 = False
        G2L.append(f"| {dt} | {mid} | MDN T3 − T1 | {fmt(c)} | 0.5 × intact {ref:.1f} = {0.5 * ref:.1f} | {'yes' if ok else '**no**'} |")
        if dt == 0.5:
            ledger[mid] = {"legsugar→MDN": tci(rise(mid, "legsugar150", "MDN")), "labellar sugar→PPL1": tci(rise(mid, "sugar100", "PPL1_all")),
                           "labellar sugar→PAM": tci(rise(mid, "sugar100", "PAM_all")), "bitter→MN9": tci(rise(mid, "bitter100", "MN9"))}
    if stage == "AB05":   # gate 3: A2b selectivity on the two frozen cue/doses
        PN, TG = man["pn_types"], man["targets"]
        G3L += ["## Gate 3: selectivity (A2b gate, B0, 12 seeds; both frozen cue/doses must pass)", "",
              "| model | cue | own rise (each) | 95% lower (own mean) | largest other PN (rise) | share others > 5 Hz | brain-wide extra | pass |", "|---|---|---|---|---|---|---|---|"]
        g3 = True
        for mid in man["models"]:
            for cue, tg in TG.items():
                own_each = {k: float(rise(mid, cue, k).mean()) for k in tg}
                own = np.mean([rise(mid, cue, k) for k in tg], axis=0); lo = tci(own)[1]
                others = {k: float(rise(mid, cue, k).mean()) for k in PN if k not in tg}
                mx = max(max(others.values()), 0.0); top = max(others, key=others.get); frac = float(np.mean([v > 5 for v in others.values()]))
                gx = float(np.mean([by[(mid, cue)][s]["global_fixed"]["drive_spikes"] - by[(mid, "blank")][s]["global_fixed"]["drive_spikes"] for s in man["seeds"]]))
                ok = all(v >= 10 for v in own_each.values()) and lo > 0 and mx < 0.2 * min(own_each.values()) and frac < 0.10 and gx < 50000
                if mid == N1 and not ok:
                    g3 = False
                G3L.append(f"| {mid} | {cue} | {', '.join(f'{k} {v:.1f}' for k, v in own_each.items())} | {lo:.1f} | {top} ({mx:.1f}) | {100 * frac:.0f}% | {gx:.0f} | {'yes' if ok else '**no**'} |")
        gates["3_selectivity"] = g3
        G3L += ["", f"Gate 3 ({N1}): **{'PASS' if g3 else 'FAIL'}**", ""]
gates["2_floors"] = g2
L += G2L + ["", f"Gate 2 ({N1}, dt 0.5 and 0.25): **{'PASS' if g2 else 'FAIL'}**", ""] + G3L

# ---------------------------------------------------------------- gate 4: KC
man, by = load("AK"); NKC = man["n_kc"]
L += ["## Gate 4: KC code (B0, +15 Hz/ORN, 400 ms, 12 seeds; responder = count − blank > 3√(blank+1))", "",
      "| model | food-like responders % [CI] | odour B % | odour C % | Jaccard food–B | food–C | B–C | APL rise (food) | pass |", "|---|---|---|---|---|---|---|---|---|"]
g4 = None
for mid in man["models"]:
    sets = {o: [] for o in ("food+15", "odB+15", "odC+15")}
    for s in man["seeds"]:
        bl = by[(mid, "blank")][s]["sparse"]["KC"]; b = dict(zip(bl["i"], bl["c"]))
        for o in sets:
            x = by[(mid, o)][s]["sparse"]["KC"]; sets[o].append({i for i, c in zip(x["i"], x["c"]) if c - b.get(i, 0) > 3 * math.sqrt(b.get(i, 0) + 1)})
    frac = {o: np.array([len(v) / NKC * 100 for v in sets[o]]) for o in sets}
    def jac(a, b):
        js = [len(x & y) / len(x | y) for x, y in zip(sets[a], sets[b]) if x | y]; return (float(np.mean(js)) if js else float("nan")), len(js)
    J = {(a, b): jac(a, b) for a, b in (("food+15", "odB+15"), ("food+15", "odC+15"), ("odB+15", "odC+15"))}
    cf = tci(frac["food+15"])
    ok = 2 <= cf[1] and cf[2] <= 20 and all(frac[o].mean() >= 1 for o in frac) and all(j < 0.3 and n == len(man["seeds"]) for j, n in J.values())
    apl = np.mean([by[(mid, "food+15")][s]["pools"]["APL"]["drive_spikes"] - by[(mid, "blank")][s]["pools"]["APL"]["drive_spikes"] for s in man["seeds"]]) / 0.4
    if mid == N1:
        g4 = ok
    L.append(f"| {mid} | {fmt(cf, 2)} | {frac['odB+15'].mean():.2f} | {frac['odC+15'].mean():.2f} | " + " | ".join(f"{j:.2f}" + ("" if n == len(man['seeds']) else f" (n={n})") for j, n in J.values())
             + f" | {apl:.0f} | {'yes' if ok else '**no**'} |")
gates["4_kc"] = bool(g4)
L += ["", f"Gate 4 ({N1}): **{'PASS' if g4 else 'FAIL'}** (Jaccard gated on the 12-seed mean; a seed with an empty union fails the gate)", ""]

# ---------------------------------------------------------------- gate 5: lesions
man, by = load("AL"); DNX = ("DNp02", "DNp04", "DNp11")
for v in by.values():
    for r in v.values():
        r["_drive_s"] = 1.0
gfr = lambda r: hz(r, "DNp01"); dnx = lambda r: sum(r["pools"][t]["drive_spikes"] for t in DNX) / sum(r["pools"][t]["n"] for t in DNX)
L += ["## Gate 5: lesions (ORN 6 Hz, loom_both, 12 seeds; evoked = loom − blank, paired vs L0)", "",
      "| model | L0 GF / DNX evoked | lesion | GF change % [CI] | DNX change % [CI] | pass |", "|---|---|---|---|---|---|"]
g5 = None
for mid in man["models"]:
    ev = lambda les, fn: np.array([fn(by[(f"{mid}|{les}", "loom_both")][s]) - fn(by[(f"{mid}|{les}", "blank")][s]) for s in man["seeds"]])
    G0, X0 = ev("L0", gfr), ev("L0", dnx); base_ok = tci(G0)[1] > 20 and tci(X0)[1] > 20
    pc = lambda d, b0: tuple(100 * v / b0.mean() for v in tci(d))
    res = {}
    for les in ("L3", "L4"):
        res[les] = (pc(ev(les, gfr) - G0, G0), pc(ev(les, dnx) - X0, X0))
    l4 = res["L4"][1][0] <= -90 and -10 <= res["L4"][0][1] and res["L4"][0][2] <= 10
    l3 = res["L3"][0][2] <= -20 and -10 <= res["L3"][1][1] and res["L3"][1][2] <= 10
    ok = base_ok and l3 and l4
    if mid == N1:
        g5 = ok
    for les in ("L3", "L4"):
        L.append(f"| {mid} | {G0.mean():.0f} / {X0.mean():.0f}{'' if base_ok else ' (below floor)'} | {les} | {fmt(res[les][0])} | {fmt(res[les][1])} | {'yes' if (l3 if les == 'L3' else l4) and base_ok else '**no**'} |")
gates["5_lesions"] = bool(g5)
L += ["", f"Gate 5 ({N1}): **{'PASS' if g5 else 'FAIL'}**", ""]

# ---------------------------------------------------------------- ledger + verdict
L += ["## Defect ledger (B0, dt 0.5, paired blank-subtracted Hz; not gated)", "", "| model | " + " | ".join(next(iter(ledger.values())).keys()) + " |", "|---" * (1 + len(next(iter(ledger.values())))) + "|"]
for mid, d in ledger.items():
    L.append(f"| {mid} | " + " | ".join(fmt(c) for c in d.values()) + " |")
L += ["", "DLMn / FR1 / SLP314 late activity per protocol: gate 1 table. Flow→GF: E1/E2 (calibration flowGF, spikes per GF neuron per 400 ms; Hz = /0.4).",
      "Hunger: not rerun in R1; F/F2 (report_F.md, report_F2.md) found no MN9 or PAM change under AKHR 12 Hz for intact and the N1 v2 refits (r3 included).", "",
      f"## Verdict for decision 1 ({N1}): **{'ALL GATES PASS' if all(gates.values()) else 'FAIL: ' + ', '.join(k for k, v in gates.items() if not v)}**", ""]
rep = "\n".join(L) + "\n"
(root / "report_adopt_E3.md").write_text(rep); (root / "summary_adopt_E3.json").write_text(json.dumps(gates, indent=1) + "\n"); print(rep)
