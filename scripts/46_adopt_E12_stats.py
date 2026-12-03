"""Adoption review E1/E2 (reported, not gated; .conn-agents/tasks/adoption-review-plan.md R0a).
E1: fresh panel 3000-3011, bg 6: v1 and v2 scores and term vectors, paired differences N1 - intact, N1 - control, control - intact.
E2: model x background (0, 1, 6) raw benchmarks with the AL state each benchmark ran in, and the interaction
    (N1 - intact at 6) - (N1 - intact at 0), paired by seed ("background dependence"; no causal masking claim).
Gain on/off: N1 parameters without N1 gains, control parameters with N1 gains, at bg 0 and 6.
Inference is conditional on the frozen artifacts. Input: calib_adopt/<config>_s<seed>.json from manifest/adopt_E12_cfgs.json.

    /opt/anaconda3/bin/python scripts/46_adopt_E12_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

root = Path(sys.argv[1])
N1, CTRL = "refitv2_N1_r3_mu", "refitv2_none_mu"
cfgs = json.loads((root / "manifest/adopt_E12_cfgs.json").read_text()); SEEDS = list(range(3000, 3012))
R = {}
for name in cfgs:
    for s in SEEDS:
        p = root / "calib_adopt" / f"{name}_s{s}.json"
        assert p.exists(), f"missing {p.name}"
        t = p.read_text(); o = json.JSONDecoder().raw_decode(t[t.index("{"):])[0]
        assert o.get("bgOrn") == cfgs[name]["bgOrn"], f"{p.name}: bgOrn {o.get('bgOrn')} != config {cfgs[name]['bgOrn']}"
        R[(name, s)] = o
assert len(R) == len(cfgs) * len(SEEDS)


def tci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h


f = lambda c, nd=3: f"{c[0]:+.{nd}f} [{c[1]:+.{nd}f}, {c[2]:+.{nd}f}]"
v = lambda name, key: np.array([R[(name, s)]["terms"][key] if key in R[(name, s)]["terms"] else R[(name, s)][key] for s in SEEDS], float)
raw = lambda name, key: np.array([R[(name, s)][key] for s in SEEDS], float)   # top-level benchmark, never the score term (R2 #3)
TERMS = list(R[(f"intact@bg6", SEEDS[0])]["terms"].keys())
L = ["# Adoption review E1/E2 (calibration, fresh panel 3000-3011; reported, not gated)", ""]

# ---- E1
L += ["## E1: bg 6 (the calibration protocol)", "", "| quantity | intact | N1 (r3) | control | N1 − intact | N1 − control | control − intact |", "|---|---|---|---|---|---|---|"]
for key in ["score_v1", "score", *TERMS]:
    a, b, c = (v(f"{m}@bg6", key) for m in ("intact", N1, CTRL))
    L.append(f"| {key}{' (v2)' if key == 'score' else ''} | {a.mean():.3f} | {b.mean():.3f} | {c.mean():.3f} | {f(tci(b - a))} | {f(tci(b - c))} | {f(tci(c - a))} |")
L += ["", "Trade-off: the v2 difference equals (18.5·Δv1 + 2·ΔnoPersist)/20.5; both components are listed above.", ""]

# ---- E2
BENCH = ["sugarMN9ev", "sugarMDN", "flowGF", "loomGF", "loomTO", "kcEff", "kcFrac", "kcJaccard", "dm1PN", "pnFrac", "baseMN9", "baseActive", "basePN", "tarsalMN9ev", "sugarFwd", "baseFwd"]
L += ["## E2: background dependence (raw benchmarks; mean over 12 seeds)", "", "flowGF / loomGF are spikes per GF neuron over the 400 ms stimulus (Hz = value / 0.4); dm1PN is the raw evoked DM1_lPN rate (Hz).", "", "| model | bg | v1 | v2 | " + " | ".join(BENCH) + " |", "|---" * (4 + len(BENCH)) + "|"]
for m in ("intact", N1, CTRL):
    for bg in (0, 1, 6):
        n = f"{m}@bg{bg}"
        L.append(f"| {m} | {bg} | {v(n, 'score_v1').mean():.3f} | {v(n, 'score').mean():.3f} | " + " | ".join(f"{raw(n, k).mean():.3g}" for k in BENCH) + " |")
L += ["", "### AL state during the logged benchmark runs (feeding, olfactory, visual; not the photoreceptor or DNg100 blocks): mean late-100-ms ALPN / exc-ALLN Hz over seeds; 'ORN@bg' = the all-ORN background of that row", "", "| model | bg | " + " | ".join(a["label"].replace("@6", "@bg").replace("3044@bg", "ORN@bg") for a in R[("intact@bg6", SEEDS[0])]["alState"]) + " |",
      "|---" * (2 + len(R[("intact@bg6", SEEDS[0])]["alState"])) + "|"]
for m in ("intact", N1, CTRL):
    for bg in (0, 1, 6):
        n = f"{m}@bg{bg}"; k = len(R[(n, SEEDS[0])]["alState"])
        L.append(f"| {m} | {bg} | " + " | ".join(f"{np.mean([R[(n, s)]['alState'][i]['pnLate'] for s in SEEDS]):.0f} / {np.mean([R[(n, s)]['alState'][i]['elnLate'] for s in SEEDS]):.0f}" for i in range(k)) + " |")
L += ["", "### Interaction: (N1 − intact at bg 6) − (N1 − intact at bg 0), paired by seed", "", "| quantity | N1 − intact at 0 | N1 − intact at 6 | interaction |", "|---|---|---|---|"]
for key in ["score_v1", "score", "noMDN", "noFalseAlarm", "kcSparse", "sugarMDN", "flowGF", "kcEff"]:
    d0 = v(f"{N1}@bg0", key) - v("intact@bg0", key); d6 = v(f"{N1}@bg6", key) - v("intact@bg6", key)
    L.append(f"| {key} | {f(tci(d0))} | {f(tci(d6))} | {f(tci(d6 - d0))} |")

# ---- gain on/off
L += ["", "## Gain on/off (same parameters; separates N1's edge change from the refit)", "", "| comparison | bg | Δv1 | Δv2 | ΔnoMDN | ΔnoFalseAlarm | ΔkcSparse | ΔnoPersist |", "|---|---|---|---|---|---|---|---|"]
for lab, on, off in ((f"N1 params: gains on − off", N1, f"{N1}_nogain"), (f"control params: N1 gains on − off", f"{CTRL}_N1gain", CTRL)):
    for bg in (0, 6):
        d = lambda k: tci(v(f"{on}@bg{bg}", k) - v(f"{off}@bg{bg}", k))
        L.append(f"| {lab} | {bg} | {f(d('score_v1'))} | {f(d('score'))} | {f(d('noMDN'))} | {f(d('noFalseAlarm'))} | {f(d('kcSparse'))} | {f(d('noPersist'))} |")
rep = "\n".join(L) + "\n"; (root / "report_adopt_E12.md").write_text(rep); print(rep)
