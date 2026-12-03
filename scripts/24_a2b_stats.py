"""A2b diagnostics statistics (.conn-agents/tasks/phaseA2b-plan.md v2): 0a baseline audit, 0b cut diagnostics, 0c selectivity gate.

    /opt/anaconda3/bin/python scripts/24_a2b_stats.py results/lesion/a2b
Writes report_a2b.md and summary_a2b.json. Rates are per cell, drive window (1 s); rest window 0.5 s.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

TARGETS = {"DM1": ["DM1_lPN"], "VA2": ["VA2_adPN"], "DM1VA2": ["DM1_lPN", "VA2_adPN"], "CO2": ["V_ilPN", "V_l2PN"], "GEOSMIN": ["DA2_lPN"]}
APPETITIVE, AVERSIVE = ("DM1", "VA2", "DM1VA2"), ("CO2", "GEOSMIN")


def f(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def hz(r, p):
    q = r["pools"][p]
    return q["drive_spikes"] / q["n"]


def load(root, exp):
    out = []
    for p in sorted((root / "runs").glob("*.ndjson")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["exp"] == exp:
                    out.append(r)
    return out


KEYS = ["ALLN_all", "KC_all", "PPL1_all", "PAM_all", "MBON_all", "MN9", "DNp01"]


def summarise(rs, pn_types):
    m = {k: float(np.mean([hz(r, k) for r in rs])) for k in KEYS}
    m["PN_mean"] = float(np.mean([np.mean([hz(r, k) for k in pn_types]) for r in rs]))
    for k in ("DM1_lPN", "VA2_adPN", "V_ilPN", "V_l2PN", "DA2_lPN"):
        m[k] = float(np.mean([hz(r, k) for r in rs]))
    m["global"] = float(np.mean([r["global_fixed"]["drive_spikes"] for r in rs]))
    return m


def onset(rs, pool, thr=20.0):
    """first 50 ms bin (ms) where the pool's mean rate per cell exceeds thr Hz, averaged over seeds"""
    t = []
    for r in rs:
        b = r["pools"][pool].get("bins")
        if not b:
            return None
        n = r["pools"][pool]["n"]; w = 1000 / len(b)
        idx = next((i for i, v in enumerate(b) if v / n / (w / 1000) > thr), None)
        t.append(np.nan if idx is None else idx * w)
    return float(np.nanmean(t)) if np.isfinite(np.nanmean(t)) else None


def main(root: Path):
    out = {}
    a = load(root, "A2b0a")
    pn = a[0]["pools"] and [k for k in a[0]["pools"] if k.endswith("PN")]
    by = defaultdict(list)
    for r in a:
        by[r["method"]].append(r)
    out["0a"] = {g: summarise(rs, pn) for g, rs in sorted(by.items(), key=lambda kv: int(kv[0][2:]))}
    b = load(root, "A2b0b")
    if b:
        bb = defaultdict(list)
        for r in b:
            bb[(r["method"], r["stim"])].append(r)
        out["0b"] = {f"{g}|{c}": {**summarise(rs, pn), "onset_ALLN_ms": onset(rs, "ALLN_all"), "onset_DM1PN_ms": onset(rs, "DM1_lPN")}
                     for (g, c), rs in sorted(bb.items())}
    c = load(root, "A2b0c")
    if c:
        cc = defaultdict(dict)
        for r in c:
            cc[r["stim"]][r["seed"]] = r
        blank = cc["blank"]; seeds = sorted(blank)
        rows, best = [], {}
        for cid in sorted(k for k in cc if k != "blank"):
            cue, inc = cid.split("+"); tg = TARGETS[cue]
            d = lambda k: np.array([hz(cc[cid][s], k) - hz(blank[s], k) for s in seeds])
            own = np.mean([d(k) for k in tg], axis=0)          # per seed, mean over the cue's targets
            se = own.std(ddof=1) / np.sqrt(len(own)); lo = own.mean() - stats.t.ppf(0.975, len(own) - 1) * se
            each_own = {k: float(d(k).mean()) for k in tg}
            others = {k: float(d(k).mean()) for k in pn if k not in tg}
            oth_pos = max(max(others.values()), 0.0)
            frac = float(np.mean([v > 5 for v in others.values()]))
            g = float(np.mean([cc[cid][s]["global_fixed"]["drive_spikes"] - blank[s]["global_fixed"]["drive_spikes"] for s in seeds]))
            ok = all(v >= 10 for v in each_own.values()) and lo > 0 and oth_pos < 0.2 * min(each_own.values()) and frac < 0.10 and g < 50000
            top = sorted(others.items(), key=lambda kv: -kv[1])[:3]
            rows.append({"cue": cue, "inc": int(inc), "own": each_own, "own_ci_low": float(lo), "max_other": oth_pos, "frac_other_gt5": frac, "global_extra": g, "selective": bool(ok), "top_other": top})
            if ok:
                best[cue] = max(best.get(cue, 0), int(inc))
        stage1 = any(k in best for k in APPETITIVE) and any(k in best for k in AVERSIVE)
        out["0c"] = {"rows": rows, "selective_dose": best, "stage1_allowed": stage1}
    out = clean(out)
    (root / "summary_a2b.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    rep = report(out)
    (root / "report_a2b.md").write_text(rep)
    print(rep)


def report(o):
    L = ["# A2b diagnostics", "", "## 0a baseline audit (blank; drive-window Hz per cell; 5 seeds)", "",
         "| ORN background | DM1_lPN | VA2_adPN | V_ilPN | V_l2PN | DA2_lPN | mean of 47 PN | AL local neurons | KC | PPL1 | PAM | MBON | MN9 | brain-wide spikes |", "|---|" + "---|" * 13]
    for g, m in o["0a"].items():
        L.append(f"| {g[2:]} Hz | " + " | ".join(f(m[k]) for k in ("DM1_lPN", "VA2_adPN", "V_ilPN", "V_l2PN", "DA2_lPN", "PN_mean", "ALLN_all", "KC_all", "PPL1_all", "PAM_all", "MBON_all", "MN9")) + f" | {f(m['global'], 0)} |")
    if "0b" in o:
        L += ["", "## 0b cut diagnostics (Hz per cell; fresh seeds 1121–1125)", "",
              "| background | cut | cue | DM1_lPN | V_ilPN | mean PN | AL LNs | KC | PPL1 | PAM | MBON | MN9 | brain-wide | LN onset ms |", "|---|---|---|" + "---|" * 11]
        for k, m in o["0b"].items():
            g, cut, cue = k.split("|")
            L.append(f"| {g[2:]} Hz | {cut} | {cue} | " + " | ".join(f(m[x]) for x in ("DM1_lPN", "V_ilPN", "PN_mean", "ALLN_all", "KC_all", "PPL1_all", "PAM_all", "MBON_all", "MN9")) +
                     f" | {f(m['global'], 0)} | {f(m['onset_ALLN_ms'], 0)} |")
    if "0c" in o:
        z = o["0c"]
        L += ["", "## 0c selectivity map (rise over paired blank, Hz per cell; frozen gate)", "",
              "| cue | + Hz | own target rise | own 95% CI low | max other PN rise | share of other PNs > 5 Hz | brain-wide extra | selective | largest other PNs |", "|---|---|---|---|---|---|---|---|---|"]
        for r in z["rows"]:
            L.append(f"| {r['cue']} | {r['inc']} | " + ", ".join(f"{k} {f(v)}" for k, v in r["own"].items()) + f" | {f(r['own_ci_low'])} | {f(r['max_other'])} | {f(100 * r['frac_other_gt5'], 0)}% | {f(r['global_extra'], 0)} | "
                     f"{'yes' if r['selective'] else 'no'} | " + ", ".join(f"{k} {v:.0f}" for k, v in r["top_other"]) + " |")
        L += ["", f"Highest selective increment per cue: {z['selective_dose'] or 'none'}. Stage 1 allowed (≥ 1 appetitive and ≥ 1 aversive selective cue): **{z['stage1_allowed']}**."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(Path(sys.argv[1]))
