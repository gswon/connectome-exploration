"""LW: final candidate, 10 s windows, 30 seeds; last second (9-10 s) rates and incidence (> 20 Hz) for PN, LN-exc, DLMn, FR1, SLP314; PPL1 mean.
    /opt/anaconda3/bin/python scripts/45_modelcheck_LW_stats.py results/lesion/modelcheck
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta
root = Path(sys.argv[1]); man = json.loads((root / "manifest/mc_LW.json").read_text())
by = defaultdict(list)
for p in (root / "runs").glob("LW_task_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])].append(r)
rate = lambda r, p: r["pools"][p]["bins"][3] / r["pools"][p]["n"]
hi = lambda k, n: 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
L = ["# LW: final candidate, 10 s windows, last second, 30 seeds", "", "| bg | challenge | n | PN > 20 Hz | LN-exc > 20 Hz (95% upper) | DLMn > 20 Hz | FR1 > 20 Hz | SLP314 > 20 Hz | mean PN / LN-exc / DLMn / FR1 / PPL1 |", "|---|---|---|---|---|---|---|---|---|"]
for g in man["groups"]:
    for c in g["conditions"]:
        rs = by[(g["id"], c["id"])]; n = len(rs); k = lambda p: sum(rate(r, p) > 20 for r in rs)
        L.append(f"| {g['id'].split('|')[1]} | {c['id']} | {n} | {k('PN_all')}/{n} | {k('LN_exc')}/{n} ({hi(k('LN_exc'), n):.2f}) | {k('DLMn')}/{n} | {k('FR1')}/{n} | {k('SLP314')}/{n} | "
                 + " / ".join(f"{np.mean([rate(r, p) for r in rs]):.1f}" for p in ("PN_all", "LN_exc", "DLMn", "FR1", "PPL1_all")) + " |")
rep = "\n".join(L) + "\n"; (root / "report_LW.md").write_text(rep); print(rep)
