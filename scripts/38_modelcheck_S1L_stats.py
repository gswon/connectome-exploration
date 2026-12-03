"""S1L: excitatory-LN assembly persistence vs gEL (exc LN -> LN gain) on gE 0.1. Late = last second of 2 s. LN persistence = late exc-LN mean > 20 Hz;
PN ignition = late all-PN mean > 20 Hz. Counts over 10 seeds; also the DM1 PN response to the pulse (first 100 ms) and late PPL1.
    /opt/anaconda3/bin/python scripts/38_modelcheck_S1L_stats.py results/lesion/modelcheck
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]); man = json.loads((root / "manifest/mc_S1L.json").read_text())
by = defaultdict(list)
for p in (root / "runs").glob("S1L_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])].append(r)
rate = lambda r, p, b, d: r["pools"][p]["bins"][b] / r["pools"][p]["n"] / d
L = ["# S1L: excitatory LN assembly vs exc LN -> LN gain (gE 0.1; 2 s, last second; 10 seeds)", "", "| setting | bg | challenge | LN-exc persistent / n | late LN-exc Hz | PN ignited / n | DM1 PN first 100 ms | late PPL1 | late MBON |", "|---|---|---|---|---|---|---|---|---|"]
for g in man["groups"]:
    for c in g["conditions"]:
        rs = by[(g["id"], c["id"])]; ln = [rate(r, "LN_exc", 2, 1) for r in rs]; pn = [rate(r, "PN_all", 2, 1) for r in rs]
        L.append(f"| {g['meta']['setting']} | {g['meta']['background_hz']} | {c['meta']['challenge']} | {sum(x > 20 for x in ln)}/{len(rs)} | {np.mean(ln):.1f} | {sum(x > 20 for x in pn)}/{len(rs)} | "
                 f"{np.mean([rate(r, 'DM1_lPN', 0, 0.1) for r in rs]):.0f} | {np.mean([rate(r, 'PPL1_all', 2, 1) for r in rs]):.1f} | {np.mean([rate(r, 'MBON_all', 2, 1) for r in rs]):.1f} |")
rep = "\n".join(L) + "\n"; (root / "report_S1L.md").write_text(rep); print(rep)
