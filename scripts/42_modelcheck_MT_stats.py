"""MT: maintenance tests. Persistent state established by a 100 ms pulse; a path is cut at 1000 ms (late_gain); rates in 100-1000 ms (before the cut)
and 2000-3000 ms (1-2 s after the cut). 5 seeds; per-seed incidence of late activity > 20 Hz for the main readout of each part.
    /opt/anaconda3/bin/python scripts/42_modelcheck_MT_stats.py results/lesion/modelcheck
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]); man = json.loads((root / "manifest/mc_MT.json").read_text())
by = defaultdict(list); n = 0
for p in (root / "runs").glob("MT_task_*.ndjson"):
    for l in open(p):
        if l.strip(): r = json.loads(l); by[(r["method"], r["stim"])].append(r); n += 1
rate = lambda r, p, b, d: r["pools"][p]["bins"][b] / r["pools"][p]["n"] / d
cols = [("PN_all", "PN"), ("LN_exc", "LN-exc"), ("DLMn", "DLMn"), ("FR1", "FR1"), ("SLP314", "SLP314"), ("CX", "CX"), ("PPL1_all", "PPL1")]
L = [f"# MT: cut at 1000 ms after the state is established ({n} records, 5 seeds)", "", "| group | cut | edges | before cut (0.1-1 s): " + " / ".join(c[1] for c in cols) + " | late (2-3 s): " + " / ".join(c[1] for c in cols) + " | late > 20 Hz (main readout) |", "|---|---|---|---|---|---|"]
for g in man["groups"]:
    main = "DLMn" if g["meta"]["part"] == "a" else ("LN_exc" if g["meta"]["part"] == "b" else "PN_all")
    for c in g["conditions"]:
        rs = by[(g["id"], c["id"])]
        pre = " / ".join(f"{np.mean([rate(r, p, 1, 0.9) for r in rs]):.0f}" for p, _ in cols); late = " / ".join(f"{np.mean([rate(r, p, 3, 1.0) for r in rs]):.0f}" for p, _ in cols)
        L.append(f"| {g['id']} | {c['meta']['cut']} | {c['meta'].get('n_cut', 0)} | {pre} | {late} | {sum(rate(r, main, 3, 1.0) > 20 for r in rs)}/{len(rs)} ({main}) |")
rep = "\n".join(L) + "\n"; (root / "report_MT.md").write_text(rep); print(rep)
