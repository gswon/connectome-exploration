"""Model check Stage D statistics (.conn-agents/tasks/model-check-plan.md v2): which pathway carries the AL ignition and
whether it outlasts its input. Rates are Hz per cell from 50 ms bins (drive window 0-1000 ms), mean over seeds.

    /opt/anaconda3/bin/python scripts/25_modelcheck_stats.py results/lesion/modelcheck
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PERSIST_HZ = 20.0


def f(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def binrate(r, pool, lo, hi):
    q = r["pools"][pool]; b = q["bins"]; w = 1000 / len(b)
    i0, i1 = int(lo / w), int(hi / w)
    return sum(b[i0:i1]) / q["n"] / ((i1 - i0) * w / 1000)


def main(root: Path):
    recs = [json.loads(l) for p in sorted((root / "runs").glob("D_*.ndjson")) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r in recs:
        by[(r["method"], r["stim"])].append(r)
    rows = defaultdict(dict)
    for (gid, stim), rs in by.items():
        bg, iv = gid.split("|")
        m = lambda pool, lo, hi: float(np.mean([binrate(r, pool, lo, hi) for r in rs]))
        rows[iv][f"{bg}|{stim}"] = {"PN_early": m("PN_all", 0, 100), "PN_mid": m("PN_all", 100, 500), "PN_late": m("PN_all", 500, 1000),
                                    "LNexc_late": m("LN_exc", 500, 1000), "LNinh_late": m("LN_inh", 500, 1000), "KC_late": m("KC_all", 500, 1000),
                                    "PPL1_late": m("PPL1_all", 500, 1000), "DM1PN_late": m("DM1_lPN", 500, 1000),
                                    "global": float(np.mean([r["global_fixed"]["drive_spikes"] for r in rs])), "n": len(rs)}
    out = {"records": len(recs), "rows": rows}
    (root / "summary_D.json").write_text(json.dumps(out, indent=1) + "\n")
    order = ["intact"] + sorted(k for k in rows if k != "intact")
    L = ["# Model check Stage D: AL ignition loop", "", f"{len(recs)} records. PN = mean of all 686 AL projection neurons (Hz per cell). "
         f"'late' = 500–1000 ms after drive onset; 'persists' = late PN > {PERSIST_HZ:g} Hz after the input stopped.", "",
         "| intervention | 0 Hz: DM1 100 ms pulse → PN early / late | 1 Hz steady PN | 1 Hz, background switched off → PN late | 6 Hz steady PN | 6 Hz off → PN late | 1 Hz steady: exc LN / inh LN / KC / PPL1 | 1 Hz brain-wide spikes |",
         "|---|---|---|---|---|---|---|---|"]
    for iv in order:
        r = rows[iv]
        g = lambda k, x: r.get(k, {}).get(x)
        L.append(f"| {iv} | {f(g('bg0|dm1_pulse', 'PN_early'))} / {f(g('bg0|dm1_pulse', 'PN_late'))} | {f(g('bg1|blank', 'PN_late'))} | {f(g('bg1|bg_off', 'PN_late'))} | "
                 f"{f(g('bg6|blank', 'PN_late'))} | {f(g('bg6|bg_off', 'PN_late'))} | {f(g('bg1|blank', 'LNexc_late'))} / {f(g('bg1|blank', 'LNinh_late'))} / "
                 f"{f(g('bg1|blank', 'KC_late'))} / {f(g('bg1|blank', 'PPL1_late'))} | {f(g('bg1|blank', 'global'), 0)} |")
    rep = "\n".join(L) + "\n"
    (root / "report_D.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
