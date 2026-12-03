#!/usr/bin/env python
"""Smoke-job check: do runner output files carry every field scripts/18_fullbrain_stats.py reads?

  python hpc/fullbrain/check_records.py [--panel config/fullbrain_panel.json] FILE...    exit 1 on any problem
"""
import argparse
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "fullbrain_stats", Path(__file__).resolve().parents[2] / "scripts" / "18_fullbrain_stats.py")
fs = sys.modules["fullbrain_stats"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)


def check_file(path, panel) -> list:
    """Problems with one fb_openloop / fb_loom output file (empty list = every field the stats read is there)."""
    recs, bad = fs.read_ndjson(path)
    errs = [f"{bad} unparseable lines"] if bad else []
    pools = {n for r in panel.rows for n in (r.P, r.Q)} | ({panel.e3_U} if panel.e3_U else set())
    for r in recs:
        try:
            fs.graph_key(r), r["seed"]
            if "looms" in r:
                fs.loom_graph({(r["seed"], 1.0): r}, seeds=(r["seed"],))
                continue
            fs.win_s(r, "rest"), fs.win_s(r, "drive"), fs.run_excess(r), r["all"]["rest_spikes"], r["stim"]
            for f in ("area", "superclass", "legpool"):
                fs._evoked(r, f) or r[f]
            for n in pools:
                fs.pool_rate(r, n)
        except (KeyError, TypeError) as e:
            errs.append(f"stim {r.get('stim')} seed {r.get('seed')}: missing {e}")
    return errs if recs else errs + ["no records"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", default="config/fullbrain_panel.json")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    panel = fs.Panel.load(a.panel)
    errs = {f: check_file(f, panel) for f in a.files}
    for f, e in errs.items():
        print(f, "OK" if not e else "\n  " + "\n  ".join(e[:20]))
    return 1 if any(errs.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
