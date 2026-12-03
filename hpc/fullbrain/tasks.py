#!/usr/bin/env python
"""Array task tables of the full-brain jobs (plan v2 §6). Method lists, B and seeds come from the stats script.

  python hpc/fullbrain/tasks.py J --count      number of array tasks of job J (j2, j3, j4, j5)
  python hpc/fullbrain/tasks.py J --task T     graphs of task T, one line each: "method index seeds grid"
                                               (grid = 1 when J3 also runs the fixed gain grid on that graph)
  python hpc/fullbrain/tasks.py band-seeds     the native band seeds 1104-1120, comma-separated (J1 task 7)
  j2  E1 at gain 1: every confirmatory draw and the descriptive graphs (up to 8 per task, one method per task)
  j3  E3 long + dose on native, spokes 0-18 and the descriptive graphs; gain grid on native and confirmatory spokes
  j4  E2 closed loop on the j3 graphs; native band seeds 1104-1120 as extra tasks
  j5  E4 recordings, one condition (index 0) per task
"""
import argparse
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "fullbrain_stats", Path(__file__).resolve().parents[2] / "scripts" / "18_fullbrain_stats.py")
fs = sys.modules["fullbrain_stats"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)

CONFIRMATORY, DESCRIPTIVE, MAP_CONDS = fs.CONFIRMATORY, fs.DESCRIPTIVE, fs.MAP_CONDS
SEEDS = ",".join(map(str, fs.SEEDS))
BAND = [str(s) for s in fs.BAND_SEEDS if s not in fs.SEEDS]


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def table(job: str) -> list:
    """Tasks of a job; each task is a list of (method, index, seeds)."""
    if job == "j2":                    # one method per task: the draw generator builds its sampler once per call
        sizes = {**{m: fs.B_DRAWS for m in CONFIRMATORY}, **DESCRIPTIVE}
        return [c for m, n in sizes.items() for c in chunks([(m, i, SEEDS) for i in range(n)], 8)]
    spokes = [(m, i, SEEDS) for m, i in fs.desc_graphs()]        # the graphs the stats expect for E2/E3/gain grid
    if job == "j3":
        return chunks(spokes, 4)
    if job == "j4":
        return chunks(spokes, 4) + [[("native", 0, ",".join(c))] for c in chunks(BAND, 4)]
    if job == "j5":
        return [[(c, 0, SEEDS)] for c in MAP_CONDS]
    raise SystemExit(f"unknown job {job!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--count", action="store_true")
    g.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.job == "band-seeds":
        print(",".join(BAND))
        return
    if not a.count and a.task is None:
        raise SystemExit("--count or --task is required")
    t = table(a.job)
    if a.count:
        print(len(t))
        return
    if not 0 <= a.task < len(t):
        raise SystemExit(f"{a.job}: task {a.task} outside 0..{len(t) - 1}")
    for m, i, seeds in t[a.task]:
        grid = int(a.job == "j3" and (m == "native" or m in CONFIRMATORY))
        print(m, i, seeds, grid)


if __name__ == "__main__":
    main()
