"""Export results/online_rl/<run>/{log.csv,summary.json} to site/public/data/online_rl/ for the
online-rl.html dashboard: one compact JSON per run (parallel arrays -- simpler for the browser than
shipping a CSV parser) plus an index.json listing every run.

usage:
  14_export_online_rl.py              # one-shot export of every run under results/online_rl/
  14_export_online_rl.py --watch      # re-export every 2s (Ctrl-C to stop) -- run this in a second
                                       # terminal alongside an active scripts/12_online_rl.py training
                                       # run, with `npm run dev` (not `vite preview`, which serves a
                                       # built snapshot and won't show live updates) open to online-rl.html.
"""
import argparse
import csv
import json
import time

from mcns_nulls.graph import PROJECT
from mcns_nulls.online_rl import LOG_FIELDS  # single source of truth -- was hand-duplicated here before

SRC = PROJECT / "results/online_rl"
OUT = PROJECT / "site/public/data/online_rl"


def export_run(run_dir):
    log_path = run_dir / "log.csv"
    summary_path = run_dir / "summary.json"
    if not log_path.exists():
        return None
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    # r.get(k, 0.0): tolerates older log.csv files written before a LOG_FIELDS column (e.g. "epoch")
    # existed, rather than KeyError-ing on every pre-existing run.
    data = {k: [float(r.get(k, 0.0)) for r in rows] for k in LOG_FIELDS} if rows else {k: [] for k in LOG_FIELDS}
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    out = {"run": run_dir.name, "summary": summary, **data}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_dir.name}.json").write_text(json.dumps(out))
    return {"name": run_dir.name, "env": summary.get("env"), "episodes": len(rows),
             "last_updated": time.time()}


def export_all():
    if not SRC.exists():
        return []
    index = [r for d in sorted(SRC.iterdir()) if d.is_dir() and (r := export_run(d))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(index))
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true", help="re-export every 2s until Ctrl-C")
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    if not args.watch:
        index = export_all()
        print(f"exported {len(index)} run(s) to {OUT}")
        return

    print(f"watching {SRC} -> {OUT} every {args.interval}s (Ctrl-C to stop)")
    try:
        while True:
            index = export_all()
            print(f"\rexported {len(index)} run(s) at {time.strftime('%H:%M:%S')}", end="", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
