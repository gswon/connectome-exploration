#!/usr/bin/env python
"""Run manifest of the full-brain experiments (plan v2 §2.2: hub hashes, kernel configuration, code version).

  init --plan NAME=SHA256 ... [--commit HEX]
        lead, once, on the login node before the first native run: plan hashes (computed on the Mac, where the
        plan files live), the commit the upload was made from, and sha256 of every file in FILES. Never overwrites.
  check [--allow-unfrozen]
        start of every J1-J5 task: the panel is frozen and every hashed file is unchanged since init
  env   smoke job: tool versions -> manifest.d/env.json
  hub M J1: hub sidecar and data-file hashes of method M -> manifest.d/hub.M.json
  finalize
        J6: manifest.json + manifest.d/*.json + done-marker counts -> manifest.final.json (embedded in summary.json)
Paths: --root (default $FB_ROOT, else $CONN_ROOT); the repo is <root>/repo unless --repo is given.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

FILES = ["config/fullbrain_panel.json", "config/default.json", "src/mcns_nulls/*.py", "scripts/17_fullbrain_draws.py",
         "scripts/18_fullbrain_stats.py", "hpc/fullbrain/*", "site/scripts/fullbrain/*.mjs", "site/src/**/*.js",
         "site/public/lif.wasm", "site/public/data/*.json", "site/public/data/*.bin", "site/public/data/body/**/*",
         "site/public/data/vision/**/*", "site/package-lock.json"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_files(repo: Path) -> dict:
    out = {}
    for pat in FILES:
        for p in sorted(repo.glob(pat)):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".md":   # docs may change mid-run
                out[str(p.relative_to(repo))] = sha256(p)
    return out


def tool_versions(root: Path) -> dict:
    def run(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            return f"unavailable: {e}"
    hist = root / "env" / "conda-meta" / "history"
    return {"python": sys.version.split()[0], "node": run("node", "--version"),
            "numpy": run(sys.executable, "-c", "import numpy; print(numpy.__version__)"),
            "numba": run(sys.executable, "-c", "import numba; print(numba.__version__)"),
            "host": platform.node(), "conda_history_sha256": sha256(hist) if hist.exists() else None,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["init", "check", "env", "hub", "finalize"])
    ap.add_argument("method", nargs="?")
    ap.add_argument("--root", default=os.environ.get("FB_ROOT") or os.environ.get("CONN_ROOT"))
    ap.add_argument("--repo")
    ap.add_argument("--plan", action="append", default=[], help="NAME=SHA256 of a plan file (repeat)")
    ap.add_argument("--commit", default="")
    ap.add_argument("--allow-unfrozen", action="store_true")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("give --root or set $FB_ROOT / $CONN_ROOT (source hpc/site.env)")
    root = Path(a.root)
    repo = Path(a.repo) if a.repo else root / "repo"
    man, frag = root / "manifest.json", root / "manifest.d"
    frag.mkdir(parents=True, exist_ok=True)

    if a.cmd == "init":
        if man.exists():
            sys.exit(f"{man} exists; the manifest is written once (move it away only if the protocol was re-frozen)")
        if not a.plan:
            sys.exit("--plan NAME=SHA256 is required (fullbrain-plan-v2.md and fullbrain-plan-v2-metric.md)")
        panel = json.loads((repo / "config/fullbrain_panel.json").read_text())
        files = hash_files(repo)
        out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "plan_sha256": dict(p.split("=", 1) for p in a.plan),
               "commit": a.commit or None, "panel_sha256": files["config/fullbrain_panel.json"],
               "panel_frozen": bool(panel.get("frozen")), "panel_sha256_inputs": panel.get("sha256_inputs"),
               "seeds": panel.get("seeds"), "band_seeds": (panel.get("band") or {}).get("seeds"), "files": files}
        man.write_text(json.dumps(out, indent=1))
        print(f"wrote {man}: {len(files)} files, panel {out['panel_sha256'][:12]}, frozen={out['panel_frozen']}")
        return 0

    if a.cmd == "check":
        if not man.exists():
            sys.exit(f"no {man}: the lead runs 'manifest.py init' before any J1-J5 job")
        ref = json.loads(man.read_text())
        panel = json.loads((repo / "config/fullbrain_panel.json").read_text())
        if not panel.get("frozen") and not a.allow_unfrozen:
            sys.exit("config/fullbrain_panel.json is not frozen")
        now = hash_files(repo)
        diff = sorted(k for k in set(now) | set(ref["files"]) if now.get(k) != ref["files"].get(k))
        if diff:
            sys.exit(f"{len(diff)} files differ from the manifest: {', '.join(diff[:10])}")
        print(f"manifest ok: {len(now)} files unchanged, panel {ref['panel_sha256'][:12]}")
        return 0

    if a.cmd == "env":
        (frag / "env.json").write_text(json.dumps(tool_versions(root), indent=1))
        print((frag / "env.json").read_text())
        return 0

    if a.cmd == "hub":
        draws = root / "draws"
        side = json.loads((draws / f"{a.method}.hub.json").read_text())
        data = {p.name: sha256(p) for p in sorted(draws.glob(f"{a.method}.hub.*")) if p.suffix != ".json"}
        (frag / f"hub.{a.method}.json").write_text(json.dumps({"sidecar": side, "files_sha256": data}, indent=1))
        print(f"hub {a.method}: {data}")
        return 0

    out = json.loads(man.read_text()) if man.exists() else {"warning": "no manifest.json (init was not run)"}
    out["fragments"] = {p.stem: json.loads(p.read_text()) for p in sorted(frag.glob("*.json"))}
    done = root / "done"
    out["done_markers"] = {d.name: sum(1 for _ in d.iterdir()) for d in sorted(done.iterdir()) if d.is_dir()} if done.exists() else {}
    out["finalized"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (root / "manifest.final.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {root / 'manifest.final.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
