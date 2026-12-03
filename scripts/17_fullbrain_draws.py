"""Hub and spoke draws for the full-brain experiments (.conn-agents/tasks/fullbrain-plan-v2.md §2.2, §5, §7.1).

usage:
  17_fullbrain_draws.py --method M --hub-only --out DIR            hub of a hub-and-spoke method
  17_fullbrain_draws.py --method M --index I --out DIR [--hub-dir H]
        I = 5 | 0-7 | 0,3,9. Hub methods: spokes from H/<M>.hub.* (H defaults to DIR); the sampler is
        built once per call. Independent and single-graph methods: draws straight from native.
  17_fullbrain_draws.py --legacy-collisions --out DIR [--legacy-dir D]
        regenerate the legacy scripts/09 seed-11 rewire / rewirerecip draws and count inert collisions

Writes <M>.<i>.u16 (weight methods) or <M>.<i>.dst.u32 (rewire2, rewirerecip2), aligned with the
graph_w3.bin CSR, then the sidecar <M>.<i>.json (a draw is complete once its sidecar exists).
Hubs are <M>.hub.*. Exit status 2 if any draw failed an invariant (its files are still written:
draws are never discarded or redrawn). Methods: see mcns_nulls.draws.METHODS.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numba
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from mcns_nulls import draws as D  # noqa: E402

CODE = [PROJECT / "src/mcns_nulls/draws.py", PROJECT / "src/mcns_nulls/nulls.py",
        PROJECT / "src/mcns_nulls/surrogates.py", Path(__file__).resolve()]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def read_native(data: Path, config: Path):
    """The browser graph exactly as scripts/04 read_browser_graph and scripts/09 read_types read it."""
    meta = json.loads((data / "meta.json").read_text())
    if meta["minWeight"] != 3:
        raise ValueError("draws are defined on graph_w3.bin")
    gpath = data / "graph_w3.bin"
    raw = np.fromfile(gpath, np.uint8)
    n, e = (int(x) for x in raw[:8].view(np.uint32))
    o = 8
    indptr = raw[o:o + 4 * (n + 1)].view(np.uint32).astype(np.int64)
    o += 4 * (n + 1)
    dst = raw[o:o + 4 * e].view(np.int32).astype(np.int64)
    o += 4 * e
    w = raw[o:o + 2 * e].view(np.uint16).astype(np.int64)
    src = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    nb = np.fromfile(data / "neurons.bin", np.uint8)
    o = 8 + n * 8 + n * 12 + n * 4 * 2 + n * 2              # header, bodyIds, soma, indeg, outdeg, cls
    nt, sc, side = nb[o:o + n], nb[o + n:o + 2 * n], nb[o + 2 * n:o + 3 * n]
    cfg = json.loads(config.read_text())
    sign_of = dict(cfg["sign_map"], unknown=cfg["missing_nt_sign"])
    sign_names = sorted(set(sign_of.values()))
    node_sign = np.array([sign_names.index(sign_of[x]) for x in meta["nts"]], np.int64)[nt]
    nat = D.Native(src, dst, w, n, node_sign, sc, meta["types"], side)
    inputs = {"graph_w3_sha256": sha256_file(gpath), "neurons_sha256": sha256_file(data / "neurons.bin"),
              "meta_sha256": sha256_file(data / "meta.json"), "config_sha256": sha256_file(config),
              "neurons": n, "edges": e}
    return nat, inputs


def code_info():
    commit = os.environ.get("CONN_GIT_COMMIT")
    if not commit:
        try:
            commit = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], capture_output=True,
                                    text=True, timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    return {"git_commit": commit, "code_sha256": {p.name: sha256_file(p) for p in CODE},
            "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__}


def clean(x):
    """JSON-safe: non-finite floats -> None (the Node runners parse sidecars with JSON.parse)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def max_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # KiB on Linux, bytes on macOS
    return round(r / (2 ** 20 if sys.platform == "darwin" else 1024), 1)


def done(out: Path, stem: str) -> bool:
    """A draw is complete when its sidecar exists and its array file has the recorded hash."""
    side = out / f"{stem}.json"
    if not side.exists():
        return False
    try:
        rec = json.loads(side.read_text())
        f = out / rec["file"]
        return f.exists() and sha256_file(f) == rec["file_sha256"]
    except (ValueError, KeyError, TypeError):
        return False


def write_atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def array_bytes(method, state) -> tuple[str, bytes]:
    if method in D.TOPOLOGY:
        return "dst.u32", state.astype(np.uint32).tobytes()
    if state.max() > 65535 or state.min() < 0:
        raise OverflowError(f"{method}: weight outside uint16")
    return "u16", state.astype(np.uint16).tobytes()


def load_state(method, path: Path, n_edges):
    a = np.fromfile(path, np.uint32 if method in D.TOPOLOGY else np.uint16).astype(np.int64)
    if len(a) != n_edges:
        raise ValueError(f"{path}: {len(a)} entries, expected {n_edges}")
    return a


def parse_index(s: str) -> list[int]:
    out = []
    for part in filter(None, s.split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def emit(out: Path, stem: str, method, state, record, nat, census, hub_state=None):
    """Write one draw (array first, sidecar last) and return its failed invariants."""
    w2, d2 = (nat.w, state) if method in D.TOPOLOGY else (state, nat.dst)
    t0 = time.time()
    inv, bad = D.check_draw(method, nat, w2, d2, hub_state, census)
    ext, data = array_bytes(method, state)
    fpath = out / f"{stem}.{ext}"
    write_atomic(fpath, data)
    record["seconds"]["check"] = round(time.time() - t0, 2)
    record["max_rss_mb"] = max_rss_mb()
    record.update(file=fpath.name, file_sha256=hashlib.sha256(data).hexdigest(), invariants=inv,
                  invariants_ok=not bad, invariant_failures=bad, edges_changed_frac=inv["edges_changed_frac"],
                  duplicates_w3=inv["duplicates_w3"], topology=method in D.TOPOLOGY)
    write_atomic(out / f"{stem}.json", (json.dumps(clean(record), indent=1, allow_nan=False) + "\n").encode())
    print(json.dumps(clean({"file": fpath.name, "ok": not bad, "failures": bad, "seconds": record["seconds"],
                            "max_rss_mb": record["max_rss_mb"],
                            "edges_changed_frac": inv["edges_changed_frac"], "duplicates_w3": inv["duplicates_w3"]})),
          flush=True)
    return bad


def base_record(args, method, role, index, inputs, code):
    scheme, sweeps, b = D.METHODS[method]
    return {"method": method, "role": "hub" if role == D.HUB else "spoke", "index": index,
            "draw": -1 if role == D.HUB else index, "scheme": scheme, "B": b, "base_seed": args.base_seed,
            "method_id": D.METHOD_IDS[method], "seed_entropy": D.seed_entropy(args.base_seed, method, role, index),
            "kernel_seed": D.kernel_seed(args.base_seed, method, role, index), "hub_sha256": None,
            "inputs": inputs, **code, "seconds": {}}


def run_hub_method(args, nat, inputs, code):
    method, out = args.method, Path(args.out)
    t0 = time.time()
    kernel = D.make_kernel(method, nat)
    build = round(time.time() - t0, 2)
    failures = {}
    if args.hub_only:
        t0 = time.time()
        state, moves = D.hub(kernel, nat, method, args.base_seed)
        rec = base_record(args, method, D.HUB, 0, inputs, code)
        rec.update(proposals=kernel.proposals, kernel=kernel.config, moves=moves)
        rec["seconds"].update(build=build, step=round(time.time() - t0, 2))
        failures[f"{method}.hub"] = emit(out, f"{method}.hub", method, state, rec, nat, not args.no_census)
        return failures
    hub_dir = Path(args.hub_dir or args.out)
    hub_meta = json.loads((hub_dir / f"{method}.hub.json").read_text())
    hub_file = hub_dir / hub_meta["file"]
    hub_sha = sha256_file(hub_file)
    problems = [k for k, ok in [("file_sha256", hub_sha == hub_meta["file_sha256"]),
                                ("kernel", clean(kernel.config) == hub_meta["kernel"]),
                                ("base_seed", args.base_seed == hub_meta["base_seed"]),
                                ("graph_w3_sha256", inputs["graph_w3_sha256"] == hub_meta["inputs"]["graph_w3_sha256"])]
                if not ok]
    if problems:
        raise SystemExit(f"{hub_file}: hub does not match this run ({', '.join(problems)})")
    hub_state = load_state(method, hub_file, len(nat.w))
    for i in args.indices:
        if args.skip_existing and done(out, f"{method}.{i}"):
            print(json.dumps({"skip": f"{method}.{i}"}), flush=True)
            continue
        t0 = time.time()
        state, moves = D.spoke(kernel, hub_state, method, args.base_seed, i)
        rec = base_record(args, method, D.SPOKE, i, inputs, code)
        rec.update(hub_sha256=hub_sha, hub_file=hub_meta["file"], proposals=kernel.proposals, kernel=kernel.config,
                   moves=moves)
        rec["seconds"].update(build=build, step=round(time.time() - t0, 2))
        failures[f"{method}.{i}"] = emit(out, f"{method}.{i}", method, state, rec, nat, not args.no_census, hub_state)
    return failures


def run_one_shot(args, nat, inputs, code):
    failures = {}
    for i in args.indices:
        if args.skip_existing and done(Path(args.out), f"{args.method}.{i}"):
            print(json.dumps({"skip": f"{args.method}.{i}"}), flush=True)
            continue
        t0 = time.time()
        w2 = D.one_shot(args.method, nat, args.base_seed, i)
        rec = base_record(args, args.method, D.SPOKE, i, inputs, code)
        rec.update(proposals=None, kernel=D.ONE_SHOT_CONFIG[args.method], moves=None)
        if args.method == "variability":
            rec["kernel"] = {**rec["kernel"], "sigma": nat.sigma[0], "homologue_pairs": nat.sigma[1]}
        rec["seconds"]["step"] = round(time.time() - t0, 2)
        failures[f"{args.method}.{i}"] = emit(Path(args.out), f"{args.method}.{i}", args.method, w2, rec, nat,
                                              not args.no_census)
    return failures


def run_legacy(args, nat, inputs, code):
    """Legacy collision count: regenerate the scripts/09 seed-11 rewire draws; existing files are untouched."""
    t0 = time.time()
    res = D.legacy_rewires(nat, seed=args.legacy_seed, sweeps=args.legacy_sweeps)
    report = {"inputs": inputs, **code, "seconds": None, "draws": {}}
    for name, (d, rec) in res.items():
        sha = hashlib.sha256(d.astype(np.uint32).tobytes()).hexdigest()
        old = Path(args.legacy_dir) / f"{name}.dst.u32" if args.legacy_dir else None
        rec.update(dst_u32_sha256=sha, matches_existing_file=(sha256_file(old) == sha) if old and old.exists() else None)
        report["draws"][name] = rec
    report["seconds"] = round(time.time() - t0, 1)
    write_atomic(Path(args.out) / "legacy_collisions.json",
                 (json.dumps(clean(report), indent=1, allow_nan=False) + "\n").encode())
    print(json.dumps(clean({k: {x: v[x] for x in ("duplicates_w3", "inert_collisions", "edges_rewired")}
                            for k, v in report["draws"].items()})), flush=True)
    return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=sorted(D.METHODS))
    ap.add_argument("--index", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hub-only", action="store_true")
    ap.add_argument("--hub-dir", default="")
    ap.add_argument("--base-seed", type=int, default=D.DEFAULT_BASE)
    ap.add_argument("--data", default=str(PROJECT / "site/public/data"))
    ap.add_argument("--config", default=str(PROJECT / "config/default.json"))
    ap.add_argument("--skip-existing", action="store_true", help="skip draws whose sidecar and file are complete")
    ap.add_argument("--no-census", action="store_true", help="skip the motif census of draws whose effective graph changed")
    ap.add_argument("--legacy-collisions", action="store_true")
    ap.add_argument("--legacy-dir", default="", help="folder with the legacy rewire*.dst.u32 files to compare against")
    ap.add_argument("--legacy-seed", type=int, default=11)
    ap.add_argument("--legacy-sweeps", type=float, default=8)
    args = ap.parse_args(argv)
    if not args.legacy_collisions:
        if not args.method:
            ap.error("--method is required")
        scheme, _, b = D.METHODS[args.method]
        if args.hub_only and scheme != "hub":
            ap.error(f"{args.method} has no hub (scheme {scheme})")
        if not args.hub_only:
            args.indices = parse_index(args.index)
            if not args.indices:
                ap.error("--index is required unless --hub-only")
            if min(args.indices) < 0 or max(args.indices) >= b:
                ap.error(f"{args.method}: index outside 0..{b - 1} (B = {b}, plan v2 §2.2)")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    nat, inputs = read_native(Path(args.data), Path(args.config))
    print(json.dumps({"loaded": inputs["edges"], "seconds": round(time.time() - t0, 1)}), flush=True)
    code = code_info()
    if args.legacy_collisions:
        failures = run_legacy(args, nat, inputs, code)
    elif D.METHODS[args.method][0] == "hub":
        failures = run_hub_method(args, nat, inputs, code)
    else:
        failures = run_one_shot(args, nat, inputs, code)
    bad = {k: v for k, v in failures.items() if v}
    if bad:
        print(json.dumps({"invariant_failures": bad}), file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
