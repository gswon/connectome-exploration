"""Freeze a pilot or factorial design and run one resumable SLURM array element."""
import argparse
import hashlib
import json
import os
import subprocess
from itertools import product
from pathlib import Path

import numpy as np

from three_cue_batch import digest, runner_sources, verify_recording

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DATA = SITE / "public/data"
MASKS = ROOT / "config/benchmark_masks"
CONDITIONS = {
    "looming": (["expansion", "contraction", "luminance", "loomBlank"], ["baseline"]),
    "pursuit": (["moving", "pursuitBlank"], ["baseline", "courtshipProxy"]),
    "vinegar": (["pulse", "pulseBlank"], ["baseline"]),
}
BLANK = {"looming": "loomBlank", "pursuit": "pursuitBlank", "vinegar": "pulseBlank"}


def graph_arrays():
    path = DATA / "graph_w3.bin"
    n, e = np.fromfile(path, "<u4", count=2)
    offset = 8 + (int(n) + 1) * 4
    return (np.memmap(path, "<u4", "r", offset, (int(e),)),
            np.memmap(path, "<u2", "r", offset + int(e) * 4, (int(e),)))


def fingerprint(array):
    return hashlib.sha256(array).hexdigest()


def graph_info(spec, arrays):
    indices, weights = arrays
    if spec == "native":
        return spec, fingerprint(indices), fingerprint(weights)
    path = SITE / ("public/data/nulls/global.u16" if spec == "global" else spec)
    base = str(path).removesuffix(".dst.u32").removesuffix(".u16").removesuffix(".json")
    partners, factors = Path(base + ".dst.u32"), Path(base + ".u16")
    if not partners.exists() and not factors.exists():
        raise ValueError(f"Missing draw {spec}")
    ih = digest(partners) if partners.exists() else fingerprint(indices)
    wh = digest(factors) if factors.exists() else fingerprint(weights)
    identity = json.dumps(dict(weights_sha256=wh, indices_sha256=ih), separators=(",", ":"))
    label = "global" if spec == "global" else Path(base).name + "-" + fingerprint(identity.encode())[:16]
    return label, ih, wh


def portable(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def plan(args):
    if args.seeds < 1 or args.first_seed < 1:
        raise ValueError("Positive seed count and starting seed required")
    arrays = graph_arrays()
    graphs = {"native": ("native", None)}
    fixed = "public/data/nulls/global.u16" if args.pilot else "global"
    graphs[fixed] = ("weight_shuffle", None)
    if not args.pilot:
        for seed in args.draw_seeds:
            path = (args.output.parent / f"weight-draw-{seed}.u16").resolve()
            shuffled = np.random.default_rng(seed).permutation(arrays[1])
            if path.exists():
                if digest(path) != fingerprint(shuffled):
                    raise ValueError(f"Conflicting draw {path}")
            else:
                path.write_bytes(shuffled.tobytes())
            graphs[os.path.relpath(path, SITE) if path.is_relative_to(ROOT) else str(path)] = ("weight_shuffle", seed)
        for family, specs in json.loads(args.graphs.read_text()).items() if args.graphs else []:
            for spec in specs:
                if spec in graphs:
                    raise ValueError(f"Duplicate spec {spec}")
                graphs[spec] = (family, None)
    masks = list(MASKS.glob("*.json"))
    if not args.pilot:
        masks += list((ROOT / "config/three_cue_masks").glob("*.json")) + args.mask
    arms = {}
    for path in masks:
        name = json.loads(path.read_text())["name"]
        if name in arms:
            raise ValueError(f"Duplicate lesion name {name}")
        arms[name] = portable(path)
    rows, draws = [], {}
    for spec, (family, draw_seed) in graphs.items():
        label, ih, wh = graph_info(spec, arrays)
        if any((d["indices"], d["weights"]) == (ih, wh) for d in draws.values()):
            raise ValueError("Duplicate effective graph in campaign")
        draws[spec] = dict(family=family, drawSeed=draw_seed, wiring=label, indices=ih, weights=wh)
        for benchmark, (cues, states) in CONDITIONS.items():
            seeds = range(args.first_seed, args.first_seed + args.seeds)
            lesions = arms.keys()
            if args.pilot:
                if (benchmark == "vinegar") != (spec == fixed):
                    continue
                seeds = [{"vinegar": 701, "looming": 703, "pursuit": 704}[benchmark]]
                lesions = ["intact", "LPLC2"] if benchmark == "looming" else ["intact"]
                if benchmark == "looming":
                    cues = ["expansion", "loomBlank"]
            for seed, arm, state, cue in product(seeds, lesions, states, cues):
                key = "-".join(x for x in [label, str(seed), cue, arm if arm != "intact" else "",
                                           state if state != "baseline" else ""] if x)
                rows.append(dict(benchmark=benchmark, spec=spec, seed=seed, arm=arm,
                                 state=state, cue=cue, key=key))
    assets = [*runner_sources(), *[ROOT / p for p in arms.values()], DATA / "graph_w3.bin",
              *DATA.glob("*.json"), DATA / "neurons.bin", DATA / "neuron_size.bin", DATA / "ntsign.bin",
              SITE / "public/lif.wasm", SITE / "public/body/fly_physics.xml", SITE / "public/body/gait.json",
              *[p for p in (SITE / "public/vision").glob("flyvis*") if p.is_file()], SITE / "package-lock.json"]
    with args.output.open("x") as f:
        json.dump(dict(draws=draws, masks=arms, trials=rows,
                       inputs={portable(p): digest(p) for p in sorted(set(assets))}), f, indent=1)
    print(f"{len(rows)} trials, SLURM array 0-{len(rows)-1}")


def run(args):
    manifest = json.loads(args.manifest.read_text())
    if not 0 <= args.index < len(manifest["trials"]):
        raise ValueError("Array index outside the manifest")
    row = manifest["trials"][args.index]
    for name, expected in manifest["inputs"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed input {name}")
    draw = manifest["draws"][row["spec"]]
    if graph_info(row["spec"], graph_arrays()) != (draw["wiring"], draw["indices"], draw["weights"]):
        raise ValueError("Effective graph differs from manifest")
    dest = args.output.resolve()
    trial = dest / row["key"]
    if not trial.exists():
        subprocess.run(["node", "scripts/three_cue_trial.mjs", str(dest), row["spec"], str(row["seed"]),
                        row["cue"], str(ROOT / manifest["masks"][row["arm"]]), row["state"]], cwd=SITE, check=True,
                       env={**os.environ, "BENCHMARK_DRAW_SEED": str(draw["drawSeed"] or "")})
    verify_recording(trial, (draw["wiring"], row["seed"], row["cue"], row["arm"]))
    m = json.loads((trial / "trial.json").read_text())
    ids = json.loads((ROOT / manifest["masks"][row["arm"]]).read_text())["body_ids"]
    if (m["indices_sha256"], m["weights_sha256"], m["state"], m["lesion_body_ids"]) != (
            draw["indices"], draw["weights"], row["state"], ids) or not (trial / "poses.ndjson.gz").is_file():
        raise ValueError(f"Incompatible existing recording {trial}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="cmd", required=True)
    p = cmd.add_parser("plan")
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--graphs", type=Path)
    p.add_argument("--mask", action="append", type=Path, default=[])
    p.add_argument("--draw-seeds", nargs="*", type=int, default=[3101, 3102])
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--first-seed", type=int, default=10001)
    r = cmd.add_parser("run")
    r.add_argument("manifest", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("index", type=int)
    args = cli.parse_args()
    (plan if args.cmd == "plan" else run)(args)
