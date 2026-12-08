"""Prepare and run resumable shards. No subcommand submits jobs or starts a cluster."""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

from three_cue_contrasts import ARMS, CUES

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


class Trial(NamedTuple):
    family: str
    graph: int
    spec: str
    seed: int
    arm: str
    cue: str


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graph_files(spec):
    if spec == "native":
        return []
    if spec == "global":
        if (SITE / "public/data/nulls/global.dst.u32").exists():
            raise ValueError("The fixed global shuffle requires the native topology")
        return [SITE / "public/data/nulls/global.u16"]
    base = Path(spec)
    if not base.is_absolute():
        raise ValueError("External graph specifications must be absolute draw basenames")
    files = [Path(str(base) + ext) for ext in (".u16", ".dst.u32")]
    present = [p for p in files if p.is_file()]
    if not present:
        raise ValueError(f"No weight or target arrays for {base}")
    return present


def runner_sources():
    # Follow relative ES module imports from the headless simulation entry point.
    imports = re.compile(r"""(?:\bfrom\s+|\bimport\s*)['"](\.[^'"]+)['"]""")
    pending = [SITE / "scripts/three_cue_trial.mjs"]
    sources = set()
    while pending:
        path = pending.pop()
        if path not in sources:
            sources.add(path)
            pending.extend((path.parent / name).resolve() for name in imports.findall(path.read_text()))
    return sources


def freeze(args):
    families = json.loads(args.families.read_text()) if args.families else {"native": ["native"], "global": ["global"]}
    if not isinstance(families, dict) or not families:
        raise ValueError("Expected a mapping from family names to draw lists")
    assets = [SITE / "public/data" / p for p in (
        "graph_w3.bin", "meta.json", "neurons.bin", "neuron_size.bin", "ntsign.bin",
        "brain_params.json", "bodymap.json", "neuromod.json")]
    assets += [SITE / "public" / p for p in ("lif.wasm", "body/fly_physics.xml", "body/gait.json",
        "vision/flyvis.bin", "vision/flyvis.json", "vision/flyvis_inputs.json", "vision/flyvis_map.json")]
    assets += [SITE / "package-lock.json", Path(__file__).resolve(),
               ROOT / "scripts/three_cue_contrasts.py"]
    assets.extend(runner_sources())
    pinned_draws = {}
    for name, graphs in families.items():
        if not name.replace("_", "").isalnum() or not isinstance(graphs, list) or not graphs:
            raise ValueError(f"Invalid family {name}")
        if len(set(graphs)) != len(graphs) or args.trials % len(graphs):
            raise ValueError(f"Use distinct draws and equal trial counts per draw in {name}")
        if args.trials // len(graphs) % 2:
            raise ValueError("Each draw needs an even number of seeds to balance cue bearing")
        for spec in graphs:
            files = graph_files(spec)
            pinned_draws[spec] = [str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in files]
            assets.extend(files)
    if args.trials <= 0 or args.first_seed < 1 or args.per_shard < 1:
        raise ValueError("Counts and seed must be positive")
    for arm in ARMS[1:]:
        assets.append(ROOT / f"config/three_cue_masks/{arm}.json")
    hashes = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): digest(p) for p in set(assets)}
    plan = dict(families=families, trials_per_cell=args.trials, first_seed=args.first_seed,
                trials_per_shard=args.per_shard, arms=ARMS, cues=CUES, sha256=hashes, graph_files=pinned_draws)
    with args.plan.open("x") as f:
        json.dump(plan, f, indent=2, sort_keys=True)
    return plan


def tasks(plan, start=0, stop=None):
    """Enumerate trials by family, graph, seed, intervention and cue."""
    families = sorted(plan["families"])
    arms, cues = plan["arms"], plan["cues"]
    per_seed = len(arms) * len(cues)
    per_family = plan["trials_per_cell"] * per_seed
    total = len(families) * per_family
    for index in range(start, total if stop is None else min(stop, total)):
        family_index, within_family = divmod(index, per_family)
        family = families[family_index]
        graphs = plan["families"][family]
        seed_offset, within_seed = divmod(within_family, per_seed)
        graph = seed_offset // (plan["trials_per_cell"] // len(graphs))
        arm, cue = divmod(within_seed, len(cues))
        yield Trial(family, graph, graphs[graph], plan["first_seed"] + seed_offset, arms[arm], cues[cue])


def verify_inputs(plan, specs):
    """Check common inputs and only the graph draws used by this shard."""
    draw_files = {path for files in plan["graph_files"].values() for path in files}
    selected = set()
    for spec in specs:
        current = {p.resolve() for p in graph_files(spec)}
        expected = plan["graph_files"][spec]
        if current != {(ROOT / name).resolve() for name in expected}:
            raise ValueError(f"Draw files differ from the frozen plan: {spec}")
        selected.update(expected)
    for name, expected in plan["sha256"].items():
        if name in draw_files and name not in selected:
            continue
        path = ROOT / name
        if digest(path) != expected:
            raise ValueError(f"Input changed since planning: {path}")


def verify_recording(path, identity):
    meta = json.loads((path / "trial.json").read_text())
    with gzip.open(path / "counts.u8.gz", "rb") as stream:
        counts_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    recorded = (meta["wiring"], meta["seed"], meta["cue"], meta["lesion"])
    if recorded != identity or meta["counts_sha256"] != counts_digest:
        raise ValueError(f"Resume mismatch in {path}")


def run(args, plan):
    size = plan["trials_per_shard"]
    start = args.shard * size
    batch = list(tasks(plan, start, start + size))
    if not batch:
        raise ValueError("Empty shard")
    verify_inputs(plan, {trial.spec for trial in batch})
    root = args.output.resolve() / digest(args.plan)
    for family, graph, spec, seed, arm, cue in batch:
        dest = root / family / f"g{graph:05d}"
        label = Path(spec).name
        name = f"{label}-{seed}-{cue}" + (f"-{arm}" if arm != "intact" else "")
        trial = dest / name
        if trial.exists():
            verify_recording(trial, (label, seed, cue, arm))
            continue
        cmd = ["node", "scripts/three_cue_trial.mjs", str(dest), spec, str(seed), cue]
        if arm != "intact":
            cmd.append(str(ROOT / f"config/three_cue_masks/{arm}.json"))
        subprocess.run(cmd, check=True, cwd=SITE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("plan")
    prep.add_argument("plan", type=Path)
    prep.add_argument("--families", type=Path, help="JSON object: family name -> list of absolute graph draw basenames")
    prep.add_argument("--trials", type=int, default=10000, help="trials per cue × family × intervention")
    prep.add_argument("--first-seed", type=int, default=10001)
    prep.add_argument("--per-shard", type=int, default=28)
    worker = modes.add_parser("run")
    worker.add_argument("plan", type=Path)
    worker.add_argument("output", type=Path)
    worker.add_argument("shard", type=int)
    args = parser.parse_args()
    if args.mode == "plan":
        plan = freeze(args)
        total = plan["trials_per_cell"] * len(plan["families"]) * len(ARMS) * len(CUES)
        print(f"{total} trials, {(total + args.per_shard - 1) // args.per_shard} zero-based shards")
    else:
        if args.shard < 0:
            parser.error("Shard must be nonnegative")
        run(args, json.loads(args.plan.read_text()))


if __name__ == "__main__":
    main()
