"""Generate the ten scheduled lesion trials, or verify an existing dry test."""
import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "results/three_cue_lesion_smoke"
PILOT = ROOT / "results/three_cue_pilot"


def verify(path, control, task, mask):
    meta = json.loads((path / "trial.json").read_text())
    intact = json.loads((control / "trial.json").read_text())
    raw = gzip.decompress((path / "counts.u8.gz").read_bytes())
    baseline = gzip.decompress((control / "counts.u8.gz").read_bytes())
    n = intact["N"]
    if (meta["wiring"], meta["seed"], meta["cue"], meta["lesion"]) != (
            task["graph"], task["seed"], task["cue"], task["lesion"]):
        raise ValueError(f"Trial identity differs in {path}")
    if (meta["lesion_body_ids"] != mask["body_ids"] or meta["cut_edges"] <= 0 or
            meta["lesion_onset_ms"] != meta["onset"] or meta["shape"] != [40, n] or
            len(raw) != len(baseline) or len(raw) != 40 * n or
            hashlib.sha256(raw).hexdigest() != meta["counts_sha256"]):
        raise ValueError(f"Invalid lesion or recorded counts in {path}")
    if (any(meta[k] != intact[k] for k in ("mujoco", "binMs", "firstBinStartMs", "weights_sha256",
                                          "neuron_ids_sha256", "bearing", "target")) or
            meta["poses"][:21] != intact["poses"][:21] or raw[:20*n] != baseline[:20*n]):
        raise ValueError(f"Prestimulus activity, body pose or model differs from {control}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--intact-dir", type=Path, default=PILOT,
                        help="Directory containing the four intact controls recorded with the same MuJoCo version")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    source = (SMOKE / "dry_run.json").read_bytes()
    trials = json.loads(source)["trials"]
    names = [f"{t['graph']}-{t['seed']}-{t['cue']}-{t['lesion']}" for t in trials]
    if len(names) != 10 or len(set(names)) != 10:
        parser.error("Expected exactly ten distinct scheduled trials")
    manifest = out / "dry_run.json"
    if not args.verify_only and not manifest.exists():
        out.mkdir(parents=True, exist_ok=True)
        with manifest.open("xb") as f:
            f.write(source)
    if json.loads(manifest.read_bytes()) != json.loads(source):
        parser.error(f"Schedule differs in {out}")
    if {p.parent.name for p in out.glob("*/trial.json")} - set(names):
        parser.error(f"Unexpected trials in {out}")
    controls = {name.rsplit("-", 1)[0] for name in names}
    for name in sorted(controls):
        path = args.intact_dir / name
        if not all((path / filename).is_file() for filename in ("trial.json", "counts.u8.gz")):
            parser.error(f"Missing intact control {path}")
    if not args.verify_only and any(not (out / name).exists() for name in names):
        package = ROOT / "site/node_modules/@mujoco/mujoco/package.json"
        if not package.is_file():
            parser.error("Install the site dependencies with npm ci --prefix site")
        version = json.loads(package.read_text())["version"]
        for name in sorted(controls):
            control = json.loads((args.intact_dir / name / "trial.json").read_text())
            if control["cue"] == "food" and control.get("foodSource") != control["target"]:
                parser.error("New trials use a fixed food source. Record fresh intact controls and pass --intact-dir.")
            recorded = control["mujoco"]
            if version != recorded:
                parser.error(f"Intact control {name} used MuJoCo {recorded}. Supply MuJoCo {version} controls with --intact-dir.")
    for task, name in zip(trials, names):
        path = out / name
        mask = ROOT / "config/three_cue_masks" / (task["lesion"] + ".json")
        if not path.exists() and not args.verify_only:
            subprocess.run(["node", "scripts/three_cue_trial.mjs", str(out), task["graph"],
                            str(task["seed"]), task["cue"], str(mask)], cwd=ROOT / "site", check=True)
        verify(path, args.intact_dir / name.rsplit("-", 1)[0], task, json.loads(mask.read_text()))
    print(f"Verified all {len(trials)} lesion trials against their matched intact controls.")


if __name__ == "__main__":
    main()
