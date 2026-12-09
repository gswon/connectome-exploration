"""Build the demo's 50 ms replay from the native pulse trial's body telemetry."""
import argparse
import json
from pathlib import Path


def export(stream, output):
    frames = []
    with stream.open() as source:
        for line in source:
            frame = json.loads(line)
            if (frame["wiring"], frame["cue"], frame["lesion"], frame["seed"], frame["mujoco"]) != (
                "native", "pulse", "intact", 701, "3.13.0"
            ):
                raise ValueError("Expected the seed-701 native intact vinegar pulse recording")
            if -2000 <= frame["ms"] <= 6000 and frame["ms"] % 50 == 0:
                frames.append({k: frame[k] for k in ("center", "ms", "bodies", "cue", "seed", "mujoco")})
    if [frame["ms"] for frame in frames] != list(range(-2000, 6001, 50)):
        raise ValueError("Incomplete or duplicated replay frames")
    output.write_text(json.dumps(frames, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.telemetry, args.output)
