"""Mock scripts/17_fullbrain_draws.py for dry runs: deterministic small arrays and sidecars with the real names
(<M>.<i>.u16 or .dst.u32, <M>.hub.*, sidecar fields file / file_sha256 / role / index / edges_changed_frac)."""
import argparse
import hashlib
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--method")
ap.add_argument("--index", default="")
ap.add_argument("--out")
ap.add_argument("--hub-only", action="store_true")
ap.add_argument("--legacy-collisions", action="store_true")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
if a.legacy_collisions:
    (out / "legacy_collisions.json").write_text('{"rewire": {"inert_collisions": 3}}')
    raise SystemExit
ext = "dst.u32" if a.method.startswith("rewire") else "u16"
for i in ["hub"] if a.hub_only else [int(x) for x in a.index.split(",")]:
    stem = f"{a.method}.{i}"
    data = hashlib.sha256(stem.encode()).digest() * 4
    (out / f"{stem}.{ext}").write_bytes(data)
    (out / f"{stem}.json").write_text(json.dumps({
        "method": a.method, "role": "hub" if i == "hub" else "spoke", "index": None if i == "hub" else i,
        "file": f"{stem}.{ext}", "file_sha256": hashlib.sha256(data).hexdigest(),
        "edges_changed_frac": 0.1 + (0 if i == "hub" else i) / 1000}))
print("mock draws", a.method, a.index or "hub")
