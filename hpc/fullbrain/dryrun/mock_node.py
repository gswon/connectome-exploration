"""Mock `node` for dry runs of the job scripts: writes records in the layout of site/scripts/fullbrain/fb_*.mjs.

Follows the real runners where the job scripts depend on them: seeds = --seeds or panel.seeds, and --band appends
the band seeds (it does not replace them); --exp/--stimuli select panel stimuli; --map writes
<method>.<index>.<stim>.s<seed>[.g<gain>].f32; --out appends. Any other script (mj_node_test, fb_panel_build) exits 0.
"""
import json
import random
import struct
import sys
from pathlib import Path

argv = sys.argv[1:]
script = argv[0] if argv else ""
if not script.endswith(("fb_openloop.mjs", "fb_loom.mjs", "fb_record.mjs")):
    print("mock node:", script)
    sys.exit(0)
opts, k = {}, 1
while k < len(argv):
    key = argv[k][2:]
    if k + 1 < len(argv) and not argv[k + 1].startswith("--"):
        opts[key], k = argv[k + 1], k + 2
    else:
        opts[key], k = True, k + 1
panel = json.load(open(opts.get("panel", "config/fullbrain_panel.json")))
g = opts.get("graph", "native")
if g == "native":
    m, i = "native", 0
else:
    m, i = Path(g).name.rsplit(".", 1)[0], int(Path(g).name.rsplit(".", 1)[1])
    side = json.loads(Path(g + ".json").read_text())
    assert (Path(g).parent / side["file"]).exists(), f"missing draw array for {g}"
gain = float(opts.get("gain", 1))
seeds = [int(s) for s in opts["seeds"].split(",")] if "seeds" in opts else list(panel["seeds"])
if "band" in opts:
    band = panel["band"]["seeds"] if opts["band"] == "all" else [int(s) for s in str(opts["band"]).split(",")]
    seeds += [s for s in band if s not in seeds]
rnd = random.Random(f"{m}.{i}.{gain}")
out = Path(opts["out"])
out.parent.mkdir(parents=True, exist_ok=True)
if script.endswith("fb_record.mjs"):
    out.write_text(json.dumps({"secs": 4, "window": 50, "seed": 1101, "runs": {f"threat/{opts['cond']}": {"timeline": []}}, "meta": {}}))
    sys.exit(0)
with open(out, "a") as f:
    if script.endswith("fb_loom.mjs"):
        for s in seeds:
            lm = [{"at_ms": 2000, "escaped": rnd.random() < .5, "gf_max": rnd.random() * 200,
                   "lplc2": {"pre": 5, "loom": 100}, "lc4": {"pre": 2, "loom": 20}}]
            f.write(json.dumps({"exp": "E2", "method": m, "index": i, "gain": gain, "seed": s, "n_looms": 1,
                                "escapes": sum(x["escaped"] for x in lm), "looms": lm, "false_alarms": 0}) + "\n")
        sys.exit(0)
    stims = panel["stimuli"]
    if "stimuli" in opts:
        stims = [s for s in stims if s["id"] in opts["stimuli"].split(",")]
    if "exp" in opts:
        stims = [s for s in stims if s.get("exp") in opts["exp"].split(",")]
    for s in seeds:
        for st in stims:
            drive_ms = st.get("drive_ms", 1000)
            pools = {k: {"n": len(v), "rest_spikes": rnd.randint(0, 9) * len(v), "drive_spikes": rnd.randint(0, 60) * len(v)}
                     if v else None for k, v in panel["pools"].items()}
            grp = lambda n: [{"n": 5, "rest_spikes": 4, "drive_spikes": rnd.randint(0, 40)} for _ in range(n)]
            f.write(json.dumps({
                "exp": st["exp"], "method": m, "index": i, "gain": gain, "tag": None, "stim": st["id"], "seed": s,
                "band": True if s in panel["band"]["seeds"] and "band" in opts else None, "rate_hz": st.get("rate_hz", 100),
                "windows_ms": {"settle": [0, 200], "rest": [200, 700], "drive": [700, 700 + drive_ms]}, "pools": pools,
                "all": {"n": 1000, "rest_spikes": 2000, "drive_spikes": 9000},
                "pos_excess": {"U": rnd.random() * 50, "E": 100 + rnd.random() * 50}, "neg_excess": {"U": 1.0, "E": 3.0},
                "n_pos": 10, "area": grp(17), "superclass": grp(27), "legpool": grp(6),
                "timecourse": {"bin_ms": 50, "area": [[rnd.randint(0, 9) for _ in range(30)] for _ in range(17)]}}) + "\n")
            if "map" in opts:
                Path(opts["map"]).mkdir(parents=True, exist_ok=True)
                sfx = "" if gain == 1 else f".g{gain:g}"
                (Path(opts["map"]) / f"{m}.{i}.{st['id']}.s{s}{sfx}.f32").write_bytes(
                    struct.pack("<8f", *[rnd.random() * 30 for _ in range(7)], float("nan")))
