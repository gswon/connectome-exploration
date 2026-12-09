"""Verify full recordings and calculate per-seed matched neural and behavioral contrasts."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark_inference import family_contrasts, dissociation
from benchmark_campaign import BLANK, DATA, ROOT, graph_arrays
from score_vinegar import score


def sha(data):
    return hashlib.sha256(data).hexdigest()


def populations():
    d = json.loads((DATA / "meta.json").read_text())
    n = d["N"]
    ids = np.fromfile(DATA / "neurons.bin", "<i8", count=n, offset=8)
    side = np.fromfile(DATA / "neurons.bin", "u1", count=n, offset=8 + 32*n)
    types = np.asarray(d["types"])
    ptr = np.fromfile(DATA / "graph_w3.bin", "<u4", count=n+1, offset=8)
    indices, _ = graph_arrays()
    groups = {}
    for bench, mask in [("looming", types == "LPLC2"), ("pursuit", types == "LC10a"),
                        ("vinegar", np.array([t == "KCg" or t.startswith("KCg-") for t in d["types"]]))]:
        cells = np.flatnonzero(mask)
        partners = np.unique(np.concatenate([indices[ptr[i]:ptr[i+1]] for i in cells]))
        groups[bench] = {"primary": cells, "downstream": partners[~mask[partners]]}
        if bench == "pursuit":
            groups[bench].update(left=cells[side[cells] == 1], right=cells[side[cells] == 2])
            if len(groups[bench]["left"]) + len(groups[bench]["right"]) != len(cells):
                raise ValueError("Unassigned LC10a hemisphere")
    if [len(groups[b]["primary"]) for b in ("looming","pursuit","vinegar")] != [185,275,1557]:
        raise ValueError("Unexpected population annotation")
    return sha(ids), groups


def read_trial(path, row, graph, ids_hash, groups, mask_ids, archive=False, replay=False):
    m = json.loads((path / "trial.json").read_text())
    bench = row["benchmark"]
    raw = gzip.decompress((path / "counts.u8.gz").read_bytes())
    matrix = np.frombuffer(raw, np.uint8).reshape(m["shape"])
    expected = (row["seed"], row["cue"], row["arm"], row["state"], graph["wiring"], graph["indices"], graph["weights"])
    actual = (m["seed"], m["cue"], m["lesion"], m.get("state","baseline"), m["wiring"], m["indices_sha256"], m["weights_sha256"])
    if (actual != expected or m["mujoco"] != "3.13.0" or m["binMs"] != 50 or m["countPopulation"] != "all"
        or m["neuron_ids_sha256"] != ids_hash or matrix.shape[1] != 165122 or sha(raw) != m["counts_sha256"]
        or mask_ids != m["lesion_body_ids"] or bool(mask_ids) != (m["cut_edges"] > 0)):
        raise ValueError(f"Incompatible recording {path}")
    start = m["firstBinStartMs"]
    ends = start + np.arange(1,len(matrix)+1)*50
    if start != -m["onset"] or not all(p["alive"] for p in m["poses"]) or [p["ms"] for p in m["poses"]] != [start,*ends]:
        raise ValueError(f"Incomplete baseline or pose log {path}")
    if not archive:
        legs = []
        with gzip.open(path / "poses.ndjson.gz", "rt") as f:
            for t in range(start, int(ends[-1])+1, 25):
                pose = json.loads(next(f))
                if replay and t > start and (t-start)%50 == 0:
                    legs.append(pose["legs"])
                if (pose["ms"], pose["seed"], pose["cue"]) != (t,m["seed"],m["cue"]) or not pose["bodies"]:
                    raise ValueError(f"Unsynchronized body transforms {path}")
            if next(f, None):
                raise ValueError(f"Extra frames {path}")
        m["legs"] = legs
    if bench == "vinegar":
        if len(ends) != 200 or start != -4000 or len(m["driveLog"]) != len(ends):
            raise ValueError(f"Short vinegar recording {path}")
        for t, d in zip(ends, m["driveLog"]):
            if (d["binEndMs"] != t or d["strength"] != int(row["cue"]=="pulse" and 0<t<=3000)
                or not d["ratesHz"]["left"] or d["ratesHz"]["right"] != d["ratesHz"]["left"]):
                raise ValueError(f"Incorrect bilateral drive {path}")
    else:
        frames = m["retina"]
        if [r["ms"] for r in frames] != list(range(start, int(ends[-1]),20)) or m["directVisualPopulationIndices"]:
            raise ValueError(f"Unexpected visual drive {path}")
        visible = [r for r in frames if r["visible"]]
        if bool(visible) == row["cue"].endswith("Blank") or any(r["darkColumns"] for r in frames if not r["visible"]):
            raise ValueError(f"Incorrect retinal control {path}")
        if visible and max(r["darkColumns"] for r in visible) == 0:
            raise ValueError(f"Stimulus missed both eyes {path}")
        if bench == "looming" and visible:
            scale = [r["diameter"] for r in visible]
            if row["cue"] == "contraction":
                scale.reverse()
            if not np.all(np.diff(scale)>=-1e-8) or not np.allclose([scale[0], scale[-1]], [5,90]):
                raise ValueError(f"Incorrect disk trajectory {path}")
    traces = {k: matrix[:,v].mean(axis=1)*20 for k,v in groups[bench].items()}
    pose = m["poses"]
    yaw_rate = np.diff(np.unwrap([p["yaw_rad"] for p in pose])) / .05
    if bench == "pursuit":
        phase = np.clip(ends-25,0,2000)
        bearing = -37.5 + .075*np.minimum(phase,2000-phase)
        traces["steering_rad_s"] = yaw_rate * np.sign(bearing)
    traces["takeoffs"] = np.diff([p.get("takeoffs",0) for p in pose])
    traces["jumps"] = np.diff([p.get("jumps",0) for p in pose])
    if archive:
        traces.pop("takeoffs")
        traces.pop("jumps")
    return m, ends, sha(matrix[ends<=0]), traces


def differences(a, b):
    return {k:a[k]-b[k] for k in a.keys() & b.keys()}


def collect(manifest, folder, include_native, replay=False):
    ids_hash, groups = populations()
    rows, draws = list(manifest["trials"]), dict(manifest["draws"])
    if include_native:
        if "native" not in draws:
            raise ValueError("Missing native reference wiring")
        for cue in ["pulse","pulseBlank"]:
            rows.append(dict(benchmark="vinegar",spec="native",seed=701,arm="intact",state="baseline",
                             cue=cue,key="native-701-"+cue, archive=True))
    records, comparisons, metrics, views = {}, [], {}, []
    for row in rows:
        archive = row.get("archive",False)
        path = (ROOT/"results/vinegar" if archive else folder) / row["key"]
        ids = json.loads((ROOT / manifest["masks"][row["arm"]]).read_text())["body_ids"]
        m, ends, pre, traces = read_trial(path,row,draws[row["spec"]],ids_hash,groups,ids,archive,replay)
        bench, spec, seed, arm, state, cue = (row[k] for k in ("benchmark","spec","seed","arm","state","cue"))
        key = (bench,spec,seed,arm,state,cue)
        if key in records:
            raise ValueError(f"Duplicate condition {key}")
        retina = m.get("retina")
        screen_hash = sha(json.dumps(retina,separators=(",",":")).encode()) if retina else None
        motion_end = retina[0]["motionEnd"] if retina else None
        records[key] = (pre,traces,m.get("stateDrive"),screen_hash,motion_end)
        if not replay:
            continue
        views.append({**row,"wiring":m["wiring"],"times":ends.tolist(),"legs":m.get("legs"),"poses":m["poses"],"cutEdges":m["cut_edges"],
                      "traces":{k:v.tolist() for k,v in traces.items()},"retina":m.get("retina"),"drive":m.get("driveLog")})
    for key,(pre,traces,drive,screen_hash,motion_end) in records.items():
        bench,spec,seed,arm,state,cue = key
        if cue == BLANK[bench]:
            continue
        baseline, sham, sham_drive, _, _ = records[(*key[:-1],BLANK[bench])]
        if pre != baseline or drive != sham_drive:
            raise ValueError(f"Unmatched prestimulus spikes or state {key}")
        if bench=="pursuit" and state=="courtshipProxy":
            base = records[(bench,spec,seed,arm,"baseline",cue)][3]
            if base != screen_hash or not drive["bodyIds"] or drive["hz"] <= 0:
                raise ValueError(f"Unmatched target or missing proxy {key}")
        first = -4000 if bench=="vinegar" else -2000
        ends = first + 50*np.arange(1,len(traces["primary"])+1)
        lo,hi = (2000,motion_end+1000) if bench=="looming" else (0,3000 if bench=="vinegar" else 2000)
        window = (ends>lo)&(ends<=hi)
        diff = {k:traces[k]-sham[k] for k in traces}
        stats = {k:float(v[window].sum() if k in ("jumps","takeoffs") else v[window].mean()) for k,v in diff.items()}
        stats["peak_primary"] = float(diff["primary"][window].max())
        metrics[key]=stats
        comparisons.append(dict(condition=key, contrast="stimulus_minus_blank",values=stats,
                                traces={k:v.tolist() for k,v in diff.items()}))
    for key,values in metrics.items():
        bench,spec,seed,arm,state,cue=key
        for contrast,other in [
            ("lesion_minus_intact",(bench,spec,seed,"intact",state,cue)),
            ("wiring_minus_native",(bench,"native",seed,arm,state,cue)),
            ("state_minus_baseline",(bench,spec,seed,arm,"baseline",cue)),
            ("expansion_minus_control",(bench,spec,seed,arm,state,"contraction")),
            ("expansion_minus_luminance",(bench,spec,seed,arm,state,"luminance"))]:
            if contrast.startswith("expansion") and cue != "expansion":
                continue
            if key != other and other in metrics:
                comparisons.append(dict(condition=key, contrast=contrast,values=differences(values,metrics[other])))
    return comparisons, views


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--native-701",action="store_true")
    p.add_argument("--replay",type=Path)
    p.add_argument("--held-out-seeds",type=int,nargs="+",default=[])
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    contrasts,views=collect(manifest,args.folder,args.native_701,bool(args.replay))
    vinegar=score(ROOT/"results/vinegar","native",[701,702])
    if round(vinegar["pearson"],3)!=0.161:
        raise ValueError("Archived vinegar score changed")
    args.output.write_text(json.dumps(dict(nativeVinegarPearson=vinegar["pearson"], contrasts=contrasts,
                                          family=family_contrasts(contrasts,manifest["draws"]),
                                          dissociation=dissociation(contrasts,args.held_out_seeds)),allow_nan=False))
    if args.replay:
        by_condition = {tuple(c["condition"]):c for c in contrasts if c["contrast"]=="stimulus_minus_blank"}
        for r in views:
            k=tuple(r[f] for f in ("benchmark","spec","seed","arm","state","cue"))
            if k in by_condition:
                r["adjusted"]=by_condition[k]["values"]
        args.replay.write_text(json.dumps(views,separators=(",",":"),allow_nan=False))
