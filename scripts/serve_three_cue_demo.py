"""Serve the three-cue presentation and run small, local MuJoCo comparisons."""
import argparse
import json
import os
import re
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from export_three_cue_replay import load_trial
from run_three_cue_dry import ROOT
from three_cue_contrasts import endpoint

SITE = ROOT / "site"
ASSETS = SITE / "public/three-cue"
FILES = {
    "/benchmarks.html": ("benchmarks.html", "text/html"),
    "/benchmarks.js": ("benchmarks.js", "text/javascript"),
    "/benchmark-replays.json": ("benchmark-replays.json", "application/json"),
    "/benchmark-references.json": ("benchmark-references.json", "application/json"),

    "/vinegar.html": ("vinegar.html", "text/html"),
    "/vinegar.js": ("vinegar.js", "text/javascript"),
    "/vinegar-poses.json": ("vinegar-poses.json", "application/json"),
    "/vinegar-data.json": ("vinegar-data.json", "application/json"),

    "/": ("demo.html", "text/html"),
    "/demo.html": ("demo.html", "text/html"),
    "/demo.js": ("demo.js", "text/javascript"),
    "/demo-data.js": ("demo-data.js", "text/javascript"),
    "/replay.css": ("replay.css", "text/css"),
    "/demo.css": ("demo.css", "text/css"),
    "/index.html": ("index.html", "text/html"),
    "/replay-data.js": ("replay-data.js", "text/javascript"),
    "/replay.js": ("replay.js", "text/javascript"),
    "/live.html": ("live.html", "text/html"),
    "/live.js": ("live.js", "text/javascript"),
    "/live-preview.json": ("live-preview.json", "application/json"),
    "/live-preview-female.json": ("live-preview-female.json", "application/json"),
    "/live-preview-food.json": ("live-preview-food.json", "application/json"),
}
BODY_FILES = {
    "/body/cuticle_detail.png": "image/png",
    "/body/blender/agx-look.png": "image/png",
    "/body/blender/arena.json": "application/json",
    "/body/blender/arena.mesh": "application/octet-stream",
    "/body/blender/fly.json": "application/json",
    "/body/blender/fly.mesh": "application/octet-stream",
}
COMPARISONS = {
    "wiring": (("native", "intact"), ("global", "intact")),
    "A": (("native", "intact"), ("native", "A")),
    "B": (("native", "intact"), ("native", "B")),
    "AB": (("native", "intact"), ("native", "AB")),
}


def paired_result(trial, blank):
    meta, sham = trial["meta"], blank["meta"]
    if any(meta[k] != sham[k] for k in ("wiring", "seed", "mujoco", "neuron_ids_sha256", "weights_sha256")):
        raise ValueError("Cue and blank must share engine, wiring, seed, and neuron order")
    if trial["poses"][:21] != blank["poses"][:21] or trial["spikes"][:20] != blank["spikes"][:20]:
        raise ValueError("Cue and blank differ before onset")
    return {
        "score": endpoint(meta, sham),
        "spikes": sum(trial["spikes"][20:]) - sum(blank["spikes"][20:]),
        "trial": trial["poses"],
        "blank": blank["poses"],
        "population": trial["spikes"],
        "blankPopulation": blank["spikes"],
        "version": meta["mujoco"],
        "cutEdges": meta.get("cut_edges", 0),
        "target": meta["target"],
    }


def latest_pose(path):
    if path is None or not path.exists():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        for line in reversed(stream.read().splitlines()):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def public_job(job):
    snapshot = {key: value for key, value in job.items() if not key.startswith("_")}
    snapshot["results"] = list(snapshot["results"])
    return snapshot


def record(out, graph, arm, seed, cue, job):
    job["message"] = f"Seed {seed} · {graph} · {arm} · {cue}"
    command = ["node", "scripts/three_cue_trial.mjs", str(out), graph, str(seed), cue]
    if arm != "intact":
        command.append(str(ROOT / f"config/three_cue_masks/{arm}.json"))
    stream = out / f"pose-{job['completed']}.ndjson"
    job["_pose_path"] = stream
    with (out / "worker.log").open("a") as log:
        subprocess.run(command, cwd=SITE, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, THREE_CUE_POSE_STREAM=str(stream)),
                       timeout=600, check=True)
    job["_last_pose"] = latest_pose(stream)
    job["completed"] += 1
    key = f"{graph}-{seed}-{cue}" + (f"-{arm}" if arm != "intact" else "")
    return load_trial(out, key)


def compare(out, cue, comparison, repeats, job):
    """Record each arm's blank and cue before emitting a completed seed block."""
    total = 4 * repeats
    for seed in range(701, 701 + repeats):
        arms = []
        for graph, arm in COMPARISONS[comparison]:
            recordings = {stimulus: record(out, graph, arm, seed, stimulus, job)
                          for stimulus in ("blank", cue)}
            arms.append(paired_result(recordings[cue], recordings["blank"]))
        job["results"].append({"seed": seed, "arms": arms})
    job.update(message=f"Collected {total} trials", state="complete")


class DemoHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_bytes(status, "application/json", json.dumps(data).encode())

    def do_GET(self):
        if self.path in FILES:
            name, mime = FILES[self.path]
            self.send_bytes(200, mime, (ASSETS / name).read_bytes())
        elif self.path in BODY_FILES:
            self.send_bytes(200, BODY_FILES[self.path], (SITE / "public" / self.path[1:]).read_bytes())
        elif self.path == "/arena-renderer/THIRD_PARTY_LICENSES.md":
            self.send_bytes(200, "text/plain", (ASSETS / self.path[1:]).read_bytes())
        elif re.fullmatch(r"/arena-renderer/(?:assets/)?[A-Za-z0-9_.-]+\.js", self.path):
            bundle = ASSETS / self.path[1:]
            if not bundle.is_file():
                self.send_error(404)
                return
            self.send_bytes(200, "text/javascript", bundle.read_bytes())
        elif self.path == "/api/demo":
            job = self.server.job
            payload = public_job(job) if job is not None and job["total"] > 1 else None
            self.send_json(200, {"live": self.server.live, "job": payload})
        elif self.path == "/api/live":
            job = self.server.job
            if job is None:
                self.send_json(200, {"live": self.server.live, "status": None})
                return
            try:
                frame = latest_pose(job.get("_pose_path")) if job["state"] == "running" else job.get("_last_pose")
            except FileNotFoundError:
                frame = job.get("_last_pose")
            self.send_json(200, {"live": True, "status": {
                "state": job["state"], "message": job["message"], "completed": job["completed"],
                "total": job["total"], "frame": frame,
            }})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/demo" or not self.server.live:
            self.send_error(404)
            return
        if self.headers.get("Host") != self.server.host or self.headers.get("Origin") != f"http://{self.server.host}":
            self.send_json(403, {"error": "Open the local demo address to start a run."})
            return
        if self.server.job and self.server.job["state"] == "running":
            self.send_json(409, {"error": "A small batch is already running."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1024:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            cue, comparison, repeats = body["cue"], body["comparison"], body["repeats"]
            single = body.get("single", False)
            if type(single) is not bool:
                raise ValueError
            if cue not in ("loom", "female", "food"):
                raise ValueError
            if comparison not in COMPARISONS and not (single and comparison == "intact"):
                raise ValueError
            if type(repeats) is not int or repeats not in (1, 2):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "Choose a cue, comparison, and one or two paired seeds."})
            return
        job = {"state": "running", "cue": cue, "comparison": comparison, "message": "Starting MuJoCo",
               "completed": 0, "total": 1 if single else 4 * repeats, "results": []}
        self.server.job = job

        def run():
            try:
                with tempfile.TemporaryDirectory(prefix="three-cue-demo-") as directory:
                    out = Path(directory)
                    if single:
                        graph, arm = ("native", "intact") if comparison == "intact" else COMPARISONS[comparison][1]
                        record(out, graph, arm, 701, cue, job)
                        job.update(message="Recorded one trial", state="complete")
                    else:
                        compare(out, cue, comparison, repeats, job)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"Live demo failed: {error}", flush=True)
                job.update(state="failed", message="MuJoCo failed. Check the local server terminal.")

        Thread(target=run, daemon=True).start()
        self.send_json(202, public_job(job))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--replay-only", action="store_true", help="Serve the public comparison and replay without live controls")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        server.live = not args.replay_only
        server.job = None
        print(f"Three-cue demo at http://{server.host}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
