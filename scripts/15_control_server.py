"""Local control server: lets the online-rl.html dashboard list environments/runs and start/stop
training runs without a terminal. Python stdlib only (http.server + subprocess) -- no new dependency
(confirmed: no Flask/FastAPI/uvicorn anywhere in .venv).

Run alongside `npm run dev` (not `vite preview`, which serves a built, unchanging snapshot -- same
caveat as scripts/14_export_online_rl.py --watch):
    .venv/bin/python scripts/15_control_server.py [--port 8787]

Endpoints (CORS-open, JSON in/out):
    GET  /envs                 curated preset environment list (all three suites)
    GET  /runs                 current results/online_rl/ index (re-exports via scripts/14_* first)
    POST /train                {env, epochs, episodes_per_epoch, run_name?, resume_from?, use_cx?,
                                 k_steps?, max_steps?} -> spawns scripts/12_online_rl.py in the
                                 background, returns {run_name} immediately
    GET  /status?run=<name>    {running, exit_code, latest_epoch, latest_episode, latest_return}
    POST /stop?run=<name>      terminates that run's subprocess
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from mcns_nulls.graph import PROJECT

RESULTS = PROJECT / "results/online_rl"
RUNNING: dict[str, subprocess.Popen] = {}

ENV_PRESETS = [
    {"env": "neurogym:PerceptualDecisionMaking-v0", "label": "NeuroGym: Perceptual decision-making",
     "use_cx": True, "k_steps": 10, "max_steps": 60},
    {"env": "neurogym:DelayMatchSample-v0", "label": "NeuroGym: Delayed match-to-sample",
     "use_cx": True, "k_steps": 10, "max_steps": 80},
    {"env": "gym:CartPole-v1", "label": "Gymnasium: CartPole", "use_cx": False, "k_steps": 5, "max_steps": 200},
    {"env": "gym:MountainCarContinuous-v0", "label": "Gymnasium: Mountain Car (continuous)",
     "use_cx": False, "k_steps": 5, "max_steps": 500},
    {"env": "vizdoom:VizdoomDefendCenter-v1", "label": "VizDoom: Defend the Center (play the game)",
     "use_cx": False, "k_steps": 5, "max_steps": 300},
    {"env": "vizdoom:VizdoomBasic-v1", "label": "VizDoom: Basic (cheap compatibility check)",
     "use_cx": False, "k_steps": 5, "max_steps": 100},
]

# scripts/09_export_surrogates.py already loads a numbered sibling script this exact way.
_spec = importlib.util.spec_from_file_location("export14", PROJECT / "scripts/14_export_online_rl.py")
export14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export14)


def _latest_log_row(run_name: str) -> dict | None:
    log_path = RESULTS / run_name / "log.csv"
    if not log_path.exists():
        return None
    import csv
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def _status(run_name: str) -> dict:
    proc = RUNNING.get(run_name)
    running = proc is not None and proc.poll() is None
    exit_code = None if proc is None else proc.poll()
    row = _latest_log_row(run_name)
    return {"run": run_name, "running": running, "exit_code": exit_code,
            "latest_epoch": int(row["epoch"]) if row else None,
            "latest_episode": int(row["episode"]) if row else None,
            "latest_return": float(row["total_reward"]) if row else None}


def _start_training(body: dict) -> dict:
    env = body["env"]
    run_name = body.get("run_name") or f"{re.sub('[^A-Za-z0-9_.-]', '_', env)}_{time.strftime('%Y%m%d-%H%M%S')}"
    if run_name in RUNNING and RUNNING[run_name].poll() is None:
        raise ValueError(f"run {run_name!r} is already in progress")
    cmd = [sys.executable, str(PROJECT / "scripts/12_online_rl.py"), "--env", env, "--run-name", run_name,
           "--epochs", str(body.get("epochs", 1)),
           "--episodes-per-epoch", str(body.get("episodes_per_epoch", 50))]
    if not body.get("use_cx", True):
        cmd.append("--no-cx")
    if body.get("resume_from"):
        cmd += ["--resume", body["resume_from"]]
    for flag, key in [("--k-steps", "k_steps"), ("--max-steps", "max_steps"), ("--seed", "seed"),
                       ("--alpha-critic", "alpha_critic"), ("--alpha-actor", "alpha_actor"),
                       ("--gamma", "gamma"), ("--lam", "lam")]:
        if key in body:
            cmd += [flag, str(body[key])]
    out_dir = RESULTS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout = open(out_dir / "stdout.log", "w")
    proc = subprocess.Popen(cmd, cwd=PROJECT, stdout=stdout, stderr=subprocess.STDOUT)
    RUNNING[run_name] = proc
    return {"run_name": run_name, "pid": proc.pid, "cmd": cmd}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        try:
            if url.path == "/envs":
                self._send(200, ENV_PRESETS)
            elif url.path == "/runs":
                self._send(200, export14.export_all())
            elif url.path == "/status":
                run = qs.get("run", [None])[0]
                if not run:
                    raise ValueError("missing ?run=")
                self._send(200, _status(run))
            else:
                self._send(404, {"error": f"no such endpoint {url.path!r}"})
        except Exception as e:
            self._send(400, {"error": str(e)})

    def do_POST(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        try:
            if url.path == "/train":
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else {}
                self._send(200, _start_training(body))
            elif url.path == "/stop":
                run = qs.get("run", [None])[0]
                proc = RUNNING.get(run)
                if proc is None:
                    raise ValueError(f"no tracked run {run!r} (restarting this server forgets in-progress runs)")
                proc.terminate()
                self._send(200, {"run": run, "stopped": True})
            else:
                self._send(404, {"error": f"no such endpoint {url.path!r}"})
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, fmt, *args):
        print(f"[control-server] {self.address_string()} {fmt % args}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"control server on http://127.0.0.1:{args.port} (Ctrl-C to stop; "
          f"restarting forgets which runs are in-progress, though their files on disk are untouched)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
