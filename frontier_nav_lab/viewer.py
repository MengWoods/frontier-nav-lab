"""Local HTTP interface for interactive simulation and recorded episodes."""

from errno import EADDRINUSE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .env import RobotEnv
from .runner import Episode, FRONTIER_ALGORITHMS, LEARNED_ALGORITHMS, load_checkpoint, robot_settings
from .sim import DT, MAPS, SPLITS, MAX_OBSTACLES


def serve(port, runs):
    static = Path(__file__).with_name("static")
    runs = Path(runs).resolve()
    maps = MAPS + SPLITS["test"]
    lock = Lock()
    episodes = {}
    process = None
    active_run = None

    def start_training(data):
        nonlocal process, active_run
        if process is not None and process.poll() is None:
            raise ValueError("A viewer training run is already active.")
        name, algorithm = data.get("map"), data.get("algorithm")
        seed, steps, obstacles = (data.get(key) for key in ("seed", "steps", "obstacles"))
        if name not in MAPS or algorithm not in LEARNED_ALGORITHMS:
            raise ValueError("Choose a training map and algorithm. Held-out maps are for evaluation.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Choose a valid layout seed.")
        if steps is not None and (type(steps) is not int or steps < 2):
            raise ValueError("Choose at least two policy decisions.")
        if type(obstacles) is not int or not 0 <= obstacles <= MAX_OBSTACLES:
            raise ValueError(f"Choose between 0 and {MAX_OBSTACLES} moving obstacles.")
        run = f"{algorithm}-{uuid4().hex[:12]}"
        command = [sys.executable, "-m", "frontier_nav_lab", "train", "--preset", "single",
                   "--map", name, "--algorithm", algorithm, "--seed", str(seed),
                   "--obstacles", str(obstacles), "--trace",
                   "--stop-file", str(runs / (run + ".stop")),
                   "--out", str(runs / (run + ".zip"))]
        command.extend(["--continuous"] if steps is None else ["--steps", str(steps)])
        integer_options = [
            ("maxSteps", "--max-steps", 1, "Physics ticks per episode"),
            ("batchSize", "--batch-size", 1 if algorithm == "sac" else 2, "Batch size"),
        ]
        if algorithm == "sac":
            integer_options.extend([("learningStarts", "--learning-starts", 0, "Warmup decisions"),
                                    ("bufferSize", "--buffer-size", 1, "Replay buffer capacity")])
        else:
            integer_options.extend([("rolloutSteps", "--rollout-steps", 2, "Rollout decisions"),
                                    ("epochs", "--epochs", 1, "Epochs per update")])
        for key, flag, minimum, label in integer_options:
            if key in data:
                value = data[key]
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{label} must be a whole number of at least {minimum}.")
                command.extend((flag, str(value)))
        if algorithm != "sac" and data.get("batchSize", 2) > data.get("rolloutSteps", 256):
            raise ValueError("PPO batch size must fit in the rollout.")

        for key, flag, label in (
            ("learningRate", "--learning-rate", "Learning rate"),
            ("gamma", "--gamma", "Discount factor"),
            ("stepReward", "--step-reward", "Tick reward"),
            ("collisionPenalty", "--collision-penalty", "Collision reward"),
            ("goalReward", "--goal-reward", "Goal reward"),
            ("shaping", "--shaping", "Distance shaping"),
        ):
            if key not in data:
                continue
            value = data[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{label} must be finite.")
            if key == "learningRate" and not 0 < value <= 1:
                raise ValueError("Learning rate must be greater than zero and at most one.")
            if key == "gamma" and not 0 <= value <= 1:
                raise ValueError("Discount factor must be between zero and one.")
            command.extend((flag, str(value)))
        if data.get("robotSpeed") is not None:
            speed = float(data["robotSpeed"])
            if not 0.05 <= speed <= 2:
                raise ValueError("Choose a speed between 0.05 and 2.0 m/s.")
            command.extend(("--max-speed", str(speed)))
        for key, flag in (("randomStart", "--random-start"), ("randomGoal", "--random-goal")):
            if data.get(key):
                command.append(flag)
        runs.mkdir(parents=True, exist_ok=True)
        if active_run:
            (runs / (active_run["run"] + ".stop")).unlink(missing_ok=True)
        process = subprocess.Popen(command, start_new_session=True)
        active_run = {"run": run, "checkpoint": run + ".zip", "budget": steps, "decisions": 0,
                      "outcomes": dict.fromkeys(("goal", "collision", "timeout"), 0), "managed": True}
        return active_run

    def request_training_stop(run):
        if not isinstance(run, str) or not re.fullmatch(r"[a-z0-9-]+", run):
            raise ValueError("Unknown training run.")
        if active_run and run == active_run["run"]:
            if process.poll() is not None:
                raise ValueError("This training run has already ended.")
        else:
            path = (runs / (run + ".training.json")).resolve()
            if path.parent != runs or not path.is_file():
                raise ValueError("This training run is unavailable.")
            progress = json.loads(path.read_text())
            if not progress.get("managed") or progress.get("status") != "training":
                raise ValueError("This training run is no longer active or was started outside this viewer.")
        (runs / (run + ".stop")).touch()

    def training_status(run):
        with lock:
            active = active_run
            exit_code = process.poll() if process is not None else None
            stopping = False
            if active:
                marker = runs / (active["run"] + ".stop")
                if exit_code is None:
                    stopping = marker.exists()
                else:
                    marker.unlink(missing_ok=True)
        if run or (active and exit_code is None):
            run = run or active["run"]
            if not re.fullmatch(r"[a-z0-9-]+", run):
                raise ValueError("Unknown training run.")
            candidates = [runs / (run + ".training.json")]
        else:
            candidates = sorted((p for p in runs.rglob("*.training.json") if runs in p.resolve().parents),
                                key=lambda p: p.stat().st_mtime, reverse=True)
        for path in candidates:
            if runs not in path.resolve().parents:
                continue
            try:
                progress = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            progress["run"] = path.relative_to(runs).as_posix().removesuffix(".training.json")
            if active and active["run"] == progress["run"]:
                progress["managed"] = True
                if progress["status"] == "training":
                    if exit_code is not None:
                        progress["status"] = "failed"
                    elif stopping:
                        progress["status"] = "stopping"
            elif progress.get("managed") and progress["status"] == "training":
                if (runs / (progress["run"] + ".stop")).exists():
                    progress["status"] = "stopping"
            return progress
        if active and active["run"] == run:
            status = "starting" if exit_code is None else "failed"
            return active | {"status": "stopping" if stopping else status}
        return None

    def reset(data):
        name = data.get("map", "room")
        if name not in maps:
            raise ValueError("Unknown map.")
        seed = int(data.get("seed", 0))
        if not 0 <= seed < 2**32:
            raise ValueError("Seed must be between 0 and 4294967295.")
        name_or_baseline = data.get("checkpoint")
        algorithm, model = "baseline", None
        path = None
        if name_or_baseline:
            path = (runs / name_or_baseline).resolve()
            if runs not in path.parents or path.suffix != ".zip":
                raise ValueError("Select a checkpoint inside the runs directory.")
            algorithm, model = load_checkpoint(path)
        speed, acceleration, max_steps = robot_settings(path)
        override = data.get("robotSpeed")
        env = RobotEnv((name,), algorithm in FRONTIER_ALGORITHMS,
                       bool(data.get("randomStart")), bool(data.get("randomGoal")),
                       max_steps=max_steps, max_speed=speed if override is None else float(override),
                       wheel_acceleration=acceleration)
        count = data.get("obstacles")
        if count is not None and (type(count) is not int or not 0 <= count <= MAX_OBSTACLES):
            raise ValueError(f"Choose between 0 and {MAX_OBSTACLES} moving obstacles.")
        env.reset(seed=seed, options={"map": name, "layout_seed": seed, "obstacle_count": count})
        return Episode(env, algorithm, model)

    def state(episode):
        return {"scene": episode.scene(), "frame": episode.frame(),
                "trajectory": episode.env.sim.trajectory.copy()}

    def catalog(suffix, eligible):
        files = []
        for path in runs.rglob(f"*{suffix}"):
            if runs in path.resolve().parents and eligible(path):
                files.append(path.relative_to(runs).as_posix())
        return sorted(files)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if urlsplit(self.path).path in ("/api/tick", "/api/training", "/api/training-frames") and "200" in args:
                return
            super().log_message(fmt, *args)

        def reply(self, body, content_type="application/json", status=200):
            if content_type == "application/json":
                body = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/style.css": ("style.css", "text/css; charset=utf-8")}
            if url.path in assets:
                name, kind = assets[url.path]
                self.reply((static / name).read_bytes(), kind)
            elif url.path == "/api/catalog":
                self.reply({"maps": maps, "testMaps": SPLITS["test"],
                            "continuousTraining": True,
                            "checkpoints": catalog(".zip", lambda p: p.with_suffix(".json").exists()),
                            "replays": catalog(".replay.json", lambda _: True)})
            elif url.path == "/api/training":
                try:
                    self.reply(training_status(parse_qs(url.query).get("run", [""])[0]))
                except (ValueError, OSError) as error:
                    self.reply({"error": str(error)}, status=400)
            elif url.path == "/api/training-frames":
                query = parse_qs(url.query)
                path = (runs / (query.get("run", [""])[0] + ".training.jsonl")).resolve()
                try:
                    offset = int(query.get("offset", ["0"])[0])
                    limit = max(1, min(2048, int(query.get("limit", ["32"])[0])))
                    if runs not in path.parents or offset < 0:
                        raise ValueError("Invalid training trace position.")
                    frames = []
                    with path.open("rb") as trace:
                        if offset:
                            trace.seek(offset - 1)
                            if trace.read(1) not in (b"\n", b""):
                                raise ValueError("Invalid training trace position.")
                        trace.seek(offset)
                        for _ in range(limit):
                            line = trace.readline()
                            if not line.endswith(b"\n"):
                                break
                            frames.append(line.rstrip(b"\n"))
                            offset = trace.tell()
                    body = b'{"offset":' + str(offset).encode() + b',"frames":[' + b",".join(frames) + b"]}"
                    self.reply(body, "application/json; charset=utf-8")
                except (ValueError, OSError) as error:
                    self.reply({"error": str(error)}, status=400)
            elif url.path == "/api/replay":
                name = parse_qs(url.query).get("file", [""])[0]
                path = (runs / name).resolve()
                if runs not in path.parents or not path.name.endswith(".replay.json") or not path.is_file():
                    self.reply({"error": "Replay not found."}, status=404)
                    return
                self.reply(path.read_bytes(), "application/json; charset=utf-8")
            else:
                self.reply({"error": "Page not found."}, status=404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size.")
                data = json.loads(self.rfile.read(size))
                session = data.get("session")
                if not isinstance(session, str) or not 1 <= len(session) <= 80:
                    raise ValueError("Invalid viewer session.")
                with lock:
                    if self.path in ("/api/start-training", "/api/stop-training"):
                        if self.headers.get_content_type() != "application/json":
                            raise ValueError("Expected a JSON request.")
                        if self.path == "/api/start-training":
                            self.reply(start_training(data), status=202)
                        else:
                            request_training_stop(data.get("run"))
                            self.reply({"status": "stopping"}, status=202)
                        return
                    if self.path == "/api/reset":
                        if session not in episodes and len(episodes) >= 16:
                            episodes.pop(next(iter(episodes)))
                        episodes[session] = reset(data)
                    elif self.path == "/api/tick":
                        if session not in episodes:
                            raise ValueError("Reset the episode before stepping.")
                        wheels = data.get("wheels")
                        if wheels is not None and (len(wheels) != 2 or not all(
                            isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 1 for v in wheels
                        )):
                            raise ValueError("Wheel speeds must be between -1 and 1.")
                        episode = episodes[session]
                        nudge = data.get("nudge")
                        if nudge in (-1, 1):
                            command = nudge * 0.001 / (DT * episode.env.sim.max_speed)
                            episode.tick([command, command], precise=True)
                        else:
                            for _ in range(max(1, min(30, int(data.get("ticks", 1))))):
                                episode.tick(wheels)
                    else:
                        self.reply({"error": "Unknown action."}, status=404)
                        return
                    payload = state(episodes[session])
                self.reply(payload)
            except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError, OverflowError) as error:
                self.reply({"error": str(error)}, status=400)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as error:
        if error.errno != EADDRINUSE:
            raise
        alternative = port + 1 if port < 65535 else 8765
        raise SystemExit(
            f"Viewer port {port} is already in use. If the viewer is already running, "
            f"open http://127.0.0.1:{port}. To launch another instance, run "
            f"python -m frontier_nav_lab viewer --port {alternative}"
        ) from None
    with server:
        print(f"Frontier Nav Lab viewer at http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if process is not None and process.poll() is None:
                (runs / (active_run["run"] + ".stop")).touch()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait()
                (runs / (active_run["run"] + ".stop")).unlink(missing_ok=True)
