"""Local React application and same-origin simulator API."""
import csv
import gzip
import json
import re
from functools import lru_cache
from threading import Lock
from urllib.parse import urlsplit

from flask import Flask, request, send_from_directory, send_file
from werkzeug.exceptions import HTTPException
from ..config import STANDARD_SCENARIOS, config_from_dict, load_config
from ..scheduling.state import STATE_VERSION
from ..training.evaluate import LEARNED
from ..training.jobs import ROOT, start_job, copy_checkpoint
from .episode import DEFAULTS, MODES, SCENARIOS, episode, geography, number, simulation_config

DIST = ROOT / "frontend/dist"
EXAMPLE = ROOT / "examples/hyderabad_smoke"
app = Flask(__name__, static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=32768, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
job_lock = Lock()
active = None


@app.before_request
def same_origin():
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if not request.is_json or (origin and urlsplit(origin).netloc != request.host):
            return {"error": "Use the dashboard on this device."}, 403


@app.after_request
def compress(response):
    if response.is_json and response.content_length and response.content_length > 4096:
        response.vary.add("Accept-Encoding")
        if "gzip" in request.accept_encodings:
            response.set_data(gzip.compress(response.get_data(), compresslevel=2))
            response.headers["Content-Encoding"] = "gzip"
    return response


@app.errorhandler(Exception)
def error(exc):
    if isinstance(exc, HTTPException):
        return {"error":exc.description}, exc.code
    if isinstance(exc, (FileNotFoundError, ValueError, TypeError, KeyError, RuntimeError, OSError)):
        return {"error":str(exc)}, 400
    app.logger.exception("Request failed")
    return {"error":"Simulator error. Check the local server log."}, 500


def payload():
    data = request.get_json()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


@lru_cache(maxsize=64)
def read_model(path, modified):
    import torch
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if (obj.get("state_version") != STATE_VERSION
            or obj["config"]["simulation"].get("network") != "hyderabad" or obj["mode"] not in LEARNED):
        return None
    return dict(name=path.name, mode=obj["mode"], steps=obj["steps"], config=obj["config"],
                resume=bool(obj.get("optimizer")),
                seed=obj.get("metadata", {}).get("run_seed", 0))


def models():
    result = {}
    for path in sorted((ROOT/"checkpoints").glob("*.pt")):
        try:
            info = read_model(path, path.stat().st_mtime_ns)
            if info:
                result[path.name] = info
        except Exception:
            app.logger.warning("Cannot inspect %s", path.name)
    return result


def resolve_model(mode, name=None):
    if mode not in LEARNED:
        return None
    name = name or f"hyderabad_reservations_{mode}.pt"
    if models().get(name, {}).get("mode") != mode:
        raise ValueError(f"Choose a Hyderabad checkpoint for {mode}.")
    return ROOT / "checkpoints" / name


def logs():
    result = {}
    for base in (EXAMPLE/"training", ROOT/"logs"):
        for p in base.glob("*_training.csv"):
            if p.name.startswith(("lab_", "hyderabad_")):
                result[p.stem.removesuffix("_training")] = p
    return dict(sorted(result.items(), key=lambda item: -item[1].stat().st_mtime_ns))


def runs():
    result = {}
    for path in [EXAMPLE, ROOT/"examples/hyderabad_study", *(ROOT/"results").glob("*")]:
        try:
            if (path/"summary.csv").exists() and (path/"episodes.csv").exists():
                meta = json.loads((path/"metadata.json").read_text(encoding="utf-8"))
                if all(c["simulation"].get("network") == "hyderabad" for c in meta["scenarios"].values()):
                    result[path.name] = path
        except (KeyError, ValueError, OSError):
            continue
    return dict(sorted(result.items(), key=lambda item: -(item[1]/"summary.csv").stat().st_mtime_ns))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@app.get("/api/health")
def health():
    return {"status":"ok"}


@app.get("/api/catalog")
def catalog():
    scenarios = {}
    for name in SCENARIOS:
        s = simulation_config({"scenario":name}).simulation
        scenarios[name] = dict(orders=s.orders, riders=s.riders-s.rider_shortage, restaurants=s.restaurants,
                               traffic=s.traffic, delay=s.prep_delay, min=s.deadline_min, max=s.deadline_max)
    return dict(modes=MODES, scenarios=scenarios, models=list(models().values()),
                runs=list(runs()), logs=list(logs()))


@app.get("/api/map")
@lru_cache(maxsize=1)
def city():
    return geography()


@app.post("/api/episode")
def simulate():
    data = payload()
    checkpoint = resolve_model(data.get("algorithm", "hierarchical"), data.get("checkpoint"))
    return episode(data, checkpoint)


@app.get("/api/logs/<name>")
def telemetry(name):
    log = logs()[name]
    episodes = log.with_name(name + "_episodes.csv")
    return dict(updates=csv_rows(log), episodes=csv_rows(episodes) if episodes.exists() else [])


@app.get("/api/results/<name>")
def results(name):
    path = runs()[name]
    meta = json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    return dict(meta=meta, summary=csv_rows(path/"summary.csv"))


@app.get("/api/results/<name>/<filename>")
def download(name, filename):
    if filename not in ("episodes.csv", "summary.csv", "paired_tests.csv", "guardrails.csv", "report.md"):
        raise ValueError("Unknown export")
    return send_file(runs()[name]/filename, as_attachment=True)


@app.post("/api/copy")
def save():
    data = payload()
    source = resolve_model(models()[data["checkpoint"]]["mode"], data["checkpoint"])
    return {"name": copy_checkpoint(source, data["name"]).name}


def training_options(data):
    resume = data.get("resume")
    if resume:
        info = models()[resume]
        if not info["resume"]:
            raise ValueError("Choose a checkpoint with optimizer state.")
        cfg = config_from_dict(info["config"])
        mode, seed = info["mode"], info["seed"]
    else:
        mode = data["mode"]
        if mode not in LEARNED:
            raise ValueError("Select a PPO policy.")
        cfg = load_config(DEFAULTS, data["scenario"])
        cfg.ppo.hidden = number(data, "hidden", 64, 8, 256)
        cfg.ppo.learning_rate = number(data, "lr", .0003, .000001, .1, fractional=True)
        cfg.ppo.rollout = number(data, "rollout", 256, 2, 4096)
        cfg.ppo.epochs = number(data, "epochs", 4, 1, 40)
        seed = number(data, "seed", 0, 0, 2**31 - 1)
    steps = number(data, "steps", 2048, 1, 100000)
    device = data.get("device", "cpu")
    if device not in ("auto","cpu","cuda"):
        raise ValueError("Invalid device")
    args = ["--mode",mode,"--scenario",cfg.simulation.scenario,"--steps",str(steps),
            "--seed",str(seed),"--device",device]
    if resume:
        args += ["--resume", str(resolve_model(mode, resume))]
    return cfg, args


def evaluation_options(data):
    scenarios, algorithms = data["scenarios"], data["algorithms"]
    seeds = [int(x) for x in re.split(r"[,\s]+", data["seeds"].strip())]
    if not (2 <= len(seeds) <= 100 and min(seeds) >= 0 and len(set(seeds)) == len(seeds)):
        raise ValueError("Use 2–100 distinct nonnegative test seeds.")
    if not scenarios or not set(scenarios) <= set(STANDARD_SCENARIOS) or not algorithms or not set(algorithms) <= set(MODES):
        raise ValueError("Choose scenarios and schedulers.")
    cfg = load_config(DEFAULTS, scenarios[0] if data.get("custom") else "normal")
    if data.get("custom"):
        s = cfg.simulation
        s.scenario = "custom"
        s.orders = number(data,"orders",48,1,500)
        s.riders = number(data,"riders",5,1,100)
        s.rider_shortage = s.outage_riders = 0
        s.restaurants = number(data,"restaurants",5,1,100)
        s.prep_delay = number(data,"delay",0,0,120,fractional=True)
        s.traffic = number(data,"traffic",1,.1,5,fractional=True)
        s.deadline_min = number(data,"min",24,1,180,fractional=True)
        s.deadline_max = number(data,"max",48,s.deadline_min,180,fractional=True)
        scenarios = ["custom"]
    ref = "hierarchical" if "hierarchical" in algorithms else algorithms[0]
    args = ["--scenarios", *scenarios, "--seeds", *map(str,seeds), "--algorithms", *algorithms, "--reference", ref]
    for mode in algorithms:
        if mode in LEARNED:
            model = resolve_model(mode, data.get("models",{}).get(mode))
            args += ["--checkpoint",f"{mode}={model.relative_to(ROOT).as_posix()}"]
    return cfg, args


def job_status():
    if not active:
        return {}
    status = active.status
    if status == "Completed" and active.stop_file.exists():
        status = "Stopped"
    return dict(kind=active.kind, status=status, name=active.output.stem, log=active.tail())


@app.get("/api/job")
def status():
    return job_status()


@app.post("/api/job/<kind>")
def job(kind):
    global active
    data = payload()
    with job_lock:
        running = active and active.status in ("Running", "Stopping")
        if kind == "stop" and running:
            active.stop()
        elif kind in ("training","evaluation") and not running:
            cfg, args = (training_options if kind == "training" else evaluation_options)(data)
            active = start_job(kind, cfg, args)
        else:
            raise ValueError("Check the current job before starting or stopping another one.")
        return job_status()


@app.get("/")
def home():
    return send_from_directory(DIST, "index.html")


@app.get("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(DIST/"assets", filename)
