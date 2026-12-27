"""Background local training and evaluation jobs for the research lab."""
from dataclasses import asdict, dataclass
from pathlib import Path
import os
import shutil
import subprocess
import sys
import uuid
import yaml

ROOT = Path(__file__).resolve().parents[2]

def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")
    return path

@dataclass
class Job:
    kind: str
    process: object
    log: Path
    output: Path
    stop_file: Path
    config: Path

    @property
    def status(self):
        code = self.process.poll()
        if code is None:
            return "Stopping" if self.stop_file.exists() else "Running"
        return "Completed" if code == 0 else f"Failed (exit {code})"

    def stop(self):
        if self.kind != "training":
            raise ValueError("Only training supports a graceful stop")
        self.stop_file.touch()

    def tail(self):
        return self.log.read_text(encoding="utf-8", errors="replace")[-12000:] if self.log.exists() else ""

def start_job(kind, config, arguments):
    job_id = uuid.uuid4().hex[:12]
    directory = ROOT / "logs" / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    config_path = save_config(config, directory / f"{job_id}.yaml")
    log = directory / f"{job_id}.log"
    stop = directory / f"{job_id}.stop"
    output = ROOT / ("checkpoints" if kind == "training" else "results") / f"lab_{job_id}"
    if kind == "training":
        output = output.with_suffix(".pt")
        args = ["train", "--config", str(config_path), "--output", str(output), "--stop-file", str(stop), *arguments]
    else:
        args = ["evaluate", "--config", str(config_path), "--output", str(output), *arguments]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen([sys.executable, "-m", "food_delivery_rl.cli", *args],
                                   cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=flags)
    return Job(kind, process, log, output, stop, config_path)

def copy_checkpoint(source, name):
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("Use letters, numbers, underscores or hyphens for the checkpoint name")
    target = ROOT / "checkpoints" / (name + ".pt")
    if target.exists():
        raise FileExistsError("A checkpoint with that name already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target
