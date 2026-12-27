"""Exercise the background job controller with a real, short CPU process."""
import os
import csv
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food_delivery_rl.config import load_config
from food_delivery_rl.training import jobs

def main():
    cfg = load_config(ROOT/"config/default_config.yaml", "normal")
    cfg.simulation.map_path = str(ROOT/cfg.simulation.map_path)
    cfg.simulation.orders = 4
    cfg.simulation.riders = 2
    cfg.simulation.scenario = "custom"
    cfg.ppo.hidden = 16
    cfg.ppo.rollout = 4
    cfg.ppo.epochs = 1
    with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "ROOT", Path(directory)), \
         patch.dict(os.environ, {"PYTHONPATH":str(ROOT)}):
        job = jobs.start_job("training", cfg, ["--mode","hierarchical","--scenario","custom",
                                               "--steps","4","--device","cpu","--validate-every","0"])
        job.stop()
        code = job.process.wait(timeout=120)
        if code or not job.output.exists():
            raise RuntimeError(job.tail())
        log_path = Path(directory) / "logs" / (job.output.stem + "_training.csv")
        with log_path.open(encoding="utf-8", newline="") as handle:
            updates = list(csv.DictReader(handle))
        if not updates or updates[-1]["status"] != "stopped" or int(updates[-1]["steps"]) >= 4:
            raise RuntimeError("Training did not stop at the requested safe checkpoint")
        print(f"Background training stop check passed ({job.status})")

if __name__ == "__main__":
    main()
