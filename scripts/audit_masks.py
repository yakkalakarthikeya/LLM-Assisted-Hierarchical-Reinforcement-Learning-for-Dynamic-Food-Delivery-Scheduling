"""Audit invalid greedy choices without executing any invalid assignment."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from food_delivery_rl.config import load_config, SCENARIOS
from food_delivery_rl.training.train import load_checkpoint, device_for
from food_delivery_rl.training.mask_audit import audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--output", default="results/mask_audit.csv")
    args = parser.parse_args()
    policy, mode, checkpoint = load_checkpoint(args.checkpoint, device_for("cpu"))
    config = load_config(args.config, args.scenario)
    network = checkpoint["config"]["simulation"].get("network", "grid")
    if network != config.simulation.network:
        parser.error(f"Checkpoint uses {network}, configuration uses {config.simulation.network}")
    print(audit(config, policy, mode, args.seeds, args.output,
                legacy_features=checkpoint.get("state_version", 1) == 1))
