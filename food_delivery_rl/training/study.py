"""Reproducible, matched Hyderabad comparison. Run from the repository root."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import yaml

from ..baselines.schedulers import BASELINES
from ..config import config_from_dict, load_config
from ..simulator.environment import DeliveryEnvironment
from .evaluate import make_scheduler
from .metrics import episode_metrics
from .runner import run_episode
from .statistics import write_csv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results/hyderabad_reservations_study"
TRAINED = {"single":"single", "numeric":"numeric", "keyword":"hierarchical",
           "keyword_no_scarcity":"no_scarcity", "llm":"hierarchical"}


@lru_cache
def protocol():
    return yaml.safe_load((ROOT/"config/research_study.yaml").read_text(encoding="utf-8"))


def configuration(scenario, arm, output):
    plan = protocol()
    cfg = load_config(ROOT/"config/default_config.yaml", scenario)
    cfg.simulation.varied_messages = True
    cfg.simulation.max_pickup_km = plan["max_pickup_km"]
    cfg.simulation.max_rider_trips = plan["max_rider_trips"]
    cfg.ppo.rollout = plan["rollout"]
    cfg.ppo.epochs = plan["epochs"]
    cfg.evaluation_seeds = plan["test_seeds"]
    # The flat and hierarchical keyword policies receive identical context.
    cfg.llm.mode = "fallback" if arm in ("single", "keyword", "keyword_no_scarcity") else "neutral"
    if arm == "llm":
        info = json.loads((output/"context_source.json").read_text(encoding="utf-8"))
        cfg.llm.mode = "cached"
        cfg.llm.model = info["model"]
        cfg.llm.endpoint = info["endpoint"]
        cfg.llm.cache_path = str(output/"llm_cache.json")
        cfg.llm.reuse_messages = True
        cfg.llm.strict_cache = True
        cfg.llm.structured_schema = info.get("structured_schema", False)
    return cfg


def checkpoint(output, arm, seed):
    return output/"checkpoints"/f"study_{arm}_{seed}.pt"


def train_seed(output, seed, arms):
    import torch
    from .train import train, load_checkpoint
    torch.set_num_threads(1)
    steps = protocol()["training_steps"]
    for arm in arms:
        path = checkpoint(output, arm, seed)
        cfg = configuration("normal", arm, output)
        if path.exists():
            _, _, record = load_checkpoint(path)
            saved = config_from_dict(record["config"])
            if record["steps"] == steps and saved == cfg:
                print(f"Found completed {arm} seed={seed}", flush=True)
                continue
            if saved != cfg or record["steps"] >= steps:
                raise ValueError(f"Existing checkpoint has different settings: {path}")
            print(f"Restarting incomplete {arm} seed={seed} from its declared seed", flush=True)
        print(f"Training {arm} seed={seed} steps={steps}", flush=True)
        train(cfg, TRAINED[arm], steps, seed, "cpu", path, validate_every=0)


def evaluate_seed(output, seed, arms, include_baselines):
    import torch
    from .train import load_checkpoint
    torch.set_num_threads(1)
    plan = protocol()
    schedulers = []
    if include_baselines:
        schedulers.extend((arm, "", make_scheduler(arm, {})) for arm in BASELINES)
    for arm in arms:
        mode = TRAINED[arm]
        path = checkpoint(output, arm, seed)
        _, recorded_mode, record = load_checkpoint(path)
        train_config = configuration("normal", arm, output)
        if (record["steps"] != plan["training_steps"] or recorded_mode != mode
                or record["metadata"].get("run_seed") != seed
                or config_from_dict(record["config"]) != train_config):
            raise ValueError(f"Checkpoint does not match the declared study: {path}")
        schedulers.append((arm, seed, make_scheduler(mode, {mode:path})))
    rows = []
    for scenario in plan["scenarios"]:
        settings = {arm: configuration(scenario, arm, output) for arm, _, _ in schedulers}
        for test_seed in plan["test_seeds"]:
            for arm, train_seed_value, scheduler in schedulers:
                env = DeliveryEnvironment(settings[arm], test_seed)
                latency = run_episode(env, scheduler)
                rows.append(dict(scenario=scenario, algorithm=arm, seed=test_seed,
                                 training_seed=train_seed_value, **episode_metrics(env, latency)))
        print(f"Evaluated {scenario} · training seed {seed} · {len(rows)} rows", flush=True)
    tag = "llm_" if arms == ["llm"] and not include_baselines else ""
    out = output/f"evaluation_{tag}{seed}.csv"
    temp = out.with_suffix(".tmp")
    write_csv(temp, rows)
    temp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train","evaluate","report"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arms", nargs="+", choices=TRAINED,
                        default=["single","numeric","keyword","keyword_no_scarcity"])
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "report":
        from .study_report import write_report
        write_report(output, args.arms)
    else:
        if args.seed not in protocol()["train_seeds"]:
            parser.error("Select a training seed from config/research_study.yaml")
        if args.stage == "train":
            train_seed(output, args.seed, args.arms)
        else:
            evaluate_seed(output, args.seed, args.arms, args.baselines)


if __name__ == "__main__":
    main()
