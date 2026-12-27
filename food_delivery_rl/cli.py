"""Command line entry point. Run python -m food_delivery_rl.cli --help."""
import argparse
from .config import load_config, SCENARIOS, STANDARD_SCENARIOS
from .baselines.schedulers import BASELINES

def parse_checkpoints(values):
    out = {}
    for item in values:
        if "=" not in item:
            raise ValueError("Checkpoint must have form mode=path")
        mode, path = item.split("=", 1)
        out[mode] = path
    return out

def main():
    parser = argparse.ArgumentParser(description="Food delivery scheduling experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--config", default="config/default_config.yaml")
    tr.add_argument("--scenario", choices=SCENARIOS, default="normal")
    tr.add_argument("--mode", choices=("hierarchical", "numeric", "single", "no_scarcity"), default="hierarchical")
    tr.add_argument("--steps", type=int, default=2048)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--output")
    tr.add_argument("--rollout", type=int)
    tr.add_argument("--epochs", type=int)
    tr.add_argument("--validate-every", type=int, default=5)
    tr.add_argument("--resume", help="Latest checkpoint to resume with optimizer state")
    tr.add_argument("--stop-file", help="Stop safely after saving when this file exists")
    for name in ("evaluate", "baselines"):
        ev = sub.add_parser(name)
        ev.add_argument("--config", default="config/default_config.yaml")
        ev.add_argument("--scenario", choices=["all", *SCENARIOS], default="normal")
        ev.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), help="Evaluate a selected set of scenarios")
        ev.add_argument("--seeds", type=int, nargs="+")
        ev.add_argument("--algorithms", nargs="+", default=list(BASELINES))
        ev.add_argument("--checkpoint", action="append", default=[])
        ev.add_argument("--device", default="cpu")
        ev.add_argument("--output", default="results/evaluation" if name == "evaluate" else "results/baselines")
        ev.add_argument("--reference", default="hierarchical")
    args = parser.parse_args()
    cfg = load_config(args.config, args.scenario if args.scenario != "all" else None)
    if args.command == "train":
        from .training.train import train
        if args.rollout is not None:
            cfg.ppo.rollout = args.rollout
        if args.epochs is not None:
            cfg.ppo.epochs = args.epochs
        if min(cfg.ppo.rollout, cfg.ppo.epochs) < 1:
            parser.error("rollout and epochs must be positive")
        train(cfg, args.mode, args.steps, args.seed, args.device,
              args.output or f"checkpoints/{args.mode}.pt", args.validate_every, args.resume, args.stop_file)
    else:
        from .training.evaluate import evaluate, LEARNED
        scenarios = args.scenarios or (list(STANDARD_SCENARIOS) if args.scenario == "all" else [args.scenario])
        algorithms = list(dict.fromkeys(args.algorithms))
        if any(a not in (*BASELINES, *LEARNED) for a in algorithms):
            parser.error("Unknown algorithm")
        if args.command == "baselines" and any(a not in BASELINES for a in algorithms):
            parser.error("Use evaluate for learned algorithms")
        rows = evaluate(lambda s: load_config(args.config, s), scenarios,
                        args.seeds or cfg.evaluation_seeds, algorithms,
                        parse_checkpoints(args.checkpoint), args.output, args.device, args.reference)
        print(f"Wrote {len(rows)} episode results to {args.output}")

if __name__ == "__main__":
    main()
