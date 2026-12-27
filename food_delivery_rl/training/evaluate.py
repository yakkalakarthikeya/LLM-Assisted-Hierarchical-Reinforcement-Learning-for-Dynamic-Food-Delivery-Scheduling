"""Run paired scenario evaluations using actual simulator outcomes."""
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import json
from ..baselines.schedulers import BASELINES, BaselineScheduler
from ..simulator.environment import DeliveryEnvironment
from .runner import LearnedScheduler, run_episode
from .metrics import episode_metrics
from .statistics import write_csv, summarize, paired_tests

LEARNED = ("hierarchical", "numeric", "single", "no_scarcity")

def make_scheduler(name, checkpoints, device="cpu"):
    if name in BASELINES:
        return BaselineScheduler(name)
    if name not in LEARNED:
        raise ValueError(f"Unknown algorithm {name}")
    if name not in checkpoints:
        raise ValueError(f"Provide --checkpoint {name}=PATH for learned algorithm {name}")
    from .train import load_checkpoint, device_for
    policy, mode, metadata = load_checkpoint(checkpoints[name], device_for(device))
    if mode != name:
        raise ValueError(f"Checkpoint mode {mode} does not match {name}")
    provenance = metadata.get("metadata", {})
    return LearnedScheduler(policy, include_context=name != "numeric", include_scarcity=name != "no_scarcity",
                            network_kind=metadata["config"]["simulation"].get("network", "grid"),
                            legacy_features=metadata.get("state_version", 1) == 1,
                            training_provenance=provenance)

def evaluate(config_factory, scenarios, seeds, algorithms, checkpoints, output, device="cpu", reference="hierarchical"):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires distinct seeds")
    schedulers = {name: make_scheduler(name, checkpoints, device) for name in algorithms}
    for name, scheduler in schedulers.items():
        provenance = getattr(scheduler, "training_provenance", None) or {}
        if "run_seed" in provenance:
            first = provenance["run_seed"] + 1000
            end = provenance.get("next_episode_seed", first)
            validation = provenance["run_seed"] + 500000
            if any(first <= seed <= end or seed == validation for seed in seeds):
                raise ValueError(f"Test seeds overlap training or validation seeds for {name}")
    rows = []
    for scenario in scenarios:
        cfg = config_factory(scenario)
        for seed in seeds:
            for name, scheduler in schedulers.items():
                run_cfg = deepcopy(cfg)
                if name in ("numeric", "fcfs", "edf", "greedy", "matching"):
                    run_cfg.llm.mode = "neutral"
                env = DeliveryEnvironment(run_cfg, seed)
                latency = run_episode(env, scheduler)
                rows.append(dict(scenario=scenario, algorithm=name, seed=seed, **episode_metrics(env, latency)))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(scenarios={s:asdict(config_factory(s)) for s in scenarios},
                    seeds=list(seeds), algorithms=list(algorithms), checkpoints=checkpoints,
                    reference=reference)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_csv(out / "episodes.csv", rows)
    summary = summarize(rows)
    write_csv(out / "summary.csv", summary)
    tests = []
    for metric in ("average_delivery_minutes", "unserved", "late_percent", "reward"):
        tests.extend(paired_tests(rows, reference, metric))
    if tests:
        write_csv(out / "paired_tests.csv", tests)
    from ..visualization.plots import render_all
    render_all(summary, out)
    return rows
