"""Training, validation and portable checkpoints."""
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
import csv
import random
import numpy as np
import torch
from ..agents.policy import DispatchPolicy
from ..agents.ppo import PPOTrainer, Transition
from ..scheduling.state import STATE_VERSION, StateBuilder
from ..simulator.environment import DeliveryEnvironment
from .runner import LearnedScheduler, run_episode
from .metrics import episode_metrics

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))

def device_for(name):
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device

def save_checkpoint(path, policy, mode, config, steps, optimizer=None, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(version=1, state_version=STATE_VERSION, kind=policy.kind, hidden=policy.hidden, mode=mode,
                    state_dict=policy.state_dict(), config=asdict(config), steps=steps,
                    optimizer=optimizer.state_dict() if optimizer else None,
                    metadata=metadata or {}), temporary)
    temporary.replace(path)

def load_checkpoint(path, device="cpu"):
    obj = torch.load(path, map_location=device, weights_only=True)
    if obj.get("version") != 1:
        raise ValueError("Unsupported checkpoint version")
    if obj.get("state_version") != STATE_VERSION:
        raise ValueError("This checkpoint predates rider reservations. Train or select a current checkpoint.")
    policy = DispatchPolicy(obj["hidden"], obj["kind"]).to(device)
    policy.load_state_dict(obj["state_dict"])
    policy.eval()
    return policy, obj["mode"], obj

def append_row(path, row, first=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if first else "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if first:
            writer.writeheader()
        writer.writerow(row)

def train(config, mode, steps, seed, device, output, validate_every=5, resume=None, stop_file=None):
    if mode not in ("hierarchical", "numeric", "single", "no_scarcity") or steps < 1:
        raise ValueError("Invalid training mode or step count")
    config = deepcopy(config)
    if mode == "numeric":
        config.llm.mode = "neutral"
    seed_everything(seed)
    device = device_for(device)
    policy = DispatchPolicy(config.ppo.hidden, "single" if mode == "single" else "hierarchical").to(device)
    previous = {}
    if resume:
        policy, saved_mode, previous = load_checkpoint(resume, device)
        saved_network = previous["config"]["simulation"].get("network", "grid")
        if saved_mode != mode or saved_network != config.simulation.network:
            raise ValueError("Resume checkpoint mode or network does not match the configuration")
        if previous["hidden"] != config.ppo.hidden:
            raise ValueError("Resume checkpoint hidden size does not match configuration")
        if not previous.get("optimizer"):
            raise ValueError("Resume requires a latest checkpoint with optimizer state")
        policy.train()
    trainer = PPOTrainer(policy, config.ppo, seed)
    if resume and previous.get("optimizer"):
        trainer.optimizer.load_state_dict(previous["optimizer"])
    builder = StateBuilder(include_context=mode != "numeric", include_scarcity=mode != "no_scarcity")
    metadata = previous.get("metadata", {})
    seed = metadata.get("run_seed", seed)
    training_seed = metadata.get("next_episode_seed", seed + 1000)
    validation_seed = seed + 500000
    if training_seed <= validation_seed <= training_seed + steps:
        raise ValueError("Training and validation seed ranges overlap")
    if any(training_seed <= int(s) < training_seed + steps + 1 or int(s) == validation_seed
           for s in config.evaluation_seeds):
        raise ValueError("Training or validation seeds overlap evaluation seeds")
    env = DeliveryEnvironment(config, training_seed)
    episode = metadata.get("episodes", 0)
    completed_steps = previous.get("steps", 0)
    target_steps = completed_steps + steps
    update = metadata.get("updates", 0)
    best = metadata.get("best_validation", -float("inf"))
    buffer = []
    episode_rewards = []
    recent_rewards = list(metadata.get("recent_rewards", []))
    empty_episodes = 0
    output = Path(output)
    log_path = Path("logs") / (output.stem + "_training.csv")
    episode_path = Path("logs") / (output.stem + "_episodes.csv")
    first_row = not (resume and log_path.exists())
    first_episode_row = not (resume and episode_path.exists())
    while completed_steps < target_steps:
        if env.done:
            empty_episodes += 1
            if empty_episodes > 10:
                raise RuntimeError("Repeated episodes had no feasible decisions")
            episode += 1
            env.reset(env.seed + 1)
            continue
        empty_episodes = 0
        obs = builder.build(env)
        decision = policy.act(obs)
        # Normalize episode return by order count for stable critic targets.
        reward = env.assign(obs.orders[decision.order_index].id, obs.riders[decision.rider_index].id) / config.simulation.orders
        buffer.append(Transition(decision, reward, env.done))
        completed_steps += 1
        if env.done:
            episode += 1
            episode_rewards.append(env.reward.total)
            recent_rewards = (recent_rewards + [env.reward.total])[-20:]
            append_row(episode_path, dict(episode=episode, steps=completed_steps,
                       dispatches=len(env.decisions), reward=env.reward.total,
                       reward_moving_average=float(np.mean(recent_rewards))),
                       first=first_episode_row)
            first_episode_row = False
            env.reset(env.seed + 1)
        stopping = bool(stop_file and Path(stop_file).exists())
        if len(buffer) >= config.ppo.rollout or completed_steps == target_steps or stopping:
            bootstrap = 0.0 if buffer[-1].done else policy.value(builder.build(env))
            stats = trainer.update(buffer, bootstrap)
            update += 1
            validation = ""
            if not stopping and ((validate_every > 0 and update % validate_every == 0) or completed_steps == target_steps):
                val_env = DeliveryEnvironment(config, validation_seed)
                lat = run_episode(val_env, LearnedScheduler(policy, mode != "numeric", include_scarcity=mode != "no_scarcity"))
                validation = episode_metrics(val_env, lat)["reward"]
                if validation > best:
                    best = validation
                    save_checkpoint(output.with_name(output.stem + ".best" + output.suffix),
                                    policy, mode, config, completed_steps,
                                    metadata=dict(run_seed=seed, next_episode_seed=env.seed + 1,
                                                  episodes=episode, updates=update,
                                                  best_validation=best, recent_rewards=recent_rewards))
            row = dict(mode=mode, update=update, steps=completed_steps, episodes=episode,
                       rollout_reward=float(sum(t.reward for t in buffer)), validation_reward=validation,
                       mean_episode_reward=float(np.mean(episode_rewards)) if episode_rewards else "",
                       reward_moving_average=float(np.mean(recent_rewards)) if recent_rewards else "",
                       completed_episodes=len(episode_rewards), status="stopped" if stopping else "updated", **stats)
            append_row(log_path, row, first=first_row)
            first_row = False
            metadata = dict(run_seed=seed, next_episode_seed=env.seed + 1, episodes=episode,
                            updates=update, best_validation=best, recent_rewards=recent_rewards)
            save_checkpoint(output, policy, mode, config, completed_steps, trainer.optimizer, metadata)
            print(f"update={update} steps={completed_steps} loss={stats['loss']:.3f} validation={validation}", flush=True)
            buffer.clear()
            episode_rewards.clear()
            if stopping:
                break
    return output
