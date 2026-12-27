"""Counterfactual unmasked argmax audit on trajectories of the masked policy."""
import torch
from copy import deepcopy
from ..scheduling.state import StateBuilder
from ..simulator.environment import DeliveryEnvironment
from .statistics import write_csv

@torch.no_grad()
def unmasked_choice(policy, obs):
    if policy.kind == "single":
        x = policy.tensor(obs.pair_input())[None]
        all_rows = torch.ones(x.shape[:2], dtype=torch.bool, device=policy.device)
        action = int(policy.pair_actor(x, all_rows).argmax(dim=-1).item())
        return divmod(action, len(obs.riders))
    x = policy.tensor(obs.order_input())[None]
    all_orders = torch.ones(x.shape[:2], dtype=torch.bool, device=policy.device)
    i = int(policy.order_actor(x, all_orders).argmax(dim=-1).item())
    rx = policy.tensor(obs.rider_input(i))[None]
    all_riders = torch.ones(rx.shape[:2], dtype=torch.bool, device=policy.device)
    j = int(policy.rider_actor(rx, all_riders).argmax(dim=-1).item())
    return i, j

def audit(config, policy, mode, seeds, output, legacy_features=False):
    config = deepcopy(config)
    if mode == "numeric":
        config.llm.mode = "neutral"
    builder = StateBuilder(include_context=mode != "numeric", include_scarcity=mode != "no_scarcity",
                           legacy_features=legacy_features)
    rows = []
    for seed in seeds:
        env = DeliveryEnvironment(config, seed)
        decisions = invalid = 0
        while not env.done:
            obs = builder.build(env)
            i, j = unmasked_choice(policy, obs)
            invalid += int(not obs.mask[i, j])
            decisions += 1
            action = policy.act(obs, deterministic=True)
            env.assign(obs.orders[action.order_index].id, obs.riders[action.rider_index].id)
        rows.append(dict(seed=seed, decisions=decisions, unmasked_invalid=invalid,
                         unmasked_invalid_rate=invalid/max(1, decisions),
                         masked_invalid=env.invalid_assignments))
    write_csv(output, rows)
    return rows
