"""Shared scheduling interface used by evaluation and the dashboard."""
import time
from ..baselines.schedulers import BaselineScheduler
from ..scheduling.state import StateBuilder, ORDER_NAMES, RIDER_NAMES

class LearnedScheduler:
    def __init__(self, policy, include_context=True, deterministic=True, include_scarcity=True,
                 network_kind=None, legacy_features=False, training_provenance=None):
        self.policy = policy
        self.builder = StateBuilder(include_context, include_scarcity, legacy_features)
        self.deterministic = deterministic
        self.network_kind = network_kind
        self.training_provenance = training_provenance

    def check_environment(self, env):
        if self.network_kind and self.network_kind != env.router.kind:
            raise ValueError(f"Checkpoint trained on {self.network_kind}, simulation uses {env.router.kind}. Retrain for this network.")

    def choose(self, env):
        self.check_environment(env)
        obs = self.builder.build(env)
        d = self.policy.act(obs, deterministic=self.deterministic)
        details = {"method": self.policy.kind, "value": d.value, "log_probability": d.log_prob,
                   "order_features": dict(zip(ORDER_NAMES, map(float, obs.order_features[d.order_index]))),
                   "rider_features": dict(zip(RIDER_NAMES, map(float, obs.rider_features[d.order_index, d.rider_index]))),
                   "feasible_riders": [r.id for r, ok in zip(obs.riders, obs.mask[d.order_index]) if ok]}
        return obs.orders[d.order_index].id, obs.riders[d.rider_index].id, details

def run_episode(env, scheduler):
    latency = []
    while not env.done:
        start = time.perf_counter()
        order, rider, details = scheduler.choose(env)
        latency.append(time.perf_counter() - start)
        env.assign(order, rider, details)
    return latency
