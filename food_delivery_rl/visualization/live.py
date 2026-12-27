"""A clocked view over the same event-driven simulator used in training."""
import time
from dataclasses import asdict
from ..scheduling.state import StateBuilder
from ..training.runner import LearnedScheduler
from ..simulator.environment import DeliveryEnvironment

def inspect_choice(env, scheduler):
    order_id, rider_id, details = scheduler.choose(env)
    builder = scheduler.builder if isinstance(scheduler, LearnedScheduler) else StateBuilder()
    obs = builder.build(env)
    i = next(k for k, o in enumerate(obs.orders) if o.id == order_id)
    j = next(k for k, r in enumerate(obs.riders) if r.id == rider_id)
    order = obs.orders[i]
    op, rp = (None, None)
    if isinstance(scheduler, LearnedScheduler):
        op, rp = scheduler.policy.probabilities(obs, i)
    candidates = [dict(id=o.id, age=round(env.now-o.arrival, 2),
                       deadline=round(o.deadline, 2), feasible=bool(obs.order_mask[k]),
                       feasible_riders=int(obs.mask[k].sum()),
                       probability=float(op[k]) if op is not None else None)
                  for k, o in enumerate(obs.orders)]
    riders = []
    for k, rider in enumerate(obs.riders):
        route = env.engine.estimate(order, rider, env.now).route
        riders.append(dict(id=rider.id, available=rider.available, feasible=bool(obs.mask[i,k]),
                           distance_km=round(route.distance, 2) if route else None,
                           completion=round(route.finish, 2) if route else None,
                           probability=float(rp[k]) if rp is not None else None))
    details.update(inspection=dict(
        scheduler=type(scheduler).__name__, orders=candidates, riders=riders,
        context=env.interpreter.records.get(order_id, {}),
        selected_order_probability=float(op[i]) if op is not None else None,
        selected_rider_probability=float(rp[j]) if rp is not None else None,
        order_features=obs.order_features[i].tolist(), selected_order=order_id, selected_rider=rider_id))
    return order_id, rider_id, details

class LiveSession:
    def __init__(self, config, seed, scheduler, algorithm):
        self.env = DeliveryEnvironment(config, seed)
        self.scheduler = scheduler
        if hasattr(scheduler, "check_environment"):
            scheduler.check_environment(self.env)
        self.algorithm = algorithm
        self.time = 0.0
        self.playing = False
        self.started = False
        self.rate = 2.0
        self.last_wall = None
        self.seed = seed

    def dispatch(self):
        order, rider, details = inspect_choice(self.env, self.scheduler)
        self.env.assign(order, rider, details)

    def play(self):
        if self.time < self.env.now or not self.env.done:
            self.started = True
            self.playing = True
            self.last_wall = time.monotonic()

    def pause(self):
        self.playing = False
        self.last_wall = None

    def advance(self, minutes):
        target = self.time + max(0, minutes)
        while not self.env.done and self.env.now <= target + 1e-9:
            self.dispatch()
        self.time = min(target, self.env.now)
        if self.env.done and self.time >= self.env.now:
            self.pause()

    def tick(self):
        if self.playing:
            now = time.monotonic()
            elapsed = min(2.5, max(0, now - (self.last_wall or now)))
            self.last_wall = now
            self.advance(elapsed * self.rate)

    def step(self):
        self.pause()
        if not self.env.done:
            self.dispatch()
        self.time = self.env.now

    def finish(self):
        self.pause()
        while not self.env.done:
            self.dispatch()
        self.time = self.env.now

    @property
    def status(self):
        if self.env.done and self.time >= self.env.now:
            return "Completed"
        return "Running" if self.playing else "Paused"
