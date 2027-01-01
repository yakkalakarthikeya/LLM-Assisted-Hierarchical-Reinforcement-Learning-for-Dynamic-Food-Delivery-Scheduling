"""Generate a decision-by-decision replay with the simulator's own PPO observations."""
from dataclasses import asdict
from pathlib import Path
import json

from ..config import load_config, STANDARD_SCENARIOS
from ..training.evaluate import make_scheduler, LEARNED
from ..training.jobs import ROOT
from ..baselines.schedulers import BASELINES
from .live import LiveSession
from .map_view import road_geometry, road_labels, route_data
from ..city_map.network import cached_network

DEFAULTS = ROOT / "config/default_config.yaml"
DEMO = "batch"
DEMO_SEED = 155
MODES = (*LEARNED, *BASELINES)
SCENARIOS = (DEMO, *STANDARD_SCENARIOS)


def number(data, key, default, low, high, *, fractional=False):
    value = (float if fractional else int)(data.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def simulation_config(settings):
    scenario = settings.get("scenario", DEMO)
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    cfg = load_config(DEFAULTS, "normal" if scenario == DEMO else scenario)
    s = cfg.simulation
    if scenario == DEMO:
        s.batch_arrival = True
        s.orders = 50
        s.deadline_min, s.deadline_max = 18, 40
    s.orders = number(settings, "orders", s.orders, 1, 120)
    s.riders = number(settings, "riders", s.riders - s.rider_shortage, 1, 16) + s.rider_shortage
    s.outage_riders = min(s.outage_riders, s.riders - s.rider_shortage)
    return cfg


def geography():
    router = cached_network(ROOT / load_config(DEFAULTS).simulation.map_path)
    path = router.path_file.parent / "context.json"
    extra = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    roads = extra.get("roads") or [[2*m, [[a,b],[c,d]]] for a,b,c,d,m in road_geometry(router)]
    return dict(roads=roads, labels=road_labels(router), bounds=router.bounds,
                areas=extra.get("areas", []), places=extra.get("places", []))


def episode(settings, checkpoint=None):
    algorithm = settings.get("algorithm", "hierarchical")
    if algorithm not in MODES:
        raise ValueError("Unknown algorithm")
    cfg = simulation_config(settings)
    if algorithm == "numeric" or algorithm in BASELINES:
        cfg.llm.mode = "neutral"
    seed = number(settings, "seed", DEMO_SEED, 0, 2**31 - 1)
    scheduler = make_scheduler(algorithm, {algorithm: checkpoint} if checkpoint else {})
    session = LiveSession(cfg, seed, scheduler, algorithm)
    session.finish()
    env = session.env
    decisions = []
    for d in env.decisions:
        inspect = d["details"]["inspection"]
        decisions.append(dict(order=d["order"], rider=d["rider"], time=d["time"],
                              distance=d["distance"], finish=d["finish"], route=route_data(d["route"]),
                              reserved=d["reserved"], idlePickup=inspect["idle_pickup"],
                              orders=inspect["orders"], riders=inspect["riders"], context=inspect["context"],
                              globalInputs=inspect["global_inputs"], reward=d["reward"],
                              components=d["reward_components"], rewardEnd=d["reward_end_time"]))
    orders = [dict(id=o.id, point=o.customer, restaurant=o.restaurant.id, arrival=o.arrival,
                   deadline=o.deadline, ready=o.ready_at, messages=o.messages,
                   unserved=o.unserved_at, reason=o.unserved_reason, completed=o.completed_at)
              for o in env.orders]
    riders = [dict(id=r.id, point=env.initial_locations[r.id], outage=env.outage_windows.get(r.id))
              for r in env.riders]
    restaurants = [dict(id=r.id, point=r.location) for r in env.restaurants]
    s = cfg.simulation
    # Indices keep consecutive assignments at the same timestamp distinct on replay.
    events, index = [], -1
    for t, kind, subject in env.event_log:
        if kind in ("order_selected", "rider_assigned"):
            continue
        if kind in ("dispatch", "reservation"):
            index += 1
        events.append([t, kind, subject, index])
    return dict(seed=seed, scenario=settings.get("scenario", DEMO), algorithm=algorithm,
                checkpoint=Path(checkpoint).name if checkpoint else None, mode=cfg.llm.mode,
                decisions=decisions, events=events, duration=env.now, orders=orders,
                rewardConfig=asdict(cfg.reward),
                restaurants=restaurants, riders=riders,
                prepMax=s.prep_max, traffic=[s.traffic, s.traffic_peak, s.traffic_start, s.traffic_end])
