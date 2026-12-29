"""Configuration loading and reproducible scenario overrides."""
from dataclasses import dataclass, field, fields
from pathlib import Path
import yaml

@dataclass
class SimulationConfig:
    network: str = "hyderabad"
    map_path: str = "data/hyderabad/hitec_madhapur.osm.json"
    restaurants: int = 5
    riders: int = 5
    orders: int = 48
    arrival_horizon: float = 90.0
    batch_arrival: bool = False
    episode_duration: float | None = None
    city_size: float = 10.0
    speed: float = 0.55
    prep_min: float = 5.0
    prep_max: float = 16.0
    deadline_min: float = 24.0
    deadline_max: float = 48.0
    traffic: float = 1.0
    traffic_peak: float = 1.5
    traffic_start: float = 30.0
    traffic_end: float = 65.0
    prep_delay: float = 0.0
    rider_shortage: int = 0
    outage_riders: int = 0
    outage_start: float = 35.0
    outage_duration: float = 25.0
    max_lateness: float = 20.0
    recheck_interval: float = 1.0
    matching_lookahead: float = 15.0
    urgency_probability: float = 0.22
    scenario: str = "normal"

@dataclass
class RewardConfig:
    delivery_time: float = 1.0
    queue_wait: float = 0.5
    lateness: float = 2.0
    late_delivery: float = 1.0
    travel: float = 0.35
    imbalance: float = 0.3
    unserved: float = 12.0
    invalid: float = 5.0
    time_scale: float = 15.0
    distance_scale: float = 5.0
    priority_weight: float = 0.5

@dataclass
class PPOConfig:
    hidden: int = 64
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    epochs: int = 4
    minibatch: int = 64
    rollout: int = 256
    max_grad_norm: float = 0.5

@dataclass
class LLMConfig:
    mode: str = "fallback"
    endpoint: str = "https://api.openai.com/v1/chat/completions"
    model: str = "gpt-4o-mini"
    timeout: float = 10.0
    cache_path: str = "logs/context_cache.json"
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0

@dataclass
class Config:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    evaluation_seeds: list = field(default_factory=lambda: [101, 102, 103, 104, 105])

SCENARIOS = {
    "low": dict(orders=20, riders=6),
    "normal": {},
    "peak": dict(orders=85, riders=5),
    "prep_delay": dict(prep_delay=10.0),
    "traffic": dict(traffic_peak=2.4, traffic_start=10.0, traffic_end=90.0),
    "shortage": dict(rider_shortage=2, outage_riders=1),
    "urgency": dict(urgency_probability=0.8),
    "mixed": dict(orders=65, prep_delay=7.0, traffic_peak=2.0, rider_shortage=1, outage_riders=1, urgency_probability=0.55),
    "unseen": dict(orders=72, arrival_horizon=55.0, traffic=1.25, traffic_peak=1.9, urgency_probability=0.35),
    "custom": {},
}
STANDARD_SCENARIOS = tuple(name for name in SCENARIOS if name != "custom")

def _apply(obj, values):
    allowed = {f.name for f in fields(obj)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    for key, value in values.items():
        setattr(obj, key, value)

def load_config(path=None, scenario=None):
    raw = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return config_from_dict(raw, scenario)

def config_from_dict(raw, scenario=None):
    cfg = Config()
    for key, value in raw.items():
        if key in ("simulation", "reward", "ppo", "llm"):
            _apply(getattr(cfg, key), value)
        elif key == "evaluation_seeds":
            cfg.evaluation_seeds = value
        else:
            raise ValueError(f"Unknown configuration section {key}")
    name = scenario or cfg.simulation.scenario
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name}")
    _apply(cfg.simulation, SCENARIOS[name])
    cfg.simulation.scenario = name
    s = cfg.simulation
    if s.network not in ("hyderabad", "grid"):
        raise ValueError("Simulation network must be hyderabad or grid")
    if min(s.restaurants, s.riders - s.rider_shortage, s.orders) < 1 or min(s.speed, s.city_size, s.arrival_horizon, s.traffic, s.traffic_peak) <= 0:
        raise ValueError("Simulation needs positive capacity, demand, speed and time")
    if s.prep_min < 0 or s.prep_max < s.prep_min or s.deadline_min <= 0 or s.deadline_max < s.deadline_min or s.max_lateness < 0:
        raise ValueError("Invalid preparation or deadline bounds")
    if s.recheck_interval <= 0 or s.city_size <= 2:
        raise ValueError("Recheck interval must be positive and city size must exceed 2")
    if s.matching_lookahead < 0:
        raise ValueError("Matching lookahead cannot be negative")
    if s.episode_duration is not None and s.episode_duration < s.arrival_horizon:
        raise ValueError("Episode duration must cover the arrival horizon")
    if not 0 <= s.outage_riders <= s.riders - s.rider_shortage or s.outage_start < 0 or s.outage_duration <= 0:
        raise ValueError("Invalid rider outage configuration")
    if cfg.reward.time_scale <= 0 or cfg.reward.distance_scale <= 0:
        raise ValueError("Reward scales must be positive")
    if min(cfg.ppo.hidden, cfg.ppo.epochs, cfg.ppo.minibatch, cfg.ppo.rollout) < 1:
        raise ValueError("PPO sizes must be positive")
    return cfg
