import unittest
from types import SimpleNamespace
from food_delivery_rl.config import Config
from food_delivery_rl.simulator.models import Order, Restaurant, Rider, Route
from food_delivery_rl.scheduling.feasibility import FeasibilityEngine
from food_delivery_rl.baselines import BaselineScheduler

class MatchingTests(unittest.TestCase):
    def test_matching_can_commit_a_faster_reserved_pickup(self):
        cfg = Config()
        cfg.simulation.speed = cfg.simulation.traffic = cfg.simulation.traffic_peak = 1
        engine = FeasibilityEngine(cfg.simulation)
        a = Restaurant("RA", (1, 0))
        b = Restaurant("RB", (-3, 0))
        orders = [Order("A", a, "CA", (1, 0), 0, 90, 0, (), status="pending"),
                  Order("B", b, "CB", (-3, 0), 0, 100, 0, (), status="pending")]
        route = Route((1, 0), (1, 0), (-3, 0), 0, 0, 0, 2, 0, 4)
        riders = [Rider("idle", (0, 0)),
                  Rider("busy", (1, 0), order_id="current", state="delivering", available_at=2, route=route)]
        env = SimpleNamespace(config=cfg, engine=engine, now=0, riders=riders, outage_windows={},
                              projected_available_at=lambda r: 0 if r.available else r.available_at,
                              feasibility=lambda: (orders, engine.matrix(orders, riders, 0)))
        self.assertEqual(BaselineScheduler("greedy").choose(env)[:2], ("B", "busy"))
        # Matching commits the earlier deadline among the two disjoint assignments.
        self.assertEqual(BaselineScheduler("matching").choose(env)[:2], ("A", "idle"))
        orders.pop(0)
        self.assertEqual(BaselineScheduler("matching").choose(env)[:2], ("B", "busy"))
