import unittest
from pathlib import Path
from food_delivery_rl.city_map.network import cached_network, haversine, direction
from food_delivery_rl.config import Config
from food_delivery_rl.simulator.environment import DeliveryEnvironment
from food_delivery_rl.baselines import BaselineScheduler
from food_delivery_rl.visualization.live import LiveSession
from food_delivery_rl.visualization.map_view import map_payload, render_map

ROOT = Path(__file__).resolve().parents[1]

class HyderabadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "data/hyderabad/hitec_madhapur.osm.json"
        cls.network = cached_network(cls.path)

    def test_graph_and_directed_route(self):
        n = self.network
        self.assertGreater(len(n.graph), 1000)
        self.assertEqual(direction({"oneway": "-1"}), -1)
        self.assertEqual(direction({"access": "private"}), 0)
        a, b = n.ids[0], n.ids[-1]
        path = n.path(n.coords[a], n.coords[b])
        self.assertGreaterEqual(path.distance + 1e-8, haversine(n.coords[a], n.coords[b]))
        self.assertEqual(len(path.segment_km), len(path.points)-1)
        for p, q in zip(path.points, path.points[1:]):
            self.assertTrue(n.graph.has_edge(n.node(p), n.node(q)))
        self.assertIs(path, n.path(n.coords[a], n.coords[b]))

    def test_entities_and_movement_use_road_nodes(self):
        cfg = Config()
        cfg.simulation.map_path = str(self.path)
        cfg.simulation.orders = 6
        cfg.simulation.riders = 2
        env = DeliveryEnvironment(cfg, 17)
        for o in env.orders:
            self.assertIn(o.customer, self.network.by_coord)
            self.assertIn(o.restaurant.location, self.network.by_coord)
        orders, mask = env.feasibility()
        i, j = next((i,j) for i in range(len(orders)) for j in range(len(env.riders)) if mask[i,j])
        route = env.engine.estimate(orders[i], env.riders[j], env.now).route
        self.assertIsNotNone(route.approach_path)
        self.assertAlmostEqual(route.approach_distance, route.approach_path.distance)
        self.assertIsNotNone(route.delivery_path)

    def test_live_map_and_recorded_decision(self):
        cfg = Config()
        cfg.simulation.map_path = str(self.path)
        cfg.simulation.orders = 5
        live = LiveSession(cfg, 12, BaselineScheduler("matching"), "matching")
        live.advance(20)
        self.assertTrue(live.env.decisions)
        payload = map_payload(live.env, live.time)
        self.assertTrue(payload["roads"])
        self.assertIn("canvas", render_map(live.env, live.time))
        d = live.env.decisions[0]
        self.assertIn("inspection", d["details"])
        self.assertAlmostEqual(sum(d["reward_components"].values()), d["reward"], places=6)
