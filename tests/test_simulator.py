import unittest
from unittest.mock import patch
from food_delivery_rl.simulator.environment import DeliveryEnvironment, InvalidAssignment
from food_delivery_rl.simulator.models import Restaurant, Order, Rider
from food_delivery_rl.training.runner import run_episode
from food_delivery_rl.baselines import BaselineScheduler
from food_delivery_rl.visualization.replay import snapshot
from tests.helpers import small_config

class SimulatorTests(unittest.TestCase):
    def test_seed_and_arrivals(self):
        a, b = DeliveryEnvironment(small_config(), 12), DeliveryEnvironment(small_config(), 12)
        self.assertEqual([(o.arrival, o.customer) for o in a.orders], [(o.arrival, o.customer) for o in b.orders])
        self.assertTrue(all(o.arrival <= a.now for o in a.pending))
        self.assertTrue(any(o.status == "future" for o in a.orders))
        self.assertEqual(len(a.riders), 3)

    def test_movement_pickup_and_reavailability(self):
        cfg = small_config()
        restaurant = Restaurant("R", (2., 0.))
        orders = [Order("A", restaurant, "C1", (6., 0.), 0, 60, 10, ("normal",)),
                  Order("B", restaurant, "C2", (5., 1.), 0, 60, 10, ("normal",))]
        riders = [Rider("V1", (0., 0.)), Rider("V2", (0., 1.))]
        with patch("food_delivery_rl.simulator.environment.generate", return_value=([restaurant], riders, orders)):
            env = DeliveryEnvironment(cfg)
        env.assign("A", "V1")
        route = riders[0].route
        self.assertFalse(riders[0].available)
        self.assertEqual(riders[0].position((route.departure+route.pickup_arrival)/2), (1., 0.))
        self.assertEqual(riders[0].position(route.pickup), restaurant.location)
        self.assertRaises(InvalidAssignment, env.assign, "B", "V1")
        self.assertEqual(env.invalid_assignments, 1)
        env.assign("B", "V2")
        self.assertTrue(env.done)
        self.assertTrue(riders[0].available)
        self.assertEqual(riders[0].location, (6., 0.))
        self.assertEqual(orders[0].picked_at, 10)
        self.assertEqual(riders[0].history, ["A"])
        _, _, positions, _ = snapshot(env, route.departure + (route.pickup_arrival-route.departure)/2)
        self.assertEqual(positions["V1"][0], (1., 0.))

    def test_unserved_and_termination(self):
        cfg = small_config()
        cfg.simulation.deadline_min = cfg.simulation.deadline_max = 0.1
        cfg.simulation.max_lateness = 0
        env = DeliveryEnvironment(cfg, 3)
        self.assertTrue(env.done)
        self.assertTrue(all(o.status == "unserved" for o in env.orders))
        self.assertEqual(env.terminal_count, len(env.orders))

    def test_rider_outage(self):
        cfg = small_config()
        cfg.simulation.outage_riders = 1
        cfg.simulation.outage_start = 0
        cfg.simulation.outage_duration = 10
        env = DeliveryEnvironment(cfg, 3)
        self.assertEqual(env.riders[-1].state, "offline")
        self.assertFalse(env.riders[-1].available)
        run_episode(env, BaselineScheduler("fcfs"))
        self.assertEqual(env.riders[-1].state, "available")

    def test_episode_cutoff_expires_pending(self):
        cfg = small_config()
        cfg.simulation.arrival_horizon = 1
        cfg.simulation.episode_duration = 2
        cfg.simulation.speed = 0.001
        cfg.simulation.deadline_min = cfg.simulation.deadline_max = 10
        env = DeliveryEnvironment(cfg, 3)
        self.assertTrue(env.done)
        self.assertEqual(env.now, 2)
        self.assertTrue(all(o.unserved_at == 2 for o in env.orders))

    def test_cutoff_allows_committed_trip_to_finish(self):
        cfg = small_config()
        cfg.simulation.arrival_horizon = 1
        cfg.simulation.episode_duration = 2
        cfg.simulation.speed = cfg.simulation.traffic = 1
        restaurant = Restaurant("R", (1., 0.))
        orders = [Order("A", restaurant, "C1", (5., 0.), 0, 60, 0, ()),
                  Order("B", restaurant, "C2", (4., 0.), 0, 60, 0, ())]
        rider = Rider("V", (0., 0.))
        with patch("food_delivery_rl.simulator.environment.generate", return_value=([restaurant], [rider], orders)):
            env = DeliveryEnvironment(cfg)
        env.assign("A", "V")
        self.assertTrue(env.done)
        self.assertEqual(orders[0].status, "completed")
        self.assertEqual(orders[1].unserved_at, 2)
        self.assertEqual(rider.location, (5., 0.))

    def test_baselines_complete_without_invalid_assignments(self):
        for name in ("fcfs", "edf", "fixed", "greedy", "matching"):
            with self.subTest(name=name):
                env = DeliveryEnvironment(small_config(), 22)
                run_episode(env, BaselineScheduler(name))
                self.assertTrue(env.done)
                self.assertEqual(env.invalid_assignments, 0)
                self.assertEqual(sum(o.status in ("completed", "unserved") for o in env.orders), len(env.orders))
                self.assertTrue(all(r.available for r in env.riders))
