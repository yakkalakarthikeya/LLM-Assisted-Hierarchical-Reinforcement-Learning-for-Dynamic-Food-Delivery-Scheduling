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

    def test_past_deadlines_still_deliver_all_orders(self):
        cfg = small_config()
        cfg.simulation.deadline_min = cfg.simulation.deadline_max = 0.1
        env = DeliveryEnvironment(cfg, 3)
        run_episode(env, BaselineScheduler("fcfs"))
        self.assertTrue(env.done)
        self.assertTrue(all(o.status == "completed" and o.completed_at > o.deadline for o in env.orders))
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

    def test_impossible_hard_operating_limit_terminates(self):
        cfg = small_config()
        cfg.simulation.max_pickup_km = 1e-6
        env = DeliveryEnvironment(cfg, 3)
        self.assertTrue(env.done)
        self.assertTrue(all(o.unserved_reason == "no_feasible_rider" for o in env.orders))

    def test_reserve_faster_pickup_without_interrupting_the_active_trip(self):
        cfg = small_config()
        cfg.simulation.speed = cfg.simulation.traffic = cfg.simulation.traffic_peak = 1
        first = Restaurant("R1", (0., 0.))
        second = Restaurant("R2", (2., 0.))
        orders = [Order("A", first, "C1", (1., 0.), 0, 60, 0, ()),
                  Order("B", second, "C2", (4., 0.), 0, 1, 0, ()),
                  Order("C", second, "C3", (3., 0.), 0, 1, 0, ())]
        rider = Rider("V", (0., 0.))
        idle = Rider("W", (9., 0.))
        with patch("food_delivery_rl.simulator.environment.generate", return_value=([first, second], [rider, idle], orders)):
            env = DeliveryEnvironment(cfg)
        env.assign("A", "V")
        plans = env.engine.candidates(orders[1], env.riders, env.now)
        self.assertEqual([p.feasible for p in plans], [True, False])
        self.assertEqual([p.route.pickup for p in plans], [2, 7])
        env.assign("B", "V")
        self.assertEqual((rider.order_id, rider.reservation[0]), ("A", "B"))
        self.assertEqual(orders[1].status, "reserved")
        self.assertEqual(env.engine.candidates(orders[2], env.riders, env.now)[0].reason, "Next trip already reserved")
        _, status, positions, _ = snapshot(env, .5)
        self.assertEqual(status["B"], "reserved")
        self.assertEqual(positions["V"], ((.5, 0.), "delivering"))
        run_episode(env, BaselineScheduler("fcfs"))
        self.assertTrue(env.done)
        self.assertEqual(rider.history, ["A", "B"])
        self.assertEqual(orders[0].completed_at, 1)
        self.assertEqual(orders[1].completed_at, 4)
        self.assertTrue(all(o.status == "completed" for o in orders))

    def test_reservation_waits_until_after_outage(self):
        cfg = small_config()
        s = cfg.simulation
        s.speed = s.traffic = s.traffic_peak = 1
        s.outage_riders, s.outage_start, s.outage_duration = 1, 1, 5
        restaurant = Restaurant("R", (0., 0.))
        orders = [Order("A", restaurant, "C1", (2., 0.), 0, 60, 0, ()),
                  Order("B", restaurant, "C2", (1., 0.), 0, 3, 0, ())]
        rider = Rider("V", (0., 0.))
        with patch("food_delivery_rl.simulator.environment.generate", return_value=([restaurant], [rider], orders)):
            env = DeliveryEnvironment(cfg)
        env.assign("A", "V")
        env.assign("B", "V")
        self.assertEqual(env.decisions[1]["route"].departure, 6)
        self.assertEqual(orders[0].completed_at, 2)
        self.assertEqual(orders[1].picked_at, 8)
        self.assertEqual(orders[1].completed_at, 9)

    def test_baselines_complete_without_invalid_assignments(self):
        for name in ("fcfs", "edf", "fixed", "greedy", "matching"):
            with self.subTest(name=name):
                env = DeliveryEnvironment(small_config(), 22)
                run_episode(env, BaselineScheduler(name))
                self.assertTrue(env.done)
                self.assertEqual(env.invalid_assignments, 0)
                self.assertTrue(all(o.status == "completed" for o in env.orders))
                self.assertTrue(all(r.available for r in env.riders))
