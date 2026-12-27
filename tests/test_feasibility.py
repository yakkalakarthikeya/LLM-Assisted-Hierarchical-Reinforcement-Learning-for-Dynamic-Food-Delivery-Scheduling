import unittest
import numpy as np
from food_delivery_rl.config import SimulationConfig
from food_delivery_rl.simulator.models import Restaurant, Order, Rider
from food_delivery_rl.scheduling.feasibility import FeasibilityEngine

class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimulationConfig(speed=1, traffic=1, traffic_peak=1)
        self.engine = FeasibilityEngine(self.cfg)
        self.order = Order("O", Restaurant("R", (4, 0)), "C", (7, 0), 0, 20, 10, (), status="pending")
        self.rider = Rider("V", (0, 0))

    def test_concurrent_preparation(self):
        result = self.engine.estimate(self.order, self.rider, 0)
        self.assertTrue(result.feasible)
        self.assertEqual(result.route.pickup_arrival, 4)
        self.assertEqual(result.route.pickup, 10)
        self.assertEqual(result.route.finish, 13)

    def test_mask_deadline_busy_empty(self):
        self.order.deadline = 0
        self.cfg.max_lateness = 0
        self.assertFalse(self.engine.estimate(self.order, self.rider, 0).feasible)
        self.rider.state = "delivering"
        self.assertIsNone(self.engine.estimate(self.order, self.rider, 0).route)
        self.assertEqual(self.engine.matrix([], [self.rider], 0).shape, (0, 1))
        self.assertEqual(self.engine.matrix([self.order], [], 0).shape, (1, 0))
        np.testing.assert_array_equal(self.engine.matrix([self.order], [self.rider], 0), [[False]])
