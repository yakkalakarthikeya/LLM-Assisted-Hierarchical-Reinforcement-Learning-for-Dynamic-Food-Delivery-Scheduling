import unittest
from food_delivery_rl.config import RewardConfig
from food_delivery_rl.simulator.reward import RewardLedger
from food_delivery_rl.simulator.models import Restaurant, Order

class RewardTests(unittest.TestCase):
    def test_elapsed_and_lateness(self):
        cfg = RewardConfig(delivery_time=1, queue_wait=1, lateness=2, time_scale=10)
        ledger = RewardLedger(cfg)
        o = Order("O", Restaurant("R", (0, 0)), "C", (1, 1), 0, 5, 1, (), status="pending")
        ledger.elapsed([o], 0, 10)
        self.assertAlmostEqual(ledger.total, -3)
        ledger.delivery(o, 10)
        self.assertAlmostEqual(ledger.total, -4)
        ledger.unserved()
        self.assertAlmostEqual(ledger.total, -16)
        ledger.invalid()
        self.assertAlmostEqual(ledger.total, -21)
