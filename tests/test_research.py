"""Regression checks for paired inference, workload masks and cached inference."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from food_delivery_rl.config import LLMConfig
from food_delivery_rl.llm.interpreter import ContextInterpreter
from food_delivery_rl.scheduling.feasibility import FeasibilityEngine
from food_delivery_rl.simulator.models import Order, Restaurant, Rider
from food_delivery_rl.training.statistics import paired_randomization, holm_adjust
from tests.helpers import small_config


class ResearchTests(unittest.TestCase):
    def test_constant_pair_differences_do_not_report_zero_p(self):
        self.assertEqual(paired_randomization([1, 1]), (.5, "exact sign flip"))
        self.assertEqual(paired_randomization([0, 0])[0], 1)
        self.assertGreater(paired_randomization([2] * 20, draws=500)[0], 0)
        rows = [{"p": .04}, {"p": .01}, {"p": .02}]
        holm_adjust(rows)
        self.assertEqual([r["p_holm"] for r in rows], [.04, .03, .04])

    def test_pickup_and_workload_limits(self):
        config = small_config().simulation
        config.max_pickup_km = 3
        config.max_rider_trips = 2
        engine = FeasibilityEngine(config)
        order = Order("O", Restaurant("S",(0,0)), "C",(0,1),0,90,0,())
        order.status = "pending"
        rider = Rider("R",(4,0))
        self.assertEqual(engine.estimate(order,rider,0).reason,"Pickup distance limit")
        rider.location = (2,0)
        self.assertTrue(engine.estimate(order,rider,0).feasible)
        rider.workload = 2
        self.assertEqual(engine.estimate(order,rider,0).reason,"Rider trip limit")
        rider.order_id = "other"
        self.assertEqual(engine.estimate(order,rider,0).reason,"Current trip unavailable")

    def test_strict_message_cache_reuses_real_inference_across_order_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = LLMConfig(mode="api", cache_path=str(Path(tmp)/"cache.json"),
                            api_key_env="", reuse_messages=True, strict_cache=True)
            reply = dict(order_id="context",delay_risk=.1,
                         pickup_disruption=0,confidence=.8,exception_flag=0,summary="Short window")
            response = {"choices":[{"message":{"content":json.dumps(reply)}}]}
            with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(response).encode())):
                self.assertEqual(ContextInterpreter(cfg).interpret("first",["short window"]).source,"api")
            cfg.mode = "cached"
            with patch("urllib.request.urlopen") as request:
                interpreter = ContextInterpreter(cfg)
                result = interpreter.interpret("second",["short window"])
                self.assertEqual((result.order_id,result.source),("second","cached"))
                with self.assertRaisesRegex(ValueError,"missing or invalid"):
                    interpreter.interpret("third",["uncached"])
                request.assert_not_called()
