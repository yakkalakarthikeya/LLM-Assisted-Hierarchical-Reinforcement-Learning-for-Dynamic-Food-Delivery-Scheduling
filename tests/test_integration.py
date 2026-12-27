import os
import tempfile
import unittest
from pathlib import Path
from food_delivery_rl.training.train import train, load_checkpoint
from food_delivery_rl.training.evaluate import evaluate
from food_delivery_rl.config import SCENARIOS, load_config
from food_delivery_rl.training.statistics import summarize, paired_tests
from tests.helpers import small_config

class IntegrationTests(unittest.TestCase):
    def test_training_checkpoint_and_evaluation(self):
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                train(cfg, "hierarchical", 4, 7, "cpu", "checkpoints/test.pt", 1)
                policy, mode, meta = load_checkpoint("checkpoints/test.pt")
                self.assertEqual((mode, meta["steps"]), ("hierarchical", 4))
                self.assertTrue(Path("checkpoints/test.best.pt").exists())
                rows = evaluate(lambda _: cfg, ["normal"], [101, 102],
                                ["fcfs", "hierarchical"], {"hierarchical": "checkpoints/test.pt"},
                                "results", "cpu")
                self.assertEqual(len(rows), 4)
                self.assertTrue(Path("results/episodes.csv").exists())
                self.assertTrue(Path("results/comparison.png").exists())
                self.assertTrue(paired_tests(rows, "hierarchical"))
            finally:
                os.chdir(old)

    def test_scenario_configuration(self):
        for scenario in SCENARIOS:
            self.assertEqual(load_config(scenario=scenario).simulation.scenario, scenario)

    def test_stop_and_resume_checkpoint(self):
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                Path("stop").touch()
                train(cfg, "hierarchical", 4, 3, "cpu", "checkpoints/run.pt", 0, stop_file="stop")
                _, _, first = load_checkpoint("checkpoints/run.pt")
                self.assertLess(first["steps"], 4)
                train(cfg, "hierarchical", 3, 3, "cpu", "checkpoints/resumed.pt", 0,
                      resume="checkpoints/run.pt")
                _, _, resumed = load_checkpoint("checkpoints/resumed.pt")
                self.assertEqual(resumed["steps"], first["steps"] + 3)
                self.assertTrue(resumed["optimizer"])
            finally:
                os.chdir(old)
