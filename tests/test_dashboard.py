"""HTTP and policy correctness checks for the local React dashboard."""
import unittest
from unittest.mock import patch

from food_delivery_rl.visualization.dashboard import app, training_options, evaluation_options
from food_delivery_rl.visualization.episode import simulation_config


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        response = cls.client.post("/api/episode", json={"seed":103, "scenario":"batch", "orders":50})
        if response.status_code != 200:
            raise RuntimeError(response.json)
        cls.example = response.json

    def test_batch_is_a_real_fifty_order_decision(self):
        result = self.example
        first, second = result["decisions"][:2]
        self.assertEqual(len(first["orders"]), 50)
        self.assertEqual(first["time"], second["time"])
        self.assertTrue(all(o["arrival"] == 0 for o in result["orders"]))
        self.assertTrue(any(not o["feasible"] for o in first["orders"]))
        self.assertNotIn(first["order"], [o["id"] for o in second["orders"]])
        rider = next(r for r in second["riders"] if r["id"] == first["rider"])
        self.assertEqual(rider["reason"], "Busy")
        self.assertEqual(rider["probability"], 0)
        self.assertEqual([e[3] for e in result["events"] if e[1]=="dispatch"], list(range(len(result["decisions"]))))

    def test_both_policy_distributions_match_selected_actions(self):
        for d in self.example["decisions"]:
            for kind in ("order","rider"):
                candidates = d[kind+"s"]
                self.assertAlmostEqual(sum(c["probability"] for c in candidates), 1, places=5)
                self.assertEqual(max(candidates,key=lambda c:c["probability"])["id"], d[kind])
                for c in candidates:
                    if not c["feasible"]:
                        self.assertEqual(c["probability"], 0)
                    self.assertTrue(c["inputs"])
            chosen = next(o for o in d["orders"] if o["id"]==d["order"])
            for order in d["orders"]:
                self.assertEqual(order["feasible"], order["best_finish"] <= order["limit"] + 1e-8)
            self.assertEqual(chosen["eligible"], [r["id"] for r in d["riders"] if r["feasible"]])
            self.assertIn(d["rider"], chosen["eligible"])
            self.assertAlmostEqual(sum(d["components"].values()), d["reward"], places=6)
            self.assertLessEqual(d["finish"],chosen["deadline"]+1e-8)

    def test_regular_cases_and_baseline(self):
        result = self.client.post("/api/episode", json={"algorithm":"matching","scenario":"normal","orders":6}).json
        self.assertGreater(len(set(o["arrival"] for o in result["orders"])), 1)
        first = result["decisions"][0]
        self.assertLess(len(first["orders"]),6)
        self.assertTrue(all(c["probability"] is None for c in first["riders"]+first["orders"]))
        self.assertFalse(simulation_config({"scenario":"peak"}).simulation.batch_arrival)

    def test_map_catalog_and_results(self):
        self.assertEqual(self.client.get("/api/health").json["status"], "ok")
        self.assertGreater(len(self.client.get("/api/map").json["roads"]),1000)
        cat = self.client.get("/api/catalog").json
        self.assertIn("hyderabad_smoke",cat["runs"])
        self.assertIn("hyderabad_hierarchical.pt",[m["name"] for m in cat["models"]])
        self.assertTrue(self.client.get("/api/results/hyderabad_smoke").json["summary"])
        self.assertTrue(self.client.get("/api/logs/hyderabad_hierarchical").json["updates"])

    def test_api_rejects_invalid_or_cross_origin_requests(self):
        for data in ({"orders":0},{"riders":10000},{"checkpoint":"../something.pt"},
                     {"algorithm":"numeric","checkpoint":"hyderabad_hierarchical.pt"}):
            self.assertEqual(self.client.post("/api/episode",json=data).status_code,400)
        with patch("food_delivery_rl.visualization.dashboard.start_job") as start:
            r = self.client.post("/api/job/training",json={},headers={"Origin":"https://other.example"})
            self.assertEqual(r.status_code,403)
            start.assert_not_called()

    def test_lab_and_custom_evaluation_options(self):
        cfg,args = training_options({"resume":"hyderabad_hierarchical.pt","steps":4})
        self.assertIn("--resume",args)
        self.assertEqual(cfg.simulation.network,"hyderabad")
        cfg,args = evaluation_options(dict(custom=True,scenarios=["normal"],algorithms=["fcfs","numeric"],
                                           seeds="101, 102",orders=5,delay=7))
        self.assertEqual((cfg.simulation.orders,cfg.simulation.prep_delay),(5,7))
        self.assertIn("custom",args)
        self.assertIn("numeric=checkpoints/hyderabad_numeric.pt",args)
