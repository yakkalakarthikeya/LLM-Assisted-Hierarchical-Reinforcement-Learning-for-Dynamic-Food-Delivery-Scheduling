import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    def test_workspace_navigation(self):
        from food_delivery_rl.visualization.ui import PAGES
        path = Path(__file__).resolve().parents[1] / "food_delivery_rl/visualization/dashboard.py"
        app = AppTest.from_file(str(path), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertIn("city_live", app.session_state)
        next(b for b in app.button if b.label == "Start").click().run()
        self.assertFalse(app.exception)
        live = app.session_state["city_live"]
        live.pause()
        live.advance(20)
        self.assertTrue(live.env.decisions)
        app.radio[0].set_value(PAGES[1]).run()
        self.assertFalse(app.exception)
        app.radio[0].set_value(PAGES[2]).run()
        self.assertFalse(app.exception)
        app.radio[0].set_value(PAGES[3]).run()
        self.assertFalse(app.exception)
