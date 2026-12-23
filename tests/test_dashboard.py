"""Exercise the dashboard without requiring the raw passenger dataset."""

import unittest

from streamlit.testing.v1 import AppTest

from titanic_ml.paths import PROJECT_ROOT


class DashboardTests(unittest.TestCase):
    def test_prediction_and_explorer(self):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertTrue(any(metric.label == "Holdout accuracy" for metric in app.metric))
        initial = next(metric.value for metric in app.metric if metric.label == "Probability of survival")

        app.selectbox(key="ticket_class").select(3)
        app.selectbox(key="sex").select("male")
        app.selectbox(key="title").select("Mr")
        app.checkbox(key="age_unknown").check()
        app.checkbox(key="fare_unknown").check()
        app.selectbox(key="port").select("Unknown")
        next(button for button in app.button if button.label == "Estimate survival").click().run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        updated = next(metric.value for metric in app.metric if metric.label == "Probability of survival")
        self.assertNotEqual(initial, updated)
        self.assertTrue(updated.endswith("%"))

        app.multiselect(key="filter_class").set_value([]).run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertTrue(any("No passengers match" in message.value for message in app.info))


if __name__ == "__main__":
    unittest.main()
