"""Tests for the course-offering random forest (ml/offering.py)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.offering import FEATURES, OfferingModel, features, history, summarise, training_set  # noqa: E402
from planner import INDEX, load_json  # noqa: E402

FAST = {"n_estimators": 30, "min_samples_leaf": 5}
EVERY_QUARTER = ["Fall 2024", "Winter 2025", "Spring 2025", "Fall 2025", "Winter 2026"]
WINTERS = ["Winter 2023", "Winter 2024", "Winter 2025", "Winter 2026"]


class TestFeatures(unittest.TestCase):
    def test_history_keeps_four_latest_and_ignores_target_and_summer(self):
        offered = ["Summer 2024", *EVERY_QUARTER, "Winter 2027"]
        self.assertEqual(len(history(offered)), 4)
        self.assertEqual(history(offered), history(EVERY_QUARTER[1:]))

    def test_features_are_relative_to_the_season(self):
        f = dict(zip(FEATURES, features("ECS 165A", WINTERS, "Winter")))
        self.assertEqual((f["season_count"], f["latest_season"], f["span"]), (4, 1.0, 9))
        self.assertEqual(dict(zip(FEATURES, features("ECS 165A", WINTERS, "Spring")))["season_count"], 0)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.courses = load_json(INDEX)["courses"]
        cls.model = OfferingModel.train(cls.courses, FAST)

    def test_training_skips_unpublished_subjects_and_thin_records(self):
        codes, X, y = training_set(self.courses)
        self.assertFalse([c for c in codes if c.startswith("ECS ")])
        self.assertTrue((X[:, FEATURES.index("records")] >= 3).all())
        self.assertTrue(0 < y.mean() < 1)

    def test_labels(self):
        p = self.model.predict
        self.assertEqual(p({"code": "STA 141A", "offered": [*EVERY_QUARTER, "Winter 2027"]}, "Winter 2027")["label"],
                         "Scheduled")
        self.assertEqual(p({"code": "STA 199", "offered": EVERY_QUARTER}, "Winter 2027")["label"], "Not scheduled")
        self.assertEqual(p({"code": "ECS 999", "offered": ["Fall 2025"]}, "Spring 2027")["label"], "No data")
        self.assertEqual(p({"code": "ECS 165A", "offered": WINTERS}, "Winter 2028")["label"], "High")
        self.assertEqual(p({"code": "ECS 165A", "offered": WINTERS}, "Spring 2027")["label"], "Low")

    def test_unpublished_subject_uses_the_forest_in_winter_2027(self):
        self.assertIn("ECS", self.model.unpublished)
        self.assertEqual(self.model.predict({"code": "ECS 150", "offered": EVERY_QUARTER}, "Winter 2027")["label"],
                         "High")

    def test_summary(self):
        self.assertEqual(summarise(["High", "Scheduled", "High", "No data"]), "1 Scheduled, 2 High, 1 No data")


if __name__ == "__main__":
    unittest.main()
