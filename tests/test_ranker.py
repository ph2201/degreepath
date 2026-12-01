"""Tests for the course-ranking random forest (ml/ranker.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.ranker import FEATURES, Ranker, fits, mentions, render_ranked, training_queries  # noqa: E402
from ml.tune import metrics  # noqa: E402
from planner import load_checkers, load_histories, plan_prompt  # noqa: E402

FAST = {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 2, "max_features": "sqrt",
        "class_weight": "balanced_subsample"}


class TestHelpers(unittest.TestCase):
    def test_mentions_carries_subject(self):
        self.assertEqual(mentions("ECS 050; ECS 020; (ECS 034 or 036C)."), {"ECS 050", "ECS 020", "ECS 034", "ECS 036C"})

    def test_fits_pick_range_and_exclude(self):
        node = {"pick": 7, "from": ["ECS 120-189", "MAT 100-189"], "exclude": ["MAT 111"]}
        self.assertTrue(fits(node, "ECS 171", None))
        self.assertFalse(fits(node, "MAT 111", None))
        self.assertFalse(fits(node, "ECS 036A", None))

    def test_fits_by_track(self):
        node = {"by_track": {"Neurobiology": "NPB 100L", "Physiology": "NPB 101L"}}
        self.assertTrue(fits(node, "NPB 100L", "Neurobiology"))
        self.assertFalse(fits(node, "NPB 101L", "Neurobiology"))
        self.assertTrue(fits(node, "NPB 101L", None))

    def test_metrics_perfect_and_empty_ranking(self):
        y = np.array([1, 1, 0, 0])
        self.assertEqual(metrics(np.array([4, 3, 2, 1.0]), y, k=2), {"recall": 1.0, "precision": 1.0, "ndcg": 1.0})
        self.assertEqual(metrics(np.array([1, 2, 3, 4.0]), y, k=2)["recall"], 0.0)


class TestRanker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkers = load_checkers()
        cls.histories = load_histories()
        cls.ranker = Ranker.train(cls.checkers, cls.histories, FAST)

    def test_training_queries_have_positives_and_all_features(self):
        queries = training_queries(self.ranker.index, self.histories)
        self.assertTrue(queries)
        for q in queries:
            self.assertEqual(q["X"].shape, (len(q["codes"]), len(FEATURES)))
            self.assertGreater(q["y"].sum(), 0)

    def test_ranks_only_real_untaken_courses_with_prereqs_met(self):
        chk = self.checkers["cs"]
        hist = {"id": "t", "major": "cs", "track": None, "equivalents": {}, "terms": [
            {"term": "AP/IB/transfer credit", "courses": ["MAT 021A", "MAT 021B"]},
            {"term": "Fall 2025", "courses": ["ECS 036A", "MAT 021C", "UWP 001"]},
            {"term": "Winter 2026", "courses": ["ECS 036B", "ECS 020", "MAT 022A"]}]}
        ranked = self.ranker.rank(chk, hist, ["Spring 2026"], k=10)
        self.assertEqual(len(ranked), 10)
        codes = [r["code"] for r in ranked]
        self.assertEqual(len(set(codes)), 10)
        for code in codes:
            self.assertIn(code, chk.courses)
            self.assertNotIn(code, {"ECS 036A", "ECS 036B", "ECS 020", "MAT 021C"})
        self.assertNotIn("ECS 150", codes)  # needs ECS 036C and ECS 050 first
        scores = [r["score"] for r in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_data_science_student_gets_domain_electives(self):
        chk = self.checkers["ds"]
        for track in ("Data Science B.S.", None):
            hist = {"id": "t", "major": "ds", "track": track, "equivalents": {}, "terms": [
                {"term": "Fall 2025", "courses": ["MAT 021A", "STA 035A", "ECS 017"]},
                {"term": "Winter 2026", "courses": ["MAT 021B", "STA 035B", "ECS 032A"]}]}
            electives = [r["code"] for r in self.ranker.score(chk, hist, ["Spring 2026"]) if r["elective"]]
            self.assertTrue(electives, track)

    def test_courses_that_give_no_credit_are_not_candidates(self):
        hist = {"id": "t", "major": "ds", "track": "Data Science B.S.", "equivalents": {}, "terms": [
            {"term": "Fall 2025", "courses": ["ECS 032B", "ECS 165A", "STA 035C"]}]}
        codes = [r["code"] for r in self.ranker.score(self.checkers["ds"], hist, ["Winter 2026"])]
        self.assertNotIn("ECS 116", codes)

    def test_prompt_includes_ranked_block_only_when_given(self):
        ranked = [{"code": "ECS 036C", "title": "Data Structures", "units": "4", "score": 0.9, "why": "x"}]
        test = {"cut": None, "terms": ["Spring 2026"]}
        self.assertIn("[ECS 036C]", plan_prompt(test, "record", render_ranked(ranked)))
        self.assertNotIn("ranked for this student", plan_prompt(test, "record"))


if __name__ == "__main__":
    unittest.main()
