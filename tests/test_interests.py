"""Tests for interest matching (ml/interests.py)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.interests import InterestMatcher, because, blend, shortlist  # noqa: E402
from planner import DATA, load_checkers, load_json  # noqa: E402


class TestMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiles = load_json(DATA, "interest_tiles.json")
        cls.matcher = InterestMatcher(load_checkers()["cs"].data["courses"], tiles["majors"]["CS"], tiles["goals"])

    def top(self, matches, n=5):
        return sorted(matches, key=lambda c: -matches[c]["score"])[:n]

    def test_tile_finds_its_courses_and_names_shared_terms(self):
        m = self.matcher.match(["Cybersecurity & privacy"])
        self.assertIn("ECS 153", self.top(m))
        self.assertEqual(m["ECS 153"]["tile"], "Cybersecurity & privacy")
        self.assertTrue(m["ECS 153"]["terms"])

    def test_goal_tiles_count_and_are_labelled(self):
        m = self.matcher.match([], goal="Software or tech job")
        self.assertTrue(m)
        best = m[self.top(m, 1)[0]]
        self.assertIn("(from your goal)", because(best, []))

    def test_free_text_and_empty_query(self):
        self.assertIn("ECS 171", self.top(self.matcher.match(text="machine learning"), 10))
        self.assertEqual(self.matcher.match(), {})


class TestBlend(unittest.TestCase):
    ELECTIVES = [{"code": "A", "score": 0.9, "elective": True}, {"code": "B", "score": 0.5, "elective": True}]

    def test_weight_moves_interest_matches_up(self):
        matches = {"B": {"score": 0.4, "tile": "t", "terms": ["x"]}}
        self.assertEqual([r["code"] for r in blend(self.ELECTIVES, matches, 0.0)], ["A", "B"])
        self.assertEqual([r["code"] for r in blend(self.ELECTIVES, matches, 0.8)], ["B", "A"])

    def test_no_matches_keeps_readiness_order(self):
        self.assertEqual([r["blended"] for r in blend(self.ELECTIVES, {}, 1.0)], [0.9, 0.5])

    def test_shortlist_keeps_core_and_fills_elective_slots(self):
        scored = [{"code": f"R{i}", "elective": False} for i in range(12)] + [{"code": "E", "elective": True}]
        electives = [{"code": f"E{i}"} for i in range(8)]
        codes = [r["code"] for r in shortlist(scored, electives, k=15, min_electives=5)]
        self.assertEqual(codes[:12], [f"R{i}" for i in range(12)])
        self.assertEqual(codes[12:], [f"E{i}" for i in range(5)])


if __name__ == "__main__":
    unittest.main()
