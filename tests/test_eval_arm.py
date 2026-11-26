"""Tests for the eval harness's plain vs ranked plan arms."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import harness  # noqa: E402
from ml.ranker import Ranker, recommend, render_ranked, training_queries, without_student  # noqa: E402
from planner import load_checkers, load_histories, plan_prompt, render_history  # noqa: E402

FAST = {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 2, "max_features": "sqrt",
        "class_weight": "balanced_subsample"}
TEST = next(t for t in harness.PLAN_TESTS if t["id"] == "cs-01-early")
REPLY = '```json\n{"Winter 2023": ["MAT 022A"], "Spring 2023": ["ECS 036B"]}\n```'
USAGE = {"input": 1, "cache_write": 0, "cache_read": 0, "output": 1, "seconds": 0.1, "stop": "end_turn"}


class StubOffering:
    def predict(self, course, term):
        return {"p": None, "label": "No data"}


def fake_ask(model, system, turns):
    return REPLY, dict(USAGE)


class TestHeldOutRanker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkers = load_checkers()
        cls.histories = {i: h for i, h in load_histories().items() if h["major"] in cls.checkers}
        cls.ranker = Ranker.train(cls.checkers, without_student(cls.histories, "cs-01"), FAST)

    def test_held_out_student_is_absent_from_training_data(self):
        self.assertNotIn("cs-01", self.ranker.students)
        self.assertIn("cs-02", self.ranker.students)
        queries = training_queries(self.ranker.index, without_student(self.histories, "cs-01"))
        self.assertNotIn("cs-01", {q["student"] for q in queries})
        self.assertIn("cs-02", {q["student"] for q in queries})

    def test_cache_reuses_one_ranker_per_student(self):
        cache = {}
        a = harness.get_ranker(cache, self.checkers, self.histories, "cs-01", FAST)
        b = harness.get_ranker(cache, self.checkers, self.histories, "cs-01", FAST)
        c = harness.get_ranker(cache, self.checkers, self.histories, "npb-01", FAST)
        self.assertIs(a, b)
        self.assertIsNot(a, c)
        self.assertNotIn("cs-01", a.students)
        self.assertNotIn("npb-01", c.students)


class TestRankedPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkers = load_checkers()
        cls.histories = {i: h for i, h in load_histories().items() if h["major"] in cls.checkers}
        cls.ranker = Ranker.train(cls.checkers, without_student(cls.histories, "cs-01"), FAST)
        cls.matchers = harness.load_matchers(cls.checkers)
        cls.hist = harness.truncate(cls.histories["cs-01"], TEST["cut"])

    def test_ranked_prompt_contains_ranked_block(self):
        ranked, electives = recommend(self.ranker, StubOffering(), self.matchers["cs"],
                                      self.checkers["cs"], self.hist, TEST["terms"])
        self.assertTrue(ranked)
        block = render_ranked(ranked)
        prompt = plan_prompt(TEST, render_history(self.hist), block)
        self.assertIn("ranked for this student", prompt)
        self.assertIn(f"[{ranked[0]['code']}]", prompt)
        self.assertTrue(any(r.get("offering") for r in ranked))
        self.assertTrue(electives)

    def test_plain_prompt_has_no_ranked_block(self):
        prompt = plan_prompt(TEST, render_history(self.hist))
        self.assertNotIn("ranked for this student", prompt)
        self.assertEqual(prompt, plan_prompt(TEST, render_history(self.hist), ""))


class TestHarnessArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkers = load_checkers()
        cls.histories = {i: h for i, h in load_histories().items() if h["major"] in cls.checkers}
        cls.matchers = harness.load_matchers(cls.checkers)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = self.tmp.name
        self.patcher = patch.object(harness, "RESULTS", self.results)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_saved_paths_keep_plain_files_and_separate_ranked(self):
        plain, _ = harness.saved("haiku-5.5", "cs-01-early", 1)
        ranked, _ = harness.saved("haiku-5.5", "cs-01-early", 1, "ranked")
        self.assertEqual(plain, os.path.join(self.results, "raw", "haiku-5.5", "cs-01-early.1.json"))
        self.assertEqual(ranked, os.path.join(self.results, "raw", "haiku-5.5+ranked", "cs-01-early.1.json"))
        self.assertNotEqual(plain, ranked)

    def test_plain_arm_prompt_unchanged(self):
        captured = []

        def ask(model, system, turns):
            captured.append(turns[0])
            return fake_ask(model, system, turns)

        with patch.object(harness, "ask", ask):
            harness.run_plan("haiku-5.5", self.checkers, self.histories, False, 1, "plain", [TEST])
        expected = plan_prompt(TEST, render_history(harness.truncate(self.histories["cs-01"], TEST["cut"])))
        self.assertEqual(captured[0], expected)
        self.assertNotIn("ranked for this student", captured[0])
        path, rec = harness.saved("haiku-5.5", TEST["id"], 1)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(rec["arm"], "plain")
        self.assertNotIn("ranked", rec)

    def test_ranked_arm_prompt_includes_block_and_holds_student_out(self):
        captured, cache = [], {}

        def ask(model, system, turns):
            captured.append(turns[0])
            return fake_ask(model, system, turns)

        with patch.object(harness, "ask", ask):
            harness.run_plan("haiku-5.5", self.checkers, self.histories, False, 1, "ranked", [TEST],
                             cache, StubOffering(), self.matchers, FAST)
        self.assertIn("ranked for this student", captured[0])
        self.assertNotIn("cs-01", cache["cs-01"].students)
        path, rec = harness.saved("haiku-5.5", TEST["id"], 1, "ranked")
        self.assertTrue(os.path.exists(path))
        self.assertEqual(rec["arm"], "ranked")
        self.assertIn("ranked for this student", rec["ranked"])
        self.assertTrue(rec["score"]["parsed"])

    def test_old_files_without_arm_field_still_summarise(self):
        path, _ = harness.saved("haiku-5.5", TEST["id"], 1)
        rec = {"suite": "plan", "test": TEST, "reply": REPLY, "usage": USAGE, "trial": 1}
        harness.save(path, rec)
        ranked_path, _ = harness.saved("haiku-5.5", TEST["id"], 1, "ranked")
        ranked = {**rec, "arm": "ranked", "ranked": "Courses ranked for this student by DegreePath"}
        harness.save(ranked_path, ranked)
        harness.summarise(self.histories, self.checkers)
        with open(os.path.join(self.results, "summary.md")) as f:
            text = f.read()
        self.assertIn("| haiku-5.5 |", text)
        self.assertIn("| haiku-5.5+ranked |", text)
        self.assertIn("## Plain vs ranked", text)
        self.assertIn("cs-01-early", text.split("## Plain vs ranked", 1)[1])
        with open(path) as f:
            self.assertNotIn("arm", json.load(f))

    def test_parse_args_arm_and_test(self):
        args = harness.parse_args(["haiku-5.5", "--arm", "both", "--test", "cs-01-early", "--suite", "plan"])
        self.assertEqual(args.arm, "both")
        self.assertEqual(args.tests, ["cs-01-early"])
        self.assertEqual(harness.parse_args([]).arm, "plain")


if __name__ == "__main__":
    unittest.main()
