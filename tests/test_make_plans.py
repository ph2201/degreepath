"""Tests for times_block, plan_prompt with class times, and make_plans in planner.py."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import planner as P  # noqa: E402

TEST = {"cut": "Fall 2026", "terms": ["Winter 2027", "Spring 2027"]}
USAGE = {"input": 10, "cache_write": 0, "cache_read": 0, "output": 5, "seconds": 0.1, "stop": "end_turn"}
TIMES = {
    "Winter 2027": {
        "ECS 036A": {"A01": [{"days": "MWF", "start": 600, "end": 650}]},
    }
}


class TestTimesPrompt(unittest.TestCase):
    def test_times_block_normalises_codes_and_returns_empty_when_missing(self):
        block = P.times_block(["ecs 36a"], ["Winter 2027"], times=TIMES)
        self.assertIn("ECS 036A, Winter 2027: MWF 10:00 AM-10:50 AM", block)
        self.assertEqual(P.times_block(["ECS 999"], ["Winter 2027"], times=TIMES), "")

    def test_plan_prompt_includes_times_block_when_provided(self):
        block = P.times_block(["ECS 036A"], ["Winter 2027"], times=TIMES)
        prompt = P.plan_prompt(TEST, "record", "ranked block", block)
        self.assertIn("ranked block", prompt)
        self.assertIn("ECS 036A, Winter 2027: MWF 10:00 AM-10:50 AM", prompt)
        self.assertIn("fit together without overlapping", prompt)


def _reply(body):
    return f"Plan below.\n```json\n{body}\n```"


class TestParsePlan(unittest.TestCase):
    def test_well_formed_plan_is_normalised(self):
        self.assertEqual(P.parse_plan(_reply('{"Winter 2027": ["ecs 36a"]}')), {"Winter 2027": ["ECS 036A"]})

    def test_term_labels_are_canonical(self):
        plan = P.parse_plan(_reply('{"winter 2027": ["ECS 020"], "Spring Quarter 2027": ["ECS 036A"]}'))
        self.assertEqual(list(plan), ["Winter 2027", "Spring 2027"])

    def test_malformed_plans_are_rejected(self):
        for body in (
            "{}",
            '{"Winter 2027": [null]}',
            '{"Winter 2027": [{"code": "ECS 020"}]}',
            '{"Winter 2027": "ECS 020, ECS 036A"}',
            '{"plan": {"Winter 2027": ["ECS 020"]}}',
        ):
            with self.subTest(body=body):
                self.assertIsNone(P.parse_plan(_reply(body)))


class TestMakePlans(unittest.TestCase):
    def test_empty_variants_returns_empty_dict(self):
        self.assertEqual(P.make_plans("haiku-5.5", "sys", TEST, "record", variants={}), {})

    def test_runs_all_variants_with_variant_prompts_and_preserves_order(self):
        seen = {}

        def fake_ask(model, system, turns, fallback=P.FALLBACK):
            prompt = turns[0]
            for name, nudge in P.VARIANTS.items():
                if nudge in prompt:
                    seen[name] = (model, fallback, prompt)
                    return f"reply for {name}", dict(USAGE), model
            raise AssertionError("missing variant nudge")

        with patch.object(P, "ask_with_fallback", side_effect=fake_ask):
            out = P.make_plans("haiku-5.5", "sys", TEST, "record", ranked="R", times="T")

        self.assertEqual(list(out.keys()), ["Plan A", "Plan B", "Plan C"])
        for name in P.VARIANTS:
            self.assertEqual(out[name]["text"], f"reply for {name}")
            self.assertEqual(out[name]["model"], "haiku-5.5")
            self.assertIsNone(out[name]["error"])
            self.assertIn("R", seen[name][2])
            self.assertIn("T", seen[name][2])
        self.assertEqual(seen["Plan A"][1], P.FALLBACK)
        self.assertIsNone(seen["Plan B"][1])
        self.assertIsNone(seen["Plan C"][1])

    def test_only_first_variant_falls_back_to_gemini_on_primary_failure(self):
        calls = []

        def fake_ask(model, system, turns):
            calls.append(model)
            if model == "haiku-5.5":
                raise RuntimeError("HTTP 503: down")
            return "gemini plan", dict(USAGE)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "GEMINI_API_KEY": "g"}), \
             patch.object(P, "ask", side_effect=fake_ask):
            out = P.make_plans("haiku-5.5", "sys", TEST, "record")

        self.assertEqual(calls.count("gemini-3-flash"), 1)
        self.assertEqual(out["Plan A"]["text"], "gemini plan")
        self.assertEqual(out["Plan A"]["model"], "gemini-3-flash")
        self.assertIsNone(out["Plan A"]["error"])
        for name in ("Plan B", "Plan C"):
            self.assertIsNone(out[name]["text"])
            self.assertIsNone(out[name]["model"])
            self.assertIn("HTTP 503", out[name]["error"])

    def test_plan_signature_is_order_independent_and_normalised(self):
        a = P.plan_signature({"Winter 2027": ["ecs 150", "ECS 122A"]})
        b = P.plan_signature({"Winter 2027": ["ECS 122A", "ECS 150"]})
        self.assertEqual(a, b)
        self.assertIsNone(P.plan_signature(None))

    def test_alternative_prompts_reference_plan_a_and_handle_single_quarter(self):
        plan_a = {"Winter 2027": ["ECS 122A", "ECS 171"], "Spring 2027": ["ECS 150", "ECS 170"]}
        two_q = P.alternative_prompts(TEST, "record", "ranked", "times", plan_a=plan_a)
        self.assertEqual(list(two_q.keys()), ["Plan B", "Plan C"])
        self.assertIn("ECS 122A, ECS 171", two_q["Plan B"])
        self.assertIn("ECS 150, ECS 170", two_q["Plan C"])
        self.assertIn("different quarter", two_q["Plan C"])

        one_q = P.alternative_prompts(
            {"cut": None, "terms": ["Winter 2027"]}, "record", "ranked", "", plan_a={"Winter 2027": ["ECS 122A"]}
        )
        self.assertIn("single quarter", one_q["Plan C"])
        self.assertNotIn("different quarters", one_q["Plan C"])


if __name__ == "__main__":
    unittest.main()
