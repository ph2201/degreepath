"""Tests for SSE streaming in planner.py and UI helper functions in app.py."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
import planner as P  # noqa: E402


class FakeResponse:
    def __init__(self, lines):
        self._lines = [line.encode("utf-8") for line in lines]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self._lines)


class StubOffering:
    def predict(self, course, term):
        return {"p": 0.85, "label": "High"}


class TestPlannerStreaming(unittest.TestCase):
    def test_anthropic_sse_stream_accumulates_text_usage_and_events(self):
        events = []
        sse = [
            "event: message_start\n",
            "data: " + json.dumps({
                "type": "message_start",
                "message": {"usage": {"input_tokens": 100, "cache_creation_input_tokens": 50, "cache_read_input_tokens": 200}},
            }) + "\n\n",
            "data: " + json.dumps({"type": "content_block_start", "content_block": {"type": "thinking"}}) + "\n\n",
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "checking"}}) + "\n\n",
            "data: " + json.dumps({"type": "content_block_start", "content_block": {"type": "text"}}) + "\n\n",
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello "}}) + "\n\n",
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "plan!"}}) + "\n\n",
            "data: " + json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}}) + "\n\n",
        ]
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), \
             patch.object(P, "_open_stream", return_value=FakeResponse(sse)):
            text, usage = P.stream_call("haiku-5.5", "sys", ["hi"], on_event=lambda k, v: events.append((k, v)))
        self.assertEqual(text, "Hello plan!")
        self.assertEqual(usage["input"], 100)
        self.assertEqual(usage["cache_write"], 50)
        self.assertEqual(usage["cache_read"], 200)
        self.assertEqual(usage["output"], 42)
        self.assertEqual(usage["stop"], "end_turn")
        self.assertIn(("phase", "thinking"), events)
        self.assertIn(("phase", "writing"), events)
        self.assertIn(("text", "Hello "), events)

    def test_gemini_sse_stream_accumulates_text_and_usage(self):
        sse = [
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}]}}],
            }) + "\n\n",
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"text": "Plan OK"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 500, "cachedContentTokenCount": 100, "candidatesTokenCount": 30, "thoughtsTokenCount": 20},
            }) + "\n\n",
        ]
        events = []
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(P, "_open_stream", return_value=FakeResponse(sse)):
            text, usage = P.stream_call("gemini-3-flash", "sys", ["hi"], on_event=lambda k, v: events.append((k, v)))
        self.assertEqual(text, "Plan OK")
        self.assertEqual(usage["input"], 400)
        self.assertEqual(usage["cache_read"], 100)
        self.assertEqual(usage["output"], 50)
        self.assertIn(("thinking", "hmm"), events)
        self.assertIn(("text", "Plan OK"), events)

    def test_cancel_stops_stream_without_fallback(self):
        sse = [
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "part1"}}) + "\n\n",
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "part2"}}) + "\n\n",
        ]
        calls = {"n": 0}

        def cancel_after_one():
            calls["n"] += 1
            return calls["n"] > 1

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "GEMINI_API_KEY": "g"}), \
             patch.object(P, "_open_stream", return_value=FakeResponse(sse)):
            with self.assertRaises(P.Cancelled):
                P.stream_ask_with_fallback("haiku-5.5", "sys", ["hi"], cancel_check=cancel_after_one)

    def test_stream_fallback_triggers_on_primary_error(self):
        events = []
        gemini_sse = [
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"text": "Fallback plan"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            }) + "\n\n",
        ]

        def fake_open(url, headers, body, retries=3, cancel_check=None):
            if "anthropic" in url:
                raise RuntimeError("HTTP 503: down")
            return FakeResponse(gemini_sse)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "GEMINI_API_KEY": "g"}), \
             patch.object(P, "_open_stream", side_effect=fake_open):
            text, _, used = P.stream_ask_with_fallback("haiku-5.5", "sys", ["hi"], on_event=lambda k, v: events.append((k, v)))
        self.assertEqual(text, "Fallback plan")
        self.assertEqual(used, "gemini-3-flash")
        self.assertIn(("fallback", "gemini-3-flash"), events)


class TestAppHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkers = P.load_checkers()
        cls.histories = P.load_histories()

    def test_example_label_is_human_readable(self):
        label = app.example_label(self.checkers["cs"], self.histories["cs-02"])
        self.assertIn("Transfer", label)
        self.assertIn("2 of 9", label)
        self.assertNotIn("cs-02", label)

    def test_course_requirement_label_maps_to_plain_names(self):
        chk = self.checkers["cs"]
        self.assertEqual(app.course_requirement_label(chk, "ECS 150", None), "Required upper division ECS courses")
        self.assertEqual(app.course_requirement_label(chk, "ECS 171", None), "Computer Science Electives")
        self.assertEqual(app.course_requirement_label(chk, "UWP 101", None), "Upper Division Composition Requirement")

    def test_humanize_refs_replaces_req_and_pol_codes_and_strips_json(self):
        chk = self.checkers["cs"]
        raw = 'Take ECS 150 for [REQ-5] under [POL-6, POL-7].\n```json\n{"Winter 2027": ["ECS 150"]}\n```'
        out = app.humanize_refs(raw, chk)
        self.assertNotIn("[REQ-5]", out)
        self.assertNotIn("[POL-6", out)
        self.assertNotIn("```json", out)
        self.assertIn("Required upper division ECS courses", out)
        self.assertIn("Full-time course load", out)

    def test_quarter_cards_and_advisor_export_pass_and_fail_states(self):
        chk = self.checkers["cs"]
        hist = {
            "id": "you", "major": "cs", "track": None, "entered": "Fall 2025",
            "units_completed": 60, "notes": ["<script>alert(1)</script>"], "equivalents": {},
            "terms": [
                {"term": "AP/IB/transfer credit", "courses": ["MAT 021A", "MAT 021B"]},
                {"term": "Fall 2025", "courses": ["ECS 036A", "MAT 021C", "UWP 001"]},
                {"term": "Winter 2026", "courses": ["ECS 036B", "ECS 020", "MAT 022A"]},
                {"term": "Fall 2026", "status": "in progress", "courses": ["ECS 036C", "ECS 050", "MAT 022AL", "STA 032"]},
            ],
        }
        plan = {"Winter 2027": ["ECS 122A", "ECS 154A", "ECS 171"]}
        report = chk.check_plan(hist, plan, ge_slots={"Winter 2027": 1})
        cards = app.build_plan_cards_data(chk, hist, plan, {"Winter 2027": (3, 1)}, StubOffering(), report)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["ge_slots"], 1)
        self.assertEqual(cards[0]["total_units"], 16.0)
        html = app.render_quarter_cards_html(cards)
        self.assertIn("ECS 171", html)
        self.assertIn("Computer Science Electives", html)
        self.assertIn("GE course (your choice)", html)
        verdict = app.render_verdict_html(report, "3 High")
        self.assertIn("Verified against 2026-27 catalog rules", verdict)
        export = app.build_advisor_export(app.MAJORS["cs"], hist, cards, report, "3 High")
        self.assertIn("not an official degree audit", export)
        self.assertIn("PASS", export)
        self.assertIn("ECS 171", export)

        bad_plan = {"Winter 2027": ["ECS 150"]}
        bad_report = chk.check_plan(hist, bad_plan)
        bad_verdict = app.render_verdict_html(bad_report, "1 High")
        self.assertIn("dp-verdict--fail", bad_verdict)
        self.assertIn("dp-check-pill--bad", bad_verdict)

    def test_clash_check_verdict_quarter_card_and_export(self):
        chk = self.checkers["cs"]
        hist = {
            "id": "you", "major": "cs", "track": None, "entered": "Fall 2025",
            "units_completed": 60, "notes": [], "equivalents": {},
            "terms": [
                {"term": "AP/IB/transfer credit", "courses": ["MAT 021A", "MAT 021B"]},
                {"term": "Fall 2025", "courses": ["ECS 036A", "MAT 021C", "UWP 001"]},
                {"term": "Winter 2026", "courses": ["ECS 036B", "ECS 020", "MAT 022A"]},
                {"term": "Fall 2026", "status": "in progress", "courses": ["ECS 036C", "ECS 050", "MAT 022AL", "STA 032"]},
            ],
        }
        plan = {"Winter 2027": ["ECS 122A", "ECS 154A"]}
        report = chk.check_plan(hist, plan)

        clean_times = {"Winter 2027": {
            "ECS 122A": {"A01": [{"days": "MWF", "start": 600, "end": 650}]},
            "ECS 154A": {"A01": [{"days": "MWF", "start": 660, "end": 710}]},
        }}
        clean_info = app.evaluate_clashes(plan, clean_times)
        self.assertEqual(clean_info["clashes"], [])
        self.assertEqual(clean_info["checked_courses"], 2)
        clean_verdict = app.render_verdict_html(report, "2 High", clean_info)
        self.assertIn("No time clashes", clean_verdict)
        self.assertIn("dp-verdict--pass", clean_verdict)

        clash_times = {"Winter 2027": {
            "ECS 122A": {"A01": [{"days": "MWF", "start": 600, "end": 650}]},
            "ECS 154A": {"A01": [{"days": "MWF", "start": 600, "end": 650}]},
        }}
        clash_info = app.evaluate_clashes(plan, clash_times)
        self.assertEqual(len(clash_info["clashes"]), 1)
        clash_verdict = app.render_verdict_html(report, "2 High", clash_info)
        self.assertIn("dp-verdict--fail", clash_verdict)
        self.assertIn("time clash", clash_verdict.lower())
        cards = app.build_plan_cards_data(chk, hist, plan, None, StubOffering(), report, clash_info)
        html = app.render_quarter_cards_html(cards)
        self.assertIn("dp-qcard-cap--err", html)
        export = app.build_advisor_export(app.MAJORS["cs"], hist, cards, report, "2 High", clash_info, "Plan B · Alt electives")
        self.assertIn("Plan B · Alt electives", export)
        self.assertIn("TIME CLASHES FOUND", export)

        unchecked_info = app.evaluate_clashes({"Fall 2027": ["ECS 122A"]}, clean_times)
        self.assertEqual(unchecked_info["checked_courses"], 0)
        unchecked_verdict = app.render_verdict_html(report, "1 High", unchecked_info)
        self.assertNotIn("No time clashes", unchecked_verdict)
        self.assertIn("Class times not checked", unchecked_verdict)

    def test_quarter_with_ge_slot_over_cap_fails_verdict_and_card(self):
        chk = self.checkers["cs"]
        hist = {"track": None, "equivalents": {}, "terms": [{"term": "Fall 2026", "courses": []}]}
        plan = {"Winter 2027": ["MAT 021A", "ECS 020", "ECS 036A", "COM 002"]}
        mix = {"Winter 2027": (4, 1)}
        report = chk.check_plan(hist, plan, ge_slots={"Winter 2027": 1})
        cards = app.build_plan_cards_data(chk, hist, plan, mix, StubOffering(), report)
        self.assertEqual(cards[0]["total_units"], 20.0)
        self.assertEqual(cards[0]["cap_note"], "Over the 19-unit registration cap")
        verdict = app.render_verdict_html(report, "4 High")
        self.assertIn("dp-verdict--fail", verdict)
        self.assertIn('dp-check-pill--bad">Within 19-unit cap', verdict)

    def test_duplicate_course_units_agree_between_card_and_checker(self):
        chk = self.checkers["cs"]
        hist = {"track": None, "equivalents": {}, "terms": [{"term": "Fall 2026", "courses": []}]}
        plan = {"Winter 2027": ["MAT 021A", "ECS 020", "ECS 036A", "COM 002", "ECS 020"]}
        report = chk.check_plan(hist, plan)
        cards = app.build_plan_cards_data(chk, hist, plan, None, StubOffering(), report)
        self.assertEqual(cards[0]["total_units"], report.term_units["Winter 2027"])
        self.assertNotEqual(cards[0]["cap_note"], "Over the 19-unit registration cap")

    def test_cards_are_in_calendar_order(self):
        chk = self.checkers["cs"]
        hist = {"track": None, "equivalents": {}, "terms": [{"term": "Fall 2026", "courses": ["ECS 020", "ECS 036C"]}]}
        plan = {"Spring 2027": ["ECS 050"], "Winter 2027": ["ECS 140A"]}
        report = chk.check_plan(hist, plan)
        cards = app.build_plan_cards_data(chk, hist, plan, None, StubOffering(), report)
        self.assertEqual([q["term"] for q in cards], ["Winter 2027", "Spring 2027"])
        flags = [f for row in cards[0]["rows"] for f in row["flags"]]
        self.assertIn(("err", "Prerequisites not met"), flags)

    def test_missing_requested_quarter_fails_verdict(self):
        chk = self.checkers["cs"]
        hist = {"track": None, "equivalents": {}, "terms": [{"term": "Fall 2026", "courses": []}]}
        report = chk.check_plan(hist, {"Winter 2027": ["ECS 020"]}, terms=["Winter 2027", "Spring 2027"])
        verdict = app.render_verdict_html(report, "1 High")
        self.assertIn("dp-verdict--fail", verdict)
        self.assertIn("Spring 2027: quarter missing from plan", verdict)

    def test_candidate_time_codes_scopes_to_ranked_chosen_and_missing_required(self):
        chk = self.checkers["cs"]
        hist = self.histories["cs-01"]
        codes = app.candidate_time_codes(chk, hist, [{"code": "ECS 171"}], ["ECS 170"])
        self.assertIn("ECS 171", codes)
        self.assertIn("ECS 170", codes)
        # Missing required upper-div course not yet taken is included even if not in ranked
        self.assertIn("ECS 150", codes)
        # Already-taken course is excluded
        self.assertNotIn("ECS 036A", codes)

    def test_merge_alternative_results_deduplicates_and_tracks_errors(self):
        plan_a_reply = '```json\n{"Winter 2027": ["ECS 122A", "ECS 171"]}\n```'
        same_reply = '```json\n{"Winter 2027": ["ECS 171", "ECS 122A"]}\n```'
        diff_reply = '```json\n{"Winter 2027": ["ECS 122A", "ECS 170"]}\n```'
        existing = {"Plan A": {"label": "Plan A · Best fit", "reply": plan_a_reply, "usage": {}, "model": "haiku-5.5", "error": None}}
        alt = {
            "Plan B": {"reply": same_reply, "usage": {}, "used_model": "haiku-5.5", "error": None},
            "Plan C": {"reply": diff_reply, "usage": {}, "used_model": "haiku-5.5", "error": None},
        }
        merged, errors, skipped = app.merge_alternative_results(existing, alt, 2)
        self.assertEqual(list(merged.keys()), ["Plan A", "Plan C"])
        self.assertEqual(skipped, 1)
        self.assertEqual(errors, [])

        alt_err = {"Plan B": {"reply": None, "usage": None, "used_model": "haiku-5.5", "error": "HTTP 503"}}
        merged2, errors2, skipped2 = app.merge_alternative_results(existing, alt_err, 1)
        self.assertEqual(list(merged2.keys()), ["Plan A"])
        self.assertEqual(skipped2, 0)
        self.assertEqual(len(errors2), 1)

    def test_run_alt_jobs_streams_without_gemini_fallback(self):
        seen_fallbacks = []

        def fake_stream(model, system, turns, on_event=None, cancel_check=None, fallback=P.FALLBACK):
            seen_fallbacks.append(fallback)
            if on_event:
                on_event("text", "plan text")
            return '```json\n{"Winter 2027": ["ECS 122A"]}\n```', {"seconds": 1.0}, model

        alt_job = {
            "model": "haiku-5.5", "cancelled": False, "done": False,
            "variants": {
                "Plan B": {"phase": "connecting", "text_chars": 0, "thinking_chars": 0, "reply": None, "usage": None, "used_model": "haiku-5.5", "error": None, "done": False},
                "Plan C": {"phase": "connecting", "text_chars": 0, "thinking_chars": 0, "reply": None, "usage": None, "used_model": "haiku-5.5", "error": None, "done": False},
            },
        }
        with patch.object(P, "stream_ask_with_fallback", side_effect=fake_stream):
            app.run_alt_jobs(alt_job, "sys", {"Plan B": "pB", "Plan C": "pC"})

        self.assertTrue(alt_job["done"])
        self.assertEqual(seen_fallbacks, [None, None])
        self.assertEqual(alt_job["variants"]["Plan B"]["phase"], "done")
        self.assertEqual(alt_job["variants"]["Plan C"]["phase"], "done")


if __name__ == "__main__":
    unittest.main()
