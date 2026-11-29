import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from class_times import _compact, _options, find_clashes, load_times, parse_paste, render_times

PASTE = """\
11:00 - 1:50 PM, TR\tECS 289
001
12:10 - 1:00 PM, F\tECS 150
001
11:00 - 11:50 AM, MWF\tECS 150
001
TBA\tECS 299
001
"""


def meeting(days, start, end):
    return {"days": days, "start": start, "end": end}


LECTURE_10 = meeting("MWF", 600, 650)
LECTURE_11 = meeting("MWF", 660, 710)
TIMES = {"Winter 2027": {
    "ECS 150": {"001": [LECTURE_10]},
    "ECS 140A": {"001": [LECTURE_10]},
    "STA 032": {"A01": [LECTURE_10], "A02": [LECTURE_11]},
    "ECS 299": {"001": []},
}}


class TestParsePaste(unittest.TestCase):
    def test_start_takes_the_end_times_half_of_the_day(self):
        self.assertEqual(parse_paste(PASTE)["ECS 289"]["001"], [meeting("TR", 660, 830)])

    def test_section_collects_all_its_meetings(self):
        self.assertEqual(parse_paste(PASTE)["ECS 150"]["001"], [meeting("F", 730, 780), meeting("MWF", 660, 710)])

    def test_tba_section_has_no_meetings(self):
        self.assertEqual(parse_paste(PASTE)["ECS 299"], {"001": []})


class TestFindClashes(unittest.TestCase):
    def test_courses_overlapping_in_every_section_clash(self):
        result = find_clashes({"Winter 2027": ["ECS 150", "ECS 140A"]}, TIMES)
        self.assertEqual(len(result["clashes"]), 1)
        self.assertIn("ECS 150", result["clashes"][0])
        self.assertIn("ECS 140A", result["clashes"][0])

    def test_another_section_avoids_the_clash(self):
        self.assertEqual(find_clashes({"Winter 2027": ["ECS 150", "STA 032"]}, TIMES)["clashes"], [])

    def test_untimed_courses_and_quarters_are_reported_unchecked(self):
        result = find_clashes({"Winter 2027": ["ECS 150", "ECS 299"], "Fall 2027": ["ECS 150"]}, TIMES)
        self.assertEqual(result["clashes"], [])
        self.assertEqual(len(result["unchecked"]), 2)


class TestCompactAndRender(unittest.TestCase):
    def test_options_deduplicates_reversed_meeting_order(self):
        disc = meeting("T", 900, 950)
        sections = {"A01": [LECTURE_10, disc], "A02": [disc, LECTURE_10]}
        self.assertEqual(_options(sections), [[LECTURE_10, disc]])

    def test_compact_single_lecture_factors_shared_meeting(self):
        d1, d2 = meeting("F", 730, 780), meeting("F", 790, 840)
        text = _compact({"A01": [d2, LECTURE_11], "A02": [LECTURE_11, d1]})
        self.assertEqual(text, "MWF 11:00 AM-11:50 AM, plus one of: F 12:10 PM-1:00 PM | F 1:10 PM-2:00 PM")

    def test_compact_keeps_discussion_free_section(self):
        d1 = meeting("F", 790, 840)
        text = _compact({"001": [LECTURE_10], "002": [LECTURE_10, d1]})
        self.assertEqual(text, "MWF 10:00 AM-10:50 AM, plus one of: no extra meeting | F 1:10 PM-2:00 PM")

    def test_compact_multi_lecture_keeps_every_lecture_on_real_data(self):
        times = load_times()
        mat21b = render_times(["MAT 021B"], ["Winter 2027"], times)
        for lec in ("MWF 9:00 AM-9:50 AM", "MWF 1:10 PM-2:00 PM", "MWF 3:10 PM-4:00 PM", "MWF 5:10 PM-6:00 PM"):
            self.assertIn(lec, mat21b)
        self.assertNotIn("more", mat21b)
        mat21c = render_times(["MAT 021C"], ["Spring 2027"], times)
        self.assertIn("MWF 12:10 PM-1:00 PM", mat21c)
        self.assertIn('"one of:"', mat21b)


class TestTimesFile(unittest.TestCase):
    def test_built_file_has_both_quarters(self):
        times = load_times()
        self.assertEqual(set(times), {"Winter 2027", "Spring 2027"})
        self.assertIn("MWF 11:00 AM-11:50 AM", render_times(["ECS 150"], ["Winter 2027"], times))


if __name__ == "__main__":
    unittest.main()
