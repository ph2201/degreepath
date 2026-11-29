"""Tests for ml/feature_matrix.py: the CSV export and the figure."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.feature_matrix import build_queries, draw, pick_query, sample_rows, write_csv  # noqa: E402
from ml.ranker import FEATURES  # noqa: E402


class TestFeatureMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries = build_queries()
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_csv_has_one_row_per_candidate_and_binary_label(self):
        path = Path(self.tmp.name) / "m.csv"
        write_csv(self.queries, path)
        with open(path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["student", "cut", "course", *FEATURES, "took_it"])
        self.assertEqual(len(rows) - 1, sum(len(q["y"]) for q in self.queries))
        self.assertEqual({r[-1] for r in rows[1:]}, {"0", "1"})

    def test_sample_puts_taken_courses_first(self):
        q = pick_query(self.queries, "cs-03", None)
        idx = sample_rows(q, 10)
        self.assertEqual(len(idx), min(10, len(q["y"])))
        labels = [int(q["y"][i]) for i in idx]
        self.assertEqual(labels, sorted(labels, reverse=True))
        self.assertGreaterEqual(sum(labels), 3)

    def test_unknown_student_exits(self):
        with self.assertRaises(SystemExit):
            pick_query(self.queries, "nobody-01", None)

    def test_draw_writes_png(self):
        q = pick_query(self.queries, "cs-03", None)
        path = Path(self.tmp.name) / "m.png"
        draw(self.queries, q, sample_rows(q, 8), path, show=False)
        self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
