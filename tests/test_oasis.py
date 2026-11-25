"""Tests for the OASIS paste parser (oasis.py)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oasis import parse_oasis  # noqa: E402

PASTE = """Student, Example
Junior (96.00 units completed)
TOTAL UNITS COMPLETED: 96.00 (112.00 projected)
Term\tCourse\tUnits\tGrade\tGE
Fall Quarter 2024
202410\t(MAT 021A) - APMB - ADV PLAC Math: Calculus-BC (score: 5)\t4.00\tP
202410\tECS 036A - Programming\t4.00\tA\tGE3 (SE)
202410\tMAT 21B - Calculus\t4.00\tB+\tGE3 (QL,SE)
Winter Quarter 2025 (Term GPA: 3.500)
202501\tECS 036B - Object-Oriented Program\t4.00\tA-\tGE3 (SE)
202501\tAST 025 - Intro to Modern Astrophy\t0.00\tW03
202501\tCHE 002A - General Chemistry\t5.00\tF
Spring Quarter 2025
202503\t(ECS TR1) - FOST 3201 - App Development at Univ Minnesota\t4.50\tA
202503\tCHE 002A - General Chemistry\t5.00\tB
Summer Session I 2025
202505\tSTA 013 - Elementary Statistics\t4.00\tA
Summer Session II 2025
202507\tMAT 022A - Linear Algebra\t3.00\tA
Fall Quarter 2025
202510\tECS 036C - Data Structures\t4.00\tIn Progress\tGE3 (SE)
202510\tECS 020 - Discrete Math for CS\t4.00\tIn Progress
"""


class TestOasis(unittest.TestCase):
    def setUp(self):
        self.record, self.units = parse_oasis(PASTE)
        self.lines = self.record.splitlines()

    def test_credit_first_then_quarters_in_order(self):
        self.assertEqual(self.lines, [
            "AP/IB/transfer credit: MAT 021A",
            "Fall 2024: ECS 036A, MAT 021B",
            "Winter 2025: ECS 036B",
            "Spring 2025: CHE 002A",
            "Summer 2025: STA 013, MAT 022A",
            "Fall 2025 (in progress): ECS 036C, ECS 020",
        ])

    def test_units_completed(self):
        self.assertEqual(self.units, 96.0)

    def test_drops_withdrawals_fails_transfer_placeholders_and_names(self):
        self.assertNotIn("AST 025", self.record)
        self.assertNotIn("TR1", self.record)
        self.assertNotIn("Example", self.record)
        self.assertNotIn("CHE 002A", self.lines[2])

    def test_no_rows(self):
        self.assertEqual(parse_oasis("nothing to see"), ("", None))


if __name__ == "__main__":
    unittest.main()
