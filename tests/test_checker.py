import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from checker import Checker, prereq_met

ECS_192 = "Completion of a minimum of 84 units; project approval prior to period of internship."
FAP_192C = "Consent of instructor; enrollment at the UC Davis campus; upper division standing."
UWP_001 = "Completion of Entry Level Writing Requirement (ELWR)."
AAS_100 = "Upper division standing or consent of instructor."
AAS_101 = "AAS 010; or consent of instructor."
NPB_143 = "NPB 100 C- or better; or NPB 110B C- or better; or consent of instructor."
ECS_036C = "(ECS 040 C- or better or ECS 036B C- or better); ECS 020 C- or better."
PHY_009C = "PHY 009A C- or better or PHY 009HA C- or better; PHY 009B C- or better; MAT 021D C- or better."
ECS_140A = "ECS 050; ECS 020; (ECS 034 or 036C); ECS 150 recommended."
ECS_171 = ("(ECS 032B or ECS 036C); (STA 032 or STA 035B or STA 100 or STA 131A or MAT 135A "
           "or EEC 161 or ECS 132); (MAT 022A or MAT 027A or MAT 067).")
BIM_144 = "PHY 009B; (MAT 022B or MAT 027B or BIS 027B); or consent of instructor; BIM 108 or equivalent helpful."
EXB_106L = ("BIS 002A; EXB 106 (can be concurrent) or CHA 101 (can be concurrent); "
            "must have completed EXB 106 or CHA 101 or required concurrently.")
MAT_128A = "MAT 021C; (ECS 032A or ECS 032AV or ENG 006); programming in languages such as MATLAB or Python will be used."
ART_102A = ("Three courses from ART 101, ART 101A, ART 101B, ART 101C, ART 101D, "
            "or ART 101E or consent of instructor.")
HDE_130 = "(HDE 100A, HDE 100B or HDE 100BV) or (PSC 140 or PSC 140Y or PSC 140V); consent of instructor."
STA_142A = ("STA 141A C- or better; (STA 130A C- or better or STA 131A C- or better or MAT 135A C- or better); "
            "(MAT 022A C- or better or MAT 027A C- or better or MAT 067 C- or better); "
            "STA 131A or MAT 135A preferred; MAT 167 recommended.")
AVS_092 = "Consent of instructor. Sophomore standing preferred."
UWP_001A = ("Has not yet completed the Entry Level Writing Requirement (ELWR) required and concurrent enrollment in "
            "(UWP 001 (can be concurrent) or UWP 001V (can be concurrent) or UWP 001Y (can be concurrent));")
CHE_003A = ("High school chemistry and physics strongly recommended; satisfactory score on the Chemistry and "
            "Mathematics Placement Examinations or satisfactory completion of the ALEKS Summer Chemistry Prep Course; "
            "satisfactory grade in WKL 041C ('P' or 'C' or better) will suffice in lieu of satisfactory Chemistry "
            "Placement Examination score.")
MMG_190C = ("MIC 199 (required concurrently) or MMG 199 (required concurrently); "
            "and consent of instructor; upper division standing.")
ECH_161C = "(ECH 158BN (can be concurrent), ECH 161AN, ECH 161BN (can be concurrent )) or DEB 263 (can be concurrent)."


def _history(*codes):
    return {
        "track": None,
        "equivalents": {},
        "terms": [{"term": "Fall 2024", "courses": list(codes)}],
    }


class TestPrereqMetCatalog(unittest.TestCase):
    def test_ecs_192_units_is_not_a_course(self):
        self.assertIsNone(prereq_met(ECS_192, set()))
        self.assertIsNone(prereq_met(ECS_192, {"ECS 192"}))

    def test_fap_192c_non_course_conditions(self):
        self.assertIsNone(prereq_met(FAP_192C, set()))

    def test_uwp_001_elwr(self):
        self.assertIsNone(prereq_met(UWP_001, set()))

    def test_aas_100_standing_or_consent(self):
        self.assertIsNone(prereq_met(AAS_100, set()))

    def test_aas_101_consent_is_not_an_alternative(self):
        self.assertIs(prereq_met(AAS_101, set()), False)
        self.assertIs(prereq_met(AAS_101, {"AAS 010"}), True)

    def test_npb_143_or_across_semicolons(self):
        self.assertIs(prereq_met(NPB_143, set()), False)
        self.assertIs(prereq_met(NPB_143, {"NPB 110B"}), True)
        self.assertIs(prereq_met(NPB_143, {"NPB 100"}), True)

    def test_ecs_036c_grouped_and(self):
        self.assertIs(prereq_met(ECS_036C, {"ECS 036B", "ECS 020"}), True)
        self.assertIs(prereq_met(ECS_036C, {"ECS 036B"}), False)
        self.assertIs(prereq_met(ECS_036C, {"ECS 040", "ECS 020"}), True)

    def test_phy_009c_all_clauses_required(self):
        self.assertIs(prereq_met(PHY_009C, {"PHY 009HA", "PHY 009B"}), False)
        self.assertIs(prereq_met(PHY_009C, {"PHY 009HA", "PHY 009B", "MAT 021D"}), True)

    def test_ecs_140a_drops_recommended(self):
        self.assertIs(prereq_met(ECS_140A, {"ECS 050", "ECS 020", "ECS 036C"}), True)
        self.assertIs(prereq_met(ECS_140A, {"ECS 050", "ECS 020"}), False)

    def test_sta_142a_drops_preferred(self):
        self.assertIs(prereq_met(STA_142A, {"STA 141A", "STA 130A", "MAT 022A"}), True)
        self.assertIs(prereq_met(STA_142A, {"STA 130A", "MAT 022A"}), False)

    def test_avs_092_preferred_keeps_rest_of_clause(self):
        self.assertIsNone(prereq_met(AVS_092, set()))

    def test_ecs_171_three_groups(self):
        self.assertIs(prereq_met(ECS_171, {"ECS 036C", "STA 131A", "MAT 022A"}), True)
        self.assertIs(prereq_met(ECS_171, {"ECS 036C", "MAT 022A"}), False)

    def test_bim_144_drops_consent_and_helpful(self):
        self.assertIs(prereq_met(BIM_144, {"PHY 009B", "MAT 022B"}), True)
        self.assertIs(prereq_met(BIM_144, set()), False)

    def test_exb_106l_concurrent(self):
        self.assertIs(prereq_met(EXB_106L, {"BIS 002A"}, concurrent=["EXB 106"]), True)
        self.assertIs(prereq_met(EXB_106L, {"BIS 002A"}), False)

    def test_mat_128a_programming_clause(self):
        self.assertIs(prereq_met(MAT_128A, {"MAT 021C"}), False)

    def test_art_102a_course_count_is_checked_by_hand(self):
        self.assertIsNone(prereq_met(ART_102A, {"ART 101E"}))
        self.assertIsNone(prereq_met(ART_102A, {"ART 101", "ART 101A", "ART 101B"}))

    def test_hde_130_comma_takes_following_or(self):
        self.assertIs(prereq_met(HDE_130, set()), False)
        self.assertIsNone(prereq_met(HDE_130, {"HDE 100BV"}))
        self.assertIsNone(prereq_met(HDE_130, {"HDE 100A"}))

    def test_uwp_001a_ignores_empty_prose_parens(self):
        self.assertIs(prereq_met(UWP_001A, set()), False)
        self.assertIs(prereq_met(UWP_001A, set(), concurrent=["UWP 001"]), True)

    def test_che_003a_ignores_empty_grade_parens(self):
        self.assertIsNone(prereq_met(CHE_003A, {"WKL 041C"}))

    def test_mmg_190c_preserves_or_after_stripped_parens(self):
        self.assertIs(prereq_met(MMG_190C, set()), False)
        self.assertIsNone(prereq_met(MMG_190C, {"MIC 199"}))

    def test_ech_161c_ignores_spaced_concurrent_parens(self):
        self.assertIs(prereq_met(ECH_161C, {"ECH 158BN", "ECH 161AN", "ECH 161BN"}), True)


class TestPrereqMetEdges(unittest.TestCase):
    def test_empty_string_is_met(self):
        self.assertIs(prereq_met("", set()), True)

    def test_nested_empty_parens_ignored(self):
        self.assertIs(prereq_met("((note)) ECS 020", {"ECS 020"}), True)
        self.assertIs(prereq_met("((note)) ECS 020", set()), False)

    def test_malicious_string_does_not_execute_and_is_not_true(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = prereq_met("__import__('os').system('echo hi')", set())
        self.assertIsNot(result, True)
        self.assertEqual(buf.getvalue(), "")


class TestCheckPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chk = Checker.load(
            ROOT / "data/ucd_cs_bs_2026-27.json",
            ROOT / "data/ucd_course_index_2026-27.json",
        )

    def test_invented_course_not_in_catalog(self):
        report = self.chk.check_plan(_history(), {"Fall 2026": ["ECS 158B"]})
        self.assertIn(("Fall 2026", "ECS 158B", "not in catalog"), report.problems)

    def test_already_taken_is_reported(self):
        report = self.chk.check_plan(
            _history("MAT 021A", "ECS 020"),
            {"Fall 2026": ["ECS 020"]},
        )
        self.assertIn(("Fall 2026", "ECS 020", "already taken"), report.problems)

    def test_repeatable_course_is_not_already_taken(self):
        chk = Checker.load(ROOT / "data/ucd_npb_bs_2026-27.json", ROOT / "data/ucd_course_index_2026-27.json")
        report = chk.check_plan(_history("FAP 192C"), {"Winter 2024": ["FAP 192C"]})
        self.assertNotIn(("Winter 2024", "FAP 192C", "already taken"), report.problems)

    def test_same_quarter_duplicate_is_reported_and_not_double_counted(self):
        hist = {**_history(), "units_completed": 100.0}
        report = self.chk.check_plan(hist, {"Winter 2027": ["ECS 020", "ECS 20"]})
        self.assertIn(("Winter 2027", "ECS 020", "already taken"), report.problems)
        self.assertEqual(report.total_units, 104.0)

    def test_same_quarter_duplicate_does_not_trip_unit_cap(self):
        report = self.chk.check_plan(
            _history(),
            {"Winter 2027": ["MAT 021A", "ECS 020", "ECS 036A", "COM 002", "ECS 20"]},
        )
        self.assertIn(("Winter 2027", "ECS 020", "already taken"), report.problems)
        self.assertNotIn(("Winter 2027", None, "over unit cap"), report.problems)

    def test_same_quarter_repeatable_course_allowed_twice(self):
        chk = Checker.load(ROOT / "data/ucd_npb_bs_2026-27.json", ROOT / "data/ucd_course_index_2026-27.json")
        hist = {**_history(), "units_completed": 100.0}
        report = chk.check_plan(hist, {"Winter 2027": ["FAP 192C", "FAP 192C"]})
        self.assertNotIn(("Winter 2027", "FAP 192C", "already taken"), report.problems)
        self.assertEqual(report.total_units, 100.0 + 2 * chk.units_of("FAP 192C"))

    def test_mat_128a_prerequisites_not_met(self):
        report = self.chk.check_plan(
            _history("MAT 021C"),
            {"Fall 2026": ["MAT 128A"]},
        )
        self.assertIn(("Fall 2026", "MAT 128A", "prerequisites not met"), report.problems)

    def test_quarters_are_checked_in_calendar_order(self):
        report = self.chk.check_plan(
            _history("ECS 020", "ECS 036C"),
            {"Spring 2027": ["ECS 050"], "Winter 2027": ["ECS 140A"]},
        )
        self.assertIn(("Winter 2027", "ECS 140A", "prerequisites not met"), report.problems)

    def test_code_without_a_space_is_not_in_catalog(self):
        report = self.chk.check_plan(_history("Calculus", "ECS36A."), {"Winter 2027": ["TBD"]})
        self.assertIn(("Winter 2027", "TBD", "not in catalog"), report.problems)

    def test_missing_and_unrequested_quarters_are_problems(self):
        report = self.chk.check_plan(
            _history(),
            {"Winter 2027": ["ECS 020"], "Spring 2028": ["ECS 036A"]},
            terms=["Winter 2027", "Spring 2027"],
        )
        self.assertIn(("Spring 2027", None, "quarter missing from plan"), report.problems)
        self.assertIn(("Spring 2028", None, "quarter not requested"), report.problems)

    def test_ge_slots_count_toward_unit_cap(self):
        plan = {"Winter 2027": ["MAT 021A", "ECS 020", "ECS 036A", "COM 002"]}
        self.assertNotIn(("Winter 2027", None, "over unit cap"), self.chk.check_plan(_history(), plan).problems)
        report = self.chk.check_plan(_history(), plan, ge_slots={"Winter 2027": 1})
        self.assertIn(("Winter 2027", None, "over unit cap"), report.problems)
        self.assertEqual(report.term_units["Winter 2027"], 20.0)


def _offering_checker(offered):
    course = {"code": "ECS 164", "title": "Human-Computer Interaction", "units": "4"}
    if offered is not None:
        course["offered"] = offered
    return Checker({"courses": [course], "degree_requirements": {"requirements": []}})


WINTERS_ONLY = ["Winter 2023", "Winter 2024", "Winter 2025", "Winter 2026"]


class TestOfferingWarnings(unittest.TestCase):
    def test_season_missing_from_recent_offerings_is_warned(self):
        report = _offering_checker(WINTERS_ONLY).check_plan(_history(), {"Spring 2027": ["ECS 164"]})
        self.assertIn(("Spring 2027", "ECS 164", "not offered in Spring recently"), report.warnings)
        self.assertEqual(report.problems, [])

    def test_recently_offered_season_is_not_warned(self):
        report = _offering_checker(WINTERS_ONLY).check_plan(_history(), {"Winter 2027": ["ECS 164"]})
        self.assertEqual(report.warnings, [])

    def test_too_few_offerings_to_judge(self):
        report = _offering_checker(["Winter 2025", "Winter 2026"]).check_plan(_history(), {"Spring 2027": ["ECS 164"]})
        self.assertEqual(report.warnings, [])

    def test_summer_sessions_are_not_judged(self):
        report = _offering_checker(WINTERS_ONLY).check_plan(_history(), {"Summer Session 1 2027": ["ECS 164"]})
        self.assertEqual(report.warnings, [])

    def test_no_offering_data_is_not_warned(self):
        report = _offering_checker(None).check_plan(_history(), {"Spring 2027": ["ECS 164"]})
        self.assertEqual(report.warnings, [])


DS_TRACK = "Data Science B.S."
STA_TRACK = "Statistics B.S. (Statistical Data Science track)"
DS_COMPLETE = {"MAT 021A", "MAT 021B", "MAT 021C", "MAT 022A", "ECS 017", "ECS 032A", "ECS 032B", "STA 035A",
               "STA 035B", "STA 035C", "STS 101", "STA 108", "STA 141A", "STA 131A", "ECS 116", "ECS 117", "ECS 119",
               "STA 142A", "MAT 167", "MAT 168", "STA 104", "STA 137", "STA 141B", "UWP 001", "UWP 102B"}
STA_COMPLETE = {"MAT 021A", "MAT 021B", "MAT 021C", "MAT 021D", "MAT 022A", "ECS 032A", "STA 032", "STA 106",
                "STA 108", "STA 131A", "STA 131B", "STA 135", "STA 141A", "STA 141B", "STA 141C", "STA 160",
                "STA 142A", "MAT 167", "STA 137", "STA 142B", "UWP 001", "UWP 102B"}


class TestDataScienceAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chk = Checker.load(ROOT / "data/ucd_ds_bs_2026-27.json", ROOT / "data/ucd_course_index_2026-27.json")

    def missing(self, done, track):
        return {r.id for r in self.chk.audit(done, track) if not r.satisfied}

    def test_complete_data_science_record(self):
        self.assertEqual(self.missing(DS_COMPLETE, DS_TRACK), set())

    def test_complete_statistics_record(self):
        self.assertEqual(self.missing(STA_COMPLETE, STA_TRACK), set())

    def test_domain_emphasis_must_be_one_discipline(self):
        done = DS_COMPLETE - {"STA 137", "STA 141B"} | {"MAT 128A", "ECS 170"}
        self.assertEqual(self.missing(done, DS_TRACK), {"REQ-11"})

    def test_core_course_does_not_count_toward_domain_emphasis(self):
        done = DS_COMPLETE - {"STA 104", "STA 137", "STA 141B"} | {"MAT 128A", "MAT 135B"}
        self.assertEqual(self.missing(done, DS_TRACK), {"REQ-11"})

    def test_machine_learning_course_is_not_also_an_advanced_elective(self):
        self.assertEqual(self.missing(STA_COMPLETE - {"STA 142B"}, STA_TRACK), {"REQ-12"})

    def test_other_tracks_requirements_are_left_out(self):
        def listed(track):
            return {r.id for r in self.chk.audit(set(), track)}
        self.assertTrue({"REQ-2", "REQ-12"}.isdisjoint(listed(DS_TRACK)))
        self.assertTrue({"REQ-6", "REQ-8", "REQ-11"}.isdisjoint(listed(STA_TRACK)))
        self.assertIn("REQ-11", listed(DS_TRACK))


if __name__ == "__main__":
    unittest.main()
