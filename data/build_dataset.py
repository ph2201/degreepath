"""Build the UC Davis major datasets (2026-27 General Catalog) used by DegreePath.

Course data is scraped from catalog.ucdavis.edu; degree requirements and policies are
transcribed from the catalog pages listed in each major's sources. Each course's recent
offering history (`offered`) comes from Cattlelog's course API.
Run: python3 build_dataset.py [cs] [npb] [ds] [index]   (no arguments builds everything)

Each requirement has a human-readable `rule` and a machine-readable `check` that
checker.py evaluates. A check is one of:
  "ECS 150"                          the course itself
  {"all": [check, ...]}              every part
  {"any": [check, ...]}              at least one part
  {"choose": n, "of": [check, ...]}  at least n parts
  {"pick": n, "from": [pattern, ...], "exclude": [...], "min": [{"n", "from", "label"}]}
                                     n distinct courses matching the patterns ("MAT 100-189" is a range),
                                     none already used by another requirement
  {"pick_sets": [{"n", "from"}, ...], "min": [...]}   several picks that share one `min` constraint
  {"by_track": {"Track name": check, ...}}            depends on the student's track; null means the
                                                      requirement doesn't apply to that track
"""
import html
import json
import os
import re
import subprocess
import sys
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
BASE = "https://catalog.ucdavis.edu"
COURSES_URL = f"{BASE}/courses-subject-code/<subject>/"
CATTLELOG_URL = "https://api.daviscattlelog.com/api/courses"
SEASON_ORDER = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}

UNIVERSITY_SOURCES = {
    "units": f"{BASE}/undergraduate-education/university-degree-requirements/unit-requirements-limitations/",
    "residence": f"{BASE}/undergraduate-education/university-degree-requirements/senior-residence-requirements/",
    "course_load": f"{BASE}/academic-information-policies-regulations/registration-course-load/",
    "pass_times": f"{BASE}/academic-information-policies-regulations/registration-course-load/registration-pass-times/",
}

POL_UNITS = {"source": "units", "title": "Unit requirement (university)",
             "text": "A minimum of 180 quarter units is required for graduation. These must be distributed according "
                     "to the minimum requirements set forth by the faculty of your college."}
POL_RESIDENCE = {"source": "residence", "title": "Senior residence requirement",
                 "text": "The minimum senior residence requirement for a bachelor's degree is one academic year (three "
                         "quarters). Thirty-five of the final 45 quarter units completed by each candidate must be earned "
                         "while in residence on the UC Davis campus. Each summer session in which a student completes a "
                         "course of at least 2 quarter units may be counted as half a quarter's residence."}
POL_FULL_TIME = {"source": "course_load", "title": "Full-time course load",
                 "text": "Undergraduate students need to carry a study load of at least 12 units each quarter in order to "
                         "be certified as full-time students."}
POL_PASS_TIMES = {"source": "pass_times", "title": "Registration unit maximums (undergraduate)",
                  "text": "Max enrollment units (including registered and wait-listed courses): Pass One 17 units; "
                          "Pass Two 19 units; Schedule Adjustment 28.5 units."}

NOT_COVERED = (
    "A course's `offered` field lists up to the five most recent quarters it was taught, from the Cattlelog course "
    "site (daviscattlelog.com), whose records start in Fall 2022 and skip Spring 2026 and Fall 2026. A season "
    "missing from that list means the course has not been taught in that season recently, not that it never will "
    "be; the official schedule for a quarter is the registrar's Class Search. "
    "It does NOT contain: the official schedule of future quarters, instructors, meeting times, seat or waitlist "
    "availability, General Education (GE) requirement details, a student's official degree audit, or decisions "
    "on transfer-credit petitions or course substitutions."
)

UWP_UPPER = (["UWP 101", "UWP 101V", "UWP 101Y"] + [f"UWP 102{x}" for x in "ABCDEFGHIJKLMN"]
             + ["UWP 104A", "UWP 104AV", "UWP 104AY", "UWP 104B", "UWP 104C", "UWP 104D", "UWP 104E",
                "UWP 104F", "UWP 104FV", "UWP 104FY", "UWP 104I", "UWP 104J", "UWP 104T"])


def series(*codes):
    return {"all": list(codes)}


# ---------------------------------------------------------------- Computer Science, B.S.

CS_ECS_ELECTIVES = ["ECS 120-189", "ECS 193A", "ECS 192", "ECS 197T", "ECS 199", "ECS 199FB"]
CS_MATSTA_ELECTIVES = ["MAT 100-189", "STA 131A", "STA 131B", "STA 141B", "STA 141C", "STA 142A", "STA 142B"]

CS_ELECTIVES_TEXT = (
    "Chosen from ECS 120-ECS 189 inclusive; ECS 193A-ECS 193B (counts as one); one approved 3-5 unit "
    "course from ECS 192 or ECS 197T or ECS 199 or ECS 199FB; ECN 122; EEC 100, EEC 171, EEC 172; "
    "LIN 127, LIN 177; MAT 100-MAT 189, excluding MAT 111; STA 131A, STA 131B, STA 141B, STA 141C, "
    "STA 142A, STA 142B; STS 115; PSC 120."
)

CS_LAB_SCIENCE = [series("BIO 001", "BIO 001L"), series("BIO 002", "BIO 002L"), "BIO 003", "BIS 002A", "BIS 002B",
                  "BIS 002C", "CHE 002A", "CHE 002B", "CHE 002C", "CHE 004A", "CHE 004B", "CHE 004C",
                  "PHY 009A", "PHY 009B", "PHY 009C"]

CS_REQUIREMENTS = [
    {"id": "REQ-1", "section": "Preparatory Subject Matter", "name": "Mathematics: Calculus",
     "rule": "Complete all", "courses": ["MAT 021A", "MAT 021B", "MAT 021C"], "units": "12",
     "check": series("MAT 021A", "MAT 021B", "MAT 021C")},
    {"id": "REQ-2", "section": "Preparatory Subject Matter", "name": "Mathematics: Linear Algebra",
     "rule": "Choose one", "courses": ["MAT 022A", "MAT 027A", "MAT 067"], "units": "3-4",
     "check": {"any": ["MAT 022A", "MAT 027A", "MAT 067"]}},
    {"id": "REQ-3", "section": "Preparatory Subject Matter", "name": "Computer Science Engineering",
     "rule": "Complete all", "courses": ["ECS 020", "ECS 036A", "ECS 036B", "ECS 036C", "ECS 050"], "units": "20",
     "check": series("ECS 020", "ECS 036A", "ECS 036B", "ECS 036C", "ECS 050")},
    {"id": "REQ-4", "section": "Preparatory Subject Matter", "name": "Laboratory Science",
     "rule": "Choose three",
     "courses": ["BIO 001 & BIO 001L", "BIO 002 & BIO 002L", "BIO 003", "BIS 002A", "BIS 002B", "BIS 002C",
                 "CHE 002A", "CHE 002B", "CHE 002C", "CHE 004A", "CHE 004B", "CHE 004C",
                 "PHY 009A", "PHY 009B", "PHY 009C"], "units": "14-15",
     "check": {"choose": 3, "of": CS_LAB_SCIENCE}},
    {"id": "REQ-5", "section": "Depth Subject Matter", "name": "Required upper division ECS courses",
     "rule": "Complete all", "courses": ["ECS 122A", "ECS 140A", "ECS 150", "ECS 154A"], "units": "16",
     "check": series("ECS 122A", "ECS 140A", "ECS 150", "ECS 154A")},
    {"id": "REQ-6", "section": "Depth Subject Matter", "name": "ECS 120 or ECS 122B",
     "rule": "Choose one", "courses": ["ECS 120", "ECS 122B"], "units": "4",
     "check": {"any": ["ECS 120", "ECS 122B"]}},
    {"id": "REQ-7", "section": "Depth Subject Matter", "name": "Probability",
     "rule": "Choose one", "courses": ["ECS 132", "MAT 135A", "STA 131A"], "units": "4",
     "check": {"any": ["ECS 132", "MAT 135A", "STA 131A"]}},
    {"id": "REQ-8", "section": "Depth Subject Matter", "name": "Upper Division Composition Requirement",
     "rule": "Choose one of the listed courses, or pass the Upper Division Composition Exam",
     "courses": ["UWP 101 (or UWP 101V or UWP 101Y)",
                 "UWP 102A", "UWP 102B", "UWP 102C", "UWP 102D", "UWP 102E", "UWP 102F", "UWP 102G",
                 "UWP 102H", "UWP 102I", "UWP 102J", "UWP 102K", "UWP 102L", "UWP 102M", "UWP 102N",
                 "UWP 104A (or UWP 104AV or UWP 104AY)", "UWP 104B", "UWP 104C", "UWP 104D", "UWP 104E",
                 "UWP 104F (or UWP 104FV or UWP 104FY)", "UWP 104I", "UWP 104J", "UWP 104T"],
     "units": "4", "check": {"any": UWP_UPPER}},
    {"id": "REQ-9", "section": "Depth Subject Matter", "name": "Computer Science Electives",
     "rule": ("Choose a minimum of seven courses, including at least one Mathematics (MAT) or Statistics (STA) "
              "course. A minimum of four electives must be (ECS) courses. No course can count as both a "
              "required course and a Computer Science elective."),
     "eligible_courses": CS_ELECTIVES_TEXT, "units": "26-31",
     "check": {"pick": 7,
               "from": CS_ECS_ELECTIVES + CS_MATSTA_ELECTIVES + ["ECN 122", "EEC 100", "EEC 171", "EEC 172",
                                                                 "LIN 127", "LIN 177", "STS 115", "PSC 120"],
               "exclude": ["MAT 111"],
               "min": [{"n": 4, "from": CS_ECS_ELECTIVES, "label": "ECS electives"},
                       {"n": 1, "from": CS_MATSTA_ELECTIVES, "label": "MAT or STA elective"}]}},
]

CS_POLICIES = [
    POL_UNITS,
    {"source": "engineering", "title": "College of Engineering degree requirements",
     "text": "Each candidate must complete a program of study under an approved curriculum in Engineering, "
             "totaling at least 180 units. College of Engineering students are required to maintain at least a "
             "2.000 grade point average for all undergraduate course work within the College of Engineering at "
             "UC Davis."},
    {"source": "engineering", "title": "Catalog rights (College of Engineering)",
     "text": "College of Engineering students must complete the major requirements in effect in the academic "
             "year of graduation or in the immediately preceding academic year."},
    {"source": "engineering", "title": "Composition requirements (College of Engineering)",
     "text": "Once the Entry Level Writing Requirement has been satisfied, there are two distinct composition "
             "requirements for engineering students: lower division composition (Advanced Placement English "
             "exam with a score of 4 or 5, International Baccalaureate credit for English 3, or completion of "
             "certain coursework with a grade of C- or better; courses allowed vary by major) and upper "
             "division composition (requirements vary by major). When you use coursework to satisfy either of "
             "the composition requirements, you must earn a grade of C- or better."},
    POL_RESIDENCE,
    POL_FULL_TIME,
    POL_PASS_TIMES,
    {"source": "units", "title": "Internship and special study limits",
     "text": "A maximum of 15 units of internship courses may be counted toward the 180-unit bachelor's degree "
             "requirement. Unless the student has completed a minimum of 84 units, the student shall not "
             "receive University credit for an internship course numbered 192 or a special study course "
             "numbered 194H or 199."},
]

CS = {
    "out": "ucd_cs_bs_2026-27.json",
    "title": "UC Davis Computer Science, B.S. (College of Engineering) - academic requirements dataset",
    "sources": {
        "major": f"{BASE}/departments-programs-degrees/computer-science-engineering/computer-science-bs/",
        "units": UNIVERSITY_SOURCES["units"],
        "residence": UNIVERSITY_SOURCES["residence"],
        "engineering": f"{BASE}/undergraduate-education/college-degree-requirements/engineering/",
        "course_load": UNIVERSITY_SOURCES["course_load"],
        "pass_times": UNIVERSITY_SOURCES["pass_times"],
        "courses": COURSES_URL,
    },
    "coverage": (
        "This dataset contains the 2026-27 catalog requirements for the CS B.S., selected university and College "
        "of Engineering policies, and catalog entries for ECS undergraduate courses plus the non-ECS courses that "
        "appear in the major requirements or their prerequisites. " + NOT_COVERED
    ),
    "subjects": ["ecs", "mat", "sta", "lin", "psc", "ecn", "eec", "sts", "uwp", "phy", "com"],
    "extra_courses": {
        "MAT": ["MAT 021A", "MAT 021B", "MAT 021C", "MAT 021D", "MAT 022A", "MAT 022AL", "MAT 022B", "MAT 027A",
                "MAT 067"],
        "STA": ["STA 013", "STA 032", "STA 035A", "STA 035B", "STA 100", "STA 106", "STA 108", "STA 131A",
                "STA 131B", "STA 131C", "STA 141A", "STA 141B", "STA 141C", "STA 142A", "STA 142B"],
        "LIN": ["LIN 001", "LIN 001Y", "LIN 127", "LIN 177"],
        "PSC": ["PSC 001", "PSC 100", "PSC 101", "PSC 120"],
        "ECN": ["ECN 122"],
        "EEC": ["EEC 100", "EEC 161", "EEC 170", "EEC 171", "EEC 172"],
        "STS": ["STS 115"],
        "PHY": ["PHY 009A", "PHY 009B", "PHY 009C", "PHY 009HA", "PHY 009D"],
        "COM": ["COM 002"],
    },
    "whole_subjects": {"ECS": (0, 199), "MAT": (100, 189)},
    "uwp_numbers": (1, 101, 102, 104),
    "degree": "Computer Science, Bachelor of Science",
    "college": "College of Engineering",
    "minimum_major_units": 103,
    "notes": [
        "The major requirements are in addition to meeting University Degree Requirements & College "
        "Degree Requirements, unless otherwise noted.",
        "Subtotals: Preparatory Subject Matter 49-51 units; Depth Subject Matter 54-59 units; "
        "Total 103-110 units.",
    ],
    "requirements": CS_REQUIREMENTS,
    "policies": CS_POLICIES,
}

# ---------------------------------------------------------------- Neurobiology, Physiology, & Behavior, B.S.

NPB_TRACK_NEURO = ["NPB 101L", "NPB 106", "NPB 107", "NPB 124", "NPB 136", "NPB 143", "NPB 162", "NPB 163",
                   "NPB 164", "NPB 165", "NPB 168", "NPB 169", "NPB 171", "NPB 172", "NPB 173", "PSC 130",
                   "PSC 135", "PSC 137"]
NPB_TRACK_PHYS = ["ANS 123", "CHA 103", "EXB 101", "EXB 106", "EXB 106L", "EXB 110", "EXB 112", "EXB 117",
                  "EXB 124", "EXB 125", "HPH 157", "MMI 188A", "MMI 188B", "PMI 126", "MCB 150", "NPB 106",
                  "NPB 107", "NPB 109", "NPB 113", "NPB 114", "NPB 116", "NPB 118", "NPB 119", "NPB 121",
                  "NPB 123", "NPB 128", "NPB 130", "NPB 132", "NPB 134", "NPB 139", "NPB 140", "NPB 141",
                  "NPB 141P", "NPB 143", "NPB 152", "NPB 154", "NPB 157", "NPB 168"]
NPB_TRACK_OEI = ["ANS 104", "ANS 123", "EVE 105", "EVE 107", "EVE 147", "NPB 100L", "NPB 102", "NPB 106",
                 "NPB 113", "NPB 117", "NPB 118", "NPB 123", "NPB 128", "NPB 132", "NPB 140", "NPB 141",
                 "NPB 141P", "NPB 150", "NPB 152", "NPB 159", "NPB 162", "PMI 126", "WFC 130", "WFC 141"]
NPB_ADDITIONAL = ["ANT 151", "BIS 027A", "BIS 027B", "ENT 104", "ENT 153", "EVE 100", "EVE 100V", "EXB 101",
                  "EXB 102", "EXB 106", "EXB 106L", "EXB 110", "EXB 112", "EXB 117", "EXB 124", "EXB 125",
                  "HPH 157", "MCB 120", "MMG 102", "MIC 102", "NPB 100L", "NPB 101L", "NPB 102", "NPB 106",
                  "NPB 107", "NPB 109", "NPB 113", "NPB 114", "NPB 116", "NPB 117", "NPB 118", "NPB 121",
                  "NPB 123", "NPB 124", "NPB 128", "NPB 130", "NPB 132", "NPB 133", "NPB 134", "NPB 139",
                  "NPB 140", "NPB 141", "NPB 141P", "NPB 143", "NPB 150", "NPB 152", "NPB 154", "NPB 157",
                  "NPB 159", "NPB 161", "NPB 162", "NPB 163", "NPB 164", "NPB 165", "NPB 168", "NPB 169",
                  "NPB 171", "NPB 172", "NPB 173"]
NPB_TWO_UPPER = {"n": 2, "from": ["NPB 100-199", "EXB 100-199"], "label": "upper division NPB or EXB electives"}


def npb_electives(track_list):
    return {"pick_sets": [{"n": 3, "from": track_list, "label": "Track-Specific Depth Elective"},
                          {"n": 1, "from": NPB_ADDITIONAL, "label": "Additional Depth Elective"}],
            "min": [NPB_TWO_UPPER]}


NPB_COMPOSITION = ["COM 001", "COM 002", "COM 003", "COM 004", "ENL 003", "NAS 005", "UWP 001", "UWP 001V",
                   "UWP 001Y", "UWP 048", "UWP 049"] + UWP_UPPER

NPB_REQUIREMENTS = [
    {"id": "REQ-1", "section": "Preparatory Subject Matter", "name": "Biological Science",
     "rule": "Complete all. The BIS 002ABCD series is discontinued; students who started it should consult a "
             "BASC advisor about which courses complete the lower division biology requirement.",
     "courses": ["BIO 001", "BIO 001L", "BIO 002", "BIO 002L", "BIO 003"], "units": "14",
     "check": series("BIO 001", "BIO 001L", "BIO 002", "BIO 002L", "BIO 003")},
    {"id": "REQ-2", "section": "Preparatory Subject Matter", "name": "General Chemistry",
     "rule": "Choose the 002 series or the 004 series. With BASC advisor approval, these combinations also "
             "satisfy it: CHE 004A - CHE 002A (3 units w/no lab) - CHE 002B - CHE 002C; CHE 004A, CHE 004B - "
             "CHE 002C.",
     "courses": ["CHE 002A & CHE 002B & CHE 002C", "CHE 004A & CHE 004B & CHE 004C"], "units": "15",
     "check": {"any": [series("CHE 002A", "CHE 002B", "CHE 002C"), series("CHE 004A", "CHE 004B", "CHE 004C")]}},
    {"id": "REQ-3", "section": "Preparatory Subject Matter", "name": "Organic Chemistry",
     "rule": "Choose the 008 series, the 118 series, or the 128 series plus CHE 129A-B. With BASC advisor "
             "approval, these combinations also satisfy it: CHE 118A - CHE 008B; CHE 128A - CHE 128B - CHE 008B; "
             "CHE 128A - CHE 118B - CHE 118C; CHE 128A - CHE 128B - CHE 129A - CHE 118C; CHE 118A - CHE 128B - "
             "CHE 128C - CHE 129A - CHE 129B; CHE 118A - CHE 118B - CHE 128C - CHE 129B.",
     "courses": ["CHE 008A & CHE 008B", "CHE 118A & CHE 118B & CHE 118C",
                 "CHE 128A & CHE 128B & CHE 128C & CHE 129A & CHE 129B"], "units": "6-13",
     "check": {"any": [series("CHE 008A", "CHE 008B"), series("CHE 118A", "CHE 118B", "CHE 118C"),
                       series("CHE 128A", "CHE 128B", "CHE 128C", "CHE 129A", "CHE 129B")]}},
    {"id": "REQ-4", "section": "Preparatory Subject Matter", "name": "Mathematics",
     "rule": "Choose the 017 series or the 021 series (021 recommended). With BASC advisor approval, these "
             "combinations also satisfy it: MAT 021A - MAT 017B - MAT 017C; MAT 017A - MAT 021B.",
     "courses": ["MAT 017A & MAT 017B & MAT 017C", "MAT 021A & MAT 021B & MAT 021C"], "units": "8-12",
     "check": {"any": [series("MAT 017A", "MAT 017B", "MAT 017C"), series("MAT 021A", "MAT 021B", "MAT 021C")]}},
    {"id": "REQ-5", "section": "Preparatory Subject Matter", "name": "Physics",
     "rule": "Choose the 007 series or the 009 series. With PHY department and BASC advisor approval, the series "
             "can be blended: PHY 009A - PHY 009B - PHY 007B - PHY 007C; PHY 009A - PHY 009C - PHY 007A - PHY 007C.",
     "courses": ["PHY 007A & PHY 007B & PHY 007C", "PHY 009A & PHY 009B & PHY 009C"], "units": "12-15",
     "check": {"any": [series("PHY 007A", "PHY 007B", "PHY 007C"), series("PHY 009A", "PHY 009B", "PHY 009C")]}},
    {"id": "REQ-6", "section": "Depth Subject Matter", "name": "Genes & Gene Expression",
     "rule": "BIS 101 or BIS 101V", "courses": ["BIS 101", "BIS 101V"], "units": "4",
     "check": {"any": ["BIS 101", "BIS 101V"]}},
    {"id": "REQ-7", "section": "Depth Subject Matter", "name": "Biomolecules & Metabolism",
     "rule": "BIS 105, or (BIS 102 or BIS 102V) and BIS 103",
     "courses": ["BIS 105", "BIS 102 & BIS 103", "BIS 102V & BIS 103"], "units": "3-6",
     "check": {"any": ["BIS 105", {"all": [{"any": ["BIS 102", "BIS 102V"]}, "BIS 103"]}]}},
    {"id": "REQ-8", "section": "Depth Subject Matter", "name": "NPB Foundations",
     "rule": "Complete all", "courses": ["NPB 110A", "NPB 110B", "NPB 110C"], "units": "15",
     "check": series("NPB 110A", "NPB 110B", "NPB 110C")},
    {"id": "REQ-9", "section": "Depth Subject Matter", "name": "Statistics",
     "rule": "Complete STA 100", "courses": ["STA 100"], "units": "4", "check": "STA 100"},
    {"id": "REQ-10", "section": "Depth Subject Matter", "name": "Laboratory Requirement",
     "rule": "Choose 3 units of laboratory work from the track-specific list: Neurobiology track NPB 100L; "
             "Physiology track NPB 101L; Organism-Environmental Interactions track NPB 101L; Integrative "
             "Principles track NPB 100L or NPB 101L.",
     "courses": ["NPB 100L", "NPB 101L"], "units": "3",
     "check": {"by_track": {"Neurobiology": "NPB 100L", "Physiology": "NPB 101L",
                            "Organism-Environmental Interactions": "NPB 101L",
                            "Integrative Principles": {"any": ["NPB 100L", "NPB 101L"]}}}},
    {"id": "REQ-11", "section": "Depth Subject Matter", "name": "Depth Electives",
     "rule": ("A minimum of four depth electives: three Track-Specific Depth Electives from the student's track "
              "and one Additional Depth Elective that is not used for any other major requirement. At least two "
              "of the four must be upper division NPB or EXB courses. Integrative Principles track: any three "
              "courses from the three track lists, approved by a BASC advisor. 4 units of NPB 199 or NPB 194HB "
              "may replace one Track-Specific Depth Elective with prior approval from an NPB faculty advisor; only "
              "one of 4 units of NPB 199, NPB 194HB, or NPB 106 can be used as a major depth elective."),
     "tracks": {"Neurobiology": NPB_TRACK_NEURO, "Physiology": NPB_TRACK_PHYS,
                "Organism-Environmental Interactions": NPB_TRACK_OEI},
     "additional_depth_electives": NPB_ADDITIONAL, "units": "12-18",
     "check": {"by_track": {
         "Neurobiology": npb_electives(NPB_TRACK_NEURO),
         "Physiology": npb_electives(NPB_TRACK_PHYS),
         "Organism-Environmental Interactions": npb_electives(NPB_TRACK_OEI),
         "Integrative Principles": npb_electives(sorted(set(NPB_TRACK_NEURO + NPB_TRACK_PHYS + NPB_TRACK_OEI))),
     }}},
    {"id": "REQ-12", "section": "College requirement", "name": "English Composition (College of Biological Sciences)",
     "rule": ("8 units, including 4 upper division units, of English composition with a C- or Passed grade from: "
              "COM 001, 002, 003, 004; ENL 003; NAS 005; UWP 001, 001V, 001Y, 048, 049, 101, 101V, 101Y, 104AV, "
              "104AY, 104FV, 104FY, the 102 series, or the 104 series. Or pass the English Composition "
              "Examination after completing 70 units."),
     "courses": NPB_COMPOSITION, "units": "8",
     "check": {"pick": 2, "from": NPB_COMPOSITION,
               "min": [{"n": 1, "from": UWP_UPPER, "label": "upper division composition course"}]}},
]

NPB_POLICIES = [
    POL_UNITS,
    {"source": "biological_sciences", "title": "Unit requirements (College of Biological Sciences)",
     "text": "Complete no less than 180 units, including 64 upper division units. No student may exceed 225 units "
             "without approval of the Dean (AP and IB units do not count toward this limit). Upon reaching 200 "
             "units, a student must submit an Academic Graduation Plan and an Excess Unit Petition on OASIS."},
    {"source": "biological_sciences", "title": "Letter grades for the major (College of Biological Sciences)",
     "text": "All courses used to satisfy major requirements must be taken on a letter-graded basis, unless "
             "courses are only offered on a Passed/Not Passed basis. P-graded units are limited to one third of "
             "the units completed on the UC Davis campus."},
    {"source": "biological_sciences", "title": "Special study and nonstandard courses (College of Biological Sciences)",
     "text": "Students must complete 90 units before enrolling in 192, 194H and 199 to receive degree and upper "
             "division credit. No more than 5 units per quarter of special study (099, 194H, 199). A maximum of 20 "
             "units of nonstandard courses (tutoring, internship, research and similar) count toward the degree, "
             "including at most 3 tutoring units and 6 internship units. Maximum of 6 units of physical education "
             "and 105 units from community colleges."},
    POL_RESIDENCE,
    POL_FULL_TIME,
    POL_PASS_TIMES,
    {"source": "biological_sciences", "title": "Scholarship (College of Biological Sciences)",
     "text": "Students must attain at least a 2.000 GPA for all courses required in their major by graduation, "
             "and a 2.000 GPA in all Depth Subject Matter courses required in their major. Courses with a grade "
             "of D+ or less may be repeated once; more repeats need a Multiple Repeat Petition."},
]

NPB_REFERENCED = sorted({c for r in NPB_REQUIREMENTS for c in r.get("courses", []) + r.get("additional_depth_electives", [])
                         + [x for t in r.get("tracks", {}).values() for x in t] if "&" not in c}
                        | {"CHE 002A", "CHE 002B", "CHE 002C", "CHE 004A", "CHE 004B", "CHE 004C", "CHE 008A",
                           "CHE 008B", "CHE 118A", "CHE 118B", "CHE 118C", "CHE 128A", "CHE 128B", "CHE 128C",
                           "CHE 129A", "CHE 129B", "MAT 017A", "MAT 017B", "MAT 017C", "MAT 021A", "MAT 021B",
                           "MAT 021C", "PHY 007A", "PHY 007B", "PHY 007C", "PHY 009A", "PHY 009B", "PHY 009C",
                           "BIS 102", "BIS 102V", "BIS 103", "BIS 104", "NPB 100", "NPB 101", "NPB 101V",
                           "NPB 167", "NPB 194HA", "NPB 194HB", "NPB 199"})

NPB = {
    "out": "ucd_npb_bs_2026-27.json",
    "title": ("UC Davis Neurobiology, Physiology, & Behavior, B.S. (College of Biological Sciences) - "
              "academic requirements dataset"),
    "sources": {
        "major": f"{BASE}/departments-programs-degrees/neurobiology-physiology-behavior/neurobiology-bs/",
        "units": UNIVERSITY_SOURCES["units"],
        "residence": UNIVERSITY_SOURCES["residence"],
        "biological_sciences": f"{BASE}/undergraduate-education/college-degree-requirements/biological-sciences/",
        "course_load": UNIVERSITY_SOURCES["course_load"],
        "pass_times": UNIVERSITY_SOURCES["pass_times"],
        "courses": COURSES_URL,
    },
    "coverage": (
        "This dataset contains the 2026-27 catalog requirements for the Neurobiology, Physiology, & Behavior "
        "(NPB) B.S., selected university and College of Biological Sciences policies, and catalog entries for "
        "undergraduate NPB courses plus every course named in the major requirements, track lists, and the "
        "college English composition list. Courses marked discontinued in the catalog are listed in the "
        "requirements but may have no course entry. " + NOT_COVERED
    ),
    "subjects": ["npb", "bio", "bis", "che", "mat", "phy", "sta", "exb", "psc", "ant", "ent", "eve", "hph", "mcb",
                 "mmg", "ans", "cha", "mmi", "pmi", "wfc", "uwp", "com", "enl", "nas"],
    "extra_courses": {},
    "referenced": NPB_REFERENCED,
    "whole_subjects": {"NPB": (0, 199)},
    "uwp_numbers": (1, 48, 49, 101, 102, 104),
    "degree": "Neurobiology, Physiology, & Behavior, Bachelor of Science",
    "college": "College of Biological Sciences",
    "minimum_major_units": 97,
    "notes": [
        "The major requirements are in addition to meeting University Degree Requirements & College "
        "Degree Requirements, unless otherwise noted.",
        "Students choose one of four tracks: Neurobiology, Physiology, Organism-Environmental Interactions, "
        "or Integrative Principles. The track decides the lab course and the Track-Specific Depth Electives.",
        "Subtotals: Preparatory Subject Matter 55-69 units; Depth Subject Matter 41-50 units; "
        "Total 96-119 units. The catalog states a 97-unit minimum.",
    ],
    "requirements": NPB_REQUIREMENTS,
    "policies": NPB_POLICIES,
}

# ---------------------------------------------------------------- Data Science, B.S. and Statistics, B.S. (Statistical Data Science track)

DS_TRACK = "Data Science B.S."
STA_TRACK = "Statistics B.S. (Statistical Data Science track)"
NOT_ON_TRACK = None


def ds_only(check):
    return {"by_track": {DS_TRACK: check, STA_TRACK: NOT_ON_TRACK}}


def sta_only(check):
    return {"by_track": {DS_TRACK: NOT_ON_TRACK, STA_TRACK: check}}


DS_DOMAIN = {
    "Statistics": ["STA 104", "STA 131B", "STA 131C", "STA 135", "STA 137", "STA 138", "STA 141B", "STA 141C",
                   "STA 142A", "STA 142B", "STA 144", "STA 145", "STA 160"],
    "Mathematics": ["MAT 118A", "MAT 118B", "MAT 118C", "MAT 119A", "MAT 119B", "MAT 127A", "MAT 127B", "MAT 127C",
                    "MAT 128A", "MAT 128B", "MAT 128C", "MAT 129", "MAT 133", "MAT 135B", "MAT 165", "MAT 167",
                    "MAT 170"],
    "Computer Science": ["ECS 113", "ECS 115", "ECS 120", "ECS 124", "ECS 129", "ECS 130", "ECS 140A", "ECS 140B",
                         "ECS 145", "ECS 152A", "ECS 152B", "ECS 152C", "ECS 161", "ECS 162", "ECS 163", "ECS 170",
                         "ECS 172", "ECS 173", "ECS 174"],
    "Electrical Engineering": ["EEC 112", "EEC 132A", "EEC 132B", "EEC 132C", "EEC 135", "EEC 150", "EEC 151",
                               "EEC 152", "EEC 160", "EEC 161", "EEC 165", "EEC 170", "EEC 171", "EEC 173A",
                               "EEC 173B", "EEC 174AY", "EEC 174BY", "EEC 180", "EEC 181A", "EEC 181B"],
    "Civil Engineering": ["ECI 114", "ECI 119", "ECI 131", "ECI 153", "ECI 165"],
    "Biomedical Engineering": ["BIM 108", "BIM 117", "BIM 125", "BIM 142", "BIM 144", "BIM 154", "BIM 171"],
    "Applied Biological Systems Technology": ["ABT 150", "ABT 181N", "ABT 182"],
}
STA_ELECTIVES = ["STA 104", "STA 137", "STA 138", "STA 142A", "STA 142B", "STA 144", "STA 145", "MAT 128A", "MAT 170",
                 "ECS 119", "ECS 122A", "ECS 117", "ECS 158", "ECS 163", "ECS 165A", "ECS 116"]
LS_LOWER_COMPOSITION = ["UWP 001", "UWP 001V", "UWP 001Y", "ENL 003", "COM 001", "COM 002", "COM 003", "COM 004",
                        "NAS 005"]

DS_REQUIREMENTS = [
    {"id": "REQ-1", "section": "Preparatory Subject Matter", "name": "Calculus",
     "rule": "Complete all (the Statistics track also needs MAT 021D, see REQ-2)",
     "courses": ["MAT 021A", "MAT 021B", "MAT 021C"], "units": "12",
     "check": series("MAT 021A", "MAT 021B", "MAT 021C")},
    {"id": "REQ-2", "section": "Preparatory Subject Matter", "name": "Vector Analysis (Statistics track only)",
     "rule": "Statistics track: complete MAT 021D. Not required for the Data Science B.S.",
     "courses": ["MAT 021D"], "units": "0-4", "check": sta_only("MAT 021D")},
    {"id": "REQ-3", "section": "Preparatory Subject Matter", "name": "Linear Algebra",
     "rule": "Choose one", "courses": ["MAT 022A", "MAT 067", "MAT 027A", "BIS 027A"], "units": "4",
     "check": {"any": ["MAT 022A", "MAT 067", "MAT 027A", "BIS 027A"]}},
    {"id": "REQ-4", "section": "Preparatory Subject Matter", "name": "Computer Science",
     "rule": ("Data Science B.S.: ECS 017 (preferred) or ECS 020; ECS 032A (preferred) or ECS 036A; ECS 032B "
              "(preferred) or ECS 036C. ECS 020, ECS 036A and ECS 036C are not usually available to Data Science "
              "majors, who should plan to take ECS 017, ECS 032A and ECS 032B. Statistics track: ECS 032A, ECS 032AV "
              "or ECS 036A; more Python, e.g. ECS 032B, is strongly recommended"),
     "courses": ["ECS 017", "ECS 020", "ECS 032A", "ECS 032AV", "ECS 036A", "ECS 032B", "ECS 036C"], "units": "4-12",
     "check": {"by_track": {
         DS_TRACK: {"all": [{"any": ["ECS 017", "ECS 020"]}, {"any": ["ECS 032A", "ECS 036A"]},
                            {"any": ["ECS 032B", "ECS 036C"]}]},
         STA_TRACK: {"any": ["ECS 032A", "ECS 032AV", "ECS 036A"]}}}},
    {"id": "REQ-5", "section": "Preparatory Subject Matter", "name": "Lower Division Statistics",
     "rule": ("Data Science B.S.: STA 035A, STA 035B and STA 035C. Statistics track: choose one of STA 013 (or "
              "STA 013V or STA 013Y; not recommended), STA 032, STA 035A and STA 035B, or STA 100"),
     "courses": ["STA 035A", "STA 035B", "STA 035C", "STA 013", "STA 013V", "STA 013Y", "STA 032", "STA 100"],
     "units": "4-12",
     "check": {"by_track": {
         DS_TRACK: series("STA 035A", "STA 035B", "STA 035C"),
         STA_TRACK: {"any": ["STA 013", "STA 013V", "STA 013Y", "STA 032", series("STA 035A", "STA 035B"),
                             "STA 100"]}}}},
    {"id": "REQ-6", "section": "Depth Subject Matter", "name": "Data & Society (Data Science B.S. only)",
     "rule": "Data Science B.S.: STS 101 or STS 101V. Not required for the Statistics track",
     "courses": ["STS 101", "STS 101V"], "units": "0-4", "check": ds_only({"any": ["STS 101", "STS 101V"]})},
    {"id": "REQ-7", "section": "Depth Subject Matter", "name": "Statistics Core",
     "rule": ("Data Science B.S.: STA 108, STA 141A, and MAT 135A or STA 131A. Statistics track: STA 106, STA 108, "
              "STA 131A or STA 130A, STA 131B or STA 130B, STA 135, STA 141A, STA 141B, STA 141C and STA 160"),
     "courses": ["STA 106", "STA 108", "STA 130A", "STA 130B", "STA 131A", "STA 131B", "STA 135", "STA 141A",
                 "STA 141B", "STA 141C", "STA 160", "MAT 135A"], "units": "12-36",
     "check": {"by_track": {
         DS_TRACK: {"all": ["STA 108", "STA 141A", {"any": ["MAT 135A", "STA 131A"]}]},
         STA_TRACK: {"all": ["STA 106", "STA 108", {"any": ["STA 131A", "STA 130A"]},
                             {"any": ["STA 131B", "STA 130B"]}, "STA 135", "STA 141A", "STA 141B", "STA 141C",
                             "STA 160"]}}}},
    {"id": "REQ-8", "section": "Depth Subject Matter", "name": "Computer Science Core (Data Science B.S. only)",
     "rule": "Data Science B.S.: complete ECS 116, ECS 117 and ECS 119. Not required for the Statistics track",
     "courses": ["ECS 116", "ECS 117", "ECS 119"], "units": "0-12",
     "check": ds_only(series("ECS 116", "ECS 117", "ECS 119"))},
    {"id": "REQ-9", "section": "Depth Subject Matter", "name": "Machine Learning",
     "rule": ("Choose one. Data Science B.S.: ECS 111, MAT 170, STA 142A or STA 142B. Statistics track: STA 142A, "
              "STA 142B, ECS 111 or ECS 171"),
     "courses": ["ECS 111", "ECS 171", "MAT 170", "STA 142A", "STA 142B"], "units": "4",
     "check": {"by_track": {DS_TRACK: {"any": ["ECS 111", "MAT 170", "STA 142A", "STA 142B"]},
                            STA_TRACK: {"any": ["STA 142A", "STA 142B", "ECS 111", "ECS 171"]}}}},
    {"id": "REQ-10", "section": "Depth Subject Matter", "name": "Mathematics",
     "rule": ("Data Science B.S.: MAT 167, MAT 167V or ECS 130, and MAT 168 or MAT 168V. Statistics track: choose "
              "one of MAT 167, MAT 167V, MAT 168 or MAT 168V"),
     "courses": ["MAT 167", "MAT 167V", "ECS 130", "MAT 168", "MAT 168V"], "units": "4-8",
     "check": {"by_track": {
         DS_TRACK: {"all": [{"any": ["MAT 167", "MAT 167V", "ECS 130"]}, {"any": ["MAT 168", "MAT 168V"]}]},
         STA_TRACK: {"any": ["MAT 167", "MAT 167V", "MAT 168", "MAT 168V"]}}}},
    {"id": "REQ-11", "section": "Depth Subject Matter", "name": "Domain Emphasis (Data Science B.S. only)",
     "rule": ("Data Science B.S.: three courses from ONE discipline on the department's pre-approved list. A course "
              "used for a core requirement cannot count. Other courses need the Data Science Faculty Advisor's "
              "approval. Many non-STA courses have Pass One registration restrictions and prerequisites beyond the "
              "major. Not required for the Statistics track"),
     "courses": [f"{d}: {', '.join(cs)}" for d, cs in DS_DOMAIN.items()], "units": "0-12",
     "check": ds_only({"any": [{"pick_sets": [{"n": 3, "from": cs, "label": f"{d} domain elective"}]}
                               for d, cs in DS_DOMAIN.items()]})},
    {"id": "REQ-12", "section": "Depth Subject Matter", "name": "Advanced Electives (Statistics track only)",
     "rule": ("Statistics track: choose two. ECS 122A or ECS 117 counts as one choice, as does ECS 165A or ECS 116. "
              "With advisor approval, one of STA 194HA, STA 194HB or STA 199 (taken for four units) may be used. A "
              "course used for a core requirement cannot count. Not required for the Data Science B.S."),
     "courses": STA_ELECTIVES, "units": "0-8", "check": sta_only({"pick": 2, "from": STA_ELECTIVES})},
    {"id": "REQ-13", "section": "College requirement", "name": "English Composition (College of Letters & Science)",
     "rule": ("Two courses with C- (or P) or better: one of UWP 001 (or 001V, 001Y), ENL 003, COM 001-004 or NAS 005; "
              "and, after completing 84 units, one of UWP 101, the UWP 102 series or the UWP 104 series, or four "
              "units of approved upper division Writing Experience courses. Either course can be replaced by passing "
              "the matching exam"),
     "courses": LS_LOWER_COMPOSITION + UWP_UPPER, "units": "8",
     "check": {"all": [{"any": LS_LOWER_COMPOSITION}, {"any": UWP_UPPER}]}},
]

DS_POLICIES = [
    POL_UNITS,
    {"source": "letters_science", "title": "Unit requirements (College of Letters & Science)",
     "text": "A minimum of 180 units is required for the bachelor's degree. 64 units must be earned in upper division "
             "courses. You are expected to fulfill all degree requirements within the 180- to 225-unit range. A hold "
             "is placed on a student's record at 200 total units, requiring an academic plan that shows the degree "
             "can be completed within the 225-unit cap."},
    {"source": "letters_science", "title": "Passed/Not Passed limit (College of Letters & Science)",
     "text": "Excluding courses graded P/NP only, the units graded P that may be accepted towards a degree in the "
             "College of Letters & Science are limited to one fourth of the units completed in residence at UC "
             "Davis. The Academic Senate limits all courses graded P to one third of the units completed at UC Davis."},
    {"source": "letters_science", "title": "Nonstandard course limits (College of Letters & Science)",
     "text": "Internship courses (092, 192): 12 units maximum. Nonstandard courses (092, 097T, 097TC, 099, 192, 194H, "
             "197T, 197TC, 199 and similar): 30 units maximum or one sixth of the units taken at UC Davis, whichever "
             "is smaller. Special study courses (099, 194H, 199): 5 units maximum in any one quarter. Tutoring "
             "courses (097T, 097TC, 197T, 197TC): 10 units maximum. No more than 6 internship units count toward "
             "major requirements, and 097T, 097TC, 197T and 197TC courses do not count toward the major."},
    {"source": "letters_science", "title": "College residence (College of Letters & Science)",
     "text": "While registered in the College of Letters & Science, a minimum of 27 upper division units, including "
             "18 upper division units in the major, must be completed on the Davis campus."},
    POL_RESIDENCE,
    {"source": "letters_science", "title": "Scholarship (College of Letters & Science and the major)",
     "text": "Minimum 2.000 GPA for all courses counted toward the major and for all upper division courses used to "
             "satisfy major requirements; only UC Davis grades count. Courses graded D or F may be repeated; "
             "repeating a course more than once needs approval from the Dean's office."},
    POL_FULL_TIME,
    POL_PASS_TIMES,
]

DS = {
    "out": "ucd_ds_bs_2026-27.json",
    "title": ("UC Davis Data Science, B.S. and Statistics, B.S. (Statistical Data Science track) (College of Letters "
              "& Science) - academic requirements dataset"),
    "sources": {
        "major": f"{BASE}/departments-programs-degrees/statistics/data-science-bs/",
        "statistics_major": f"{BASE}/departments-programs-degrees/statistics/statistics-bs/",
        "domain_emphasis": "https://statistics.ucdavis.edu/undergrad/data-science/bs-foundations-track/electives",
        "units": UNIVERSITY_SOURCES["units"],
        "residence": UNIVERSITY_SOURCES["residence"],
        "letters_science": f"{BASE}/undergraduate-education/college-degree-requirements/letters-science/",
        "course_load": UNIVERSITY_SOURCES["course_load"],
        "pass_times": UNIVERSITY_SOURCES["pass_times"],
        "courses": COURSES_URL,
    },
    "coverage": (
        "This dataset combines two closely related degrees as tracks: the Data Science B.S. and the Statistics B.S. "
        "Statistical Data Science track. It contains their 2026-27 catalog requirements, the Data Science domain "
        "emphasis list from the Department of Statistics website, selected university and College of Letters & "
        "Science policies, and catalog entries for undergraduate STA courses plus every course named in the "
        "requirements and the college English composition list. " + NOT_COVERED
    ),
    "subjects": ["sta", "mat", "ecs", "sts", "bis", "uwp", "com", "enl", "nas", "abt", "bim", "eci", "eec"],
    "extra_courses": {},
    "referenced": sorted({c for r in DS_REQUIREMENTS for c in r["courses"] if ":" not in c}
                         | {c for cs in DS_DOMAIN.values() for c in cs}),
    "whole_subjects": {"STA": (0, 199)},
    "uwp_numbers": (1, 101, 102, 104),
    "degree": "Data Science, Bachelor of Science, or Statistics, Bachelor of Science (Statistical Data Science track)",
    "college": "College of Letters & Science",
    "minimum_major_units": "92 for the Data Science B.S.; 80 for the Statistics B.S. Statistical Data Science track",
    "notes": [
        "The major requirements are in addition to meeting University Degree Requirements & College "
        "Degree Requirements, unless otherwise noted.",
        f"Students follow one of two tracks: \"{DS_TRACK}\" or \"{STA_TRACK}\". The track decides most "
        "requirements; requirements marked as one track only don't apply to the other.",
        "Data Science B.S. subtotals: Preparatory Subject Matter 40 units; Depth Subject Matter 52 units; Total 92 "
        "units. Statistics track subtotals: Preparatory 28-32 units; Depth 52 units; Total 80-84 units.",
        "Major GPA: minimum 2.000 in UC Davis courses used in the major, and in upper division UC Davis courses used "
        "in the major.",
        "College of Letters & Science Area (breadth) requirements are not covered.",
    ],
    "requirements": DS_REQUIREMENTS,
    "policies": DS_POLICIES,
}

MAJORS = {"cs": CS, "npb": NPB, "ds": DS}

FIELDS = {
    "Learning Activities": "learning_activities", "Enrollment Restriction(s)": "enrollment_restrictions",
    "Credit Limitation(s)": "credit_limitations", "Grade Mode": "grade_mode",
    "General Education": "general_education", "Repeat Credit": "repeat_credit", "Cross Listing": "cross_listing",
}


def fetch(url, name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
    return open(path, encoding="utf-8").read()


def fetch_offerings():
    """{code: recent quarters taught, oldest first} from Cattlelog, e.g. {"ECS 164": ["Winter 2023", ...]}."""
    path = os.path.join(CACHE, "cattlelog_courses.json")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        # urllib has stalled on this API while curl finishes in under a second.
        subprocess.run(["curl", "-sS", "--max-time", "120", "-A", "Mozilla/5.0", "-H", "Origin: https://daviscattlelog.com",
                        "-o", path, CATTLELOG_URL], check=True)
    with open(path) as f:
        courses = json.load(f)
    out = {}
    for c in courses:
        m = re.fullmatch(r"([A-Z]+)(\d+)([A-Z]*)", c.get("course_id") or "")
        quarters = {t["quarter"].replace("_", " ") for t in c.get("timeline") or []}
        if m and quarters:
            out[f"{m.group(1)} {m.group(2).zfill(3)}{m.group(3)}"] = sorted(
                quarters, key=lambda q: (int(q.split()[1]), SEASON_ORDER.get(q.split()[0], 9)))
    return out


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def parse_courses(page):
    out = {}
    for block in page.split('<div class="courseblock">')[1:]:
        code = re.search(r"detail-code[^>]*>(.*?)</span>", block, re.S)
        if not code:
            continue
        title = re.search(r"detail-title[^>]*>(.*?)</span>", block, re.S)
        units = re.search(r"detail-hours_html[^>]*>(.*?)</span>", block, re.S)
        c = {
            "code": clean(code.group(1)),
            "title": clean(title.group(1)).lstrip("— ").strip() if title else "",
            "units": re.sub(r"\s*units?$", "", clean(units.group(1)).strip("()")) if units else "",
        }
        if m := re.search(r"<em>Course Description:</em>(.*?)</p>", block, re.S):
            c["description"] = clean(m.group(1))
        if m := re.search(r"Prerequisite\(s\):\s*</i>(.*?)</p>", block, re.S):
            c["prerequisites"] = clean(m.group(1))
        if m := re.search(r'<div hidden="true".*?<div>(.*?)</div>', block, re.S):
            for f in re.finditer(r"<em>([^<]+?):\s*</em>(.*?)(?=<br/>|$)", m.group(1), re.S):
                c[FIELDS.get(f.group(1).strip(), f.group(1).strip().lower())] = clean(f.group(2))
        out[c["code"]] = c
    return out


def wanted(major, code):
    subj, num = code.split(" ", 1)
    n = int(re.match(r"\d+", num).group())
    lo_hi = major["whole_subjects"].get(subj)
    if lo_hi and lo_hi[0] <= n <= lo_hi[1]:
        return True
    if subj == "UWP" and n in major["uwp_numbers"]:
        return True
    return code in major["extra_courses"].get(subj, []) or code in major.get("referenced", ())


def build(key):
    major = MAJORS[key]
    catalog = {}
    for s in major["subjects"]:
        catalog.update(parse_courses(fetch(COURSES_URL.replace("<subject>", s), f"courses_{s}.html")))
    offerings = fetch_offerings()
    courses = [c | ({"offered": offerings[code]} if code in offerings else {})
               for code, c in catalog.items() if wanted(major, code)]
    referenced = set(major.get("referenced", ()))
    missing = sorted(referenced - set(catalog))
    dataset = {
        "meta": {
            "title": major["title"],
            "catalog_year": "2026-2027",
            "retrieved": date.today().isoformat(),
            "sources": major["sources"],
            "coverage": major["coverage"],
        },
        "degree_requirements": {
            "degree": major["degree"],
            "college": major["college"],
            "minimum_major_units": major["minimum_major_units"],
            "notes": major["notes"],
            "requirements": major["requirements"],
        },
        "policies": [{"id": f"POL-{i}", **p} for i, p in enumerate(major["policies"], 1)],
        "courses": sorted(courses, key=lambda c: c["code"]),
    }
    out = os.path.join(HERE, major["out"])
    with open(out, "w") as f:
        json.dump(dataset, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(courses)} courses")
    if missing:
        print(f"  named in the requirements but not in the catalog (discontinued?): {', '.join(missing)}")


def build_index():
    """Every course in the catalog (code, title, units, prerequisites, repeat credit), to tell real courses from invented ones."""
    subjects = sorted(set(re.findall(r'href="/courses-subject-code/([a-z]+)/"',
                                     fetch(COURSES_URL.replace("<subject>/", ""), "subjects.html"))))
    catalog = {}
    for s in subjects:
        catalog.update(parse_courses(fetch(COURSES_URL.replace("<subject>", s), f"courses_{s}.html")))
    keep = ("code", "title", "units", "prerequisites", "repeat_credit")
    offerings = fetch_offerings()
    index = {
        "meta": {"title": "UC Davis 2026-2027 General Catalog course index", "retrieved": date.today().isoformat(),
                 "source": COURSES_URL, "offered_source": CATTLELOG_URL, "subjects": len(subjects)},
        "courses": [{k: c[k] for k in keep if k in c} | ({"offered": offerings[code]} if code in offerings else {})
                    for code, c in sorted(catalog.items())],
    }
    out = os.path.join(HERE, "ucd_course_index_2026-27.json")
    with open(out, "w") as f:
        json.dump(index, f, separators=(",", ":"), ensure_ascii=False)
    print(f"wrote {out}: {len(catalog)} courses from {len(subjects)} subjects")


if __name__ == "__main__":
    for key in sys.argv[1:] or [*MAJORS, "index"]:
        build_index() if key == "index" else build(key)
