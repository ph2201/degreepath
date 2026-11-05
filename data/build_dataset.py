"""Build the UC Davis CS B.S. dataset (2026-27 General Catalog) used by assignment1.ipynb.

Course data is scraped from catalog.ucdavis.edu; degree requirements and policies are
transcribed from the catalog pages listed in SOURCES. Run: python3 build_dataset.py
"""
import glob
import html
import json
import os
import re
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
BASE = "https://catalog.ucdavis.edu"
SUBJECTS = ["ecs", "mat", "sta", "lin", "psc", "ecn", "eec", "sts", "uwp", "phy", "com"]

SOURCES = {
    "major": f"{BASE}/departments-programs-degrees/computer-science-engineering/computer-science-bs/",
    "units": f"{BASE}/undergraduate-education/university-degree-requirements/unit-requirements-limitations/",
    "residence": f"{BASE}/undergraduate-education/university-degree-requirements/senior-residence-requirements/",
    "engineering": f"{BASE}/undergraduate-education/college-degree-requirements/engineering/",
    "course_load": f"{BASE}/academic-information-policies-regulations/registration-course-load/",
    "pass_times": f"{BASE}/academic-information-policies-regulations/registration-course-load/registration-pass-times/",
    "courses": f"{BASE}/courses-subject-code/<subject>/",
}

ELECTIVES_TEXT = (
    "Chosen from ECS 120-ECS 189 inclusive; ECS 193A-ECS 193B (counts as one); one approved 3-5 unit "
    "course from ECS 192 or ECS 197T or ECS 199 or ECS 199FB; ECN 122; EEC 100, EEC 171, EEC 172; "
    "LIN 127, LIN 177; MAT 100-MAT 189, excluding MAT 111; STA 131A, STA 131B, STA 141B, STA 141C, "
    "STA 142A, STA 142B; STS 115; PSC 120."
)

REQUIREMENTS = [
    {"id": "REQ-1", "section": "Preparatory Subject Matter", "name": "Mathematics: Calculus",
     "rule": "Complete all", "courses": ["MAT 021A", "MAT 021B", "MAT 021C"], "units": "12"},
    {"id": "REQ-2", "section": "Preparatory Subject Matter", "name": "Mathematics: Linear Algebra",
     "rule": "Choose one", "courses": ["MAT 022A", "MAT 027A", "MAT 067"], "units": "3-4"},
    {"id": "REQ-3", "section": "Preparatory Subject Matter", "name": "Computer Science Engineering",
     "rule": "Complete all", "courses": ["ECS 020", "ECS 036A", "ECS 036B", "ECS 036C", "ECS 050"], "units": "20"},
    {"id": "REQ-4", "section": "Preparatory Subject Matter", "name": "Laboratory Science",
     "rule": "Choose three",
     "courses": ["BIO 001 & BIO 001L", "BIO 002 & BIO 002L", "BIO 003", "BIS 002A", "BIS 002B", "BIS 002C",
                 "CHE 002A", "CHE 002B", "CHE 002C", "CHE 004A", "CHE 004B", "CHE 004C",
                 "PHY 009A", "PHY 009B", "PHY 009C"], "units": "14-15"},
    {"id": "REQ-5", "section": "Depth Subject Matter", "name": "Required upper division ECS courses",
     "rule": "Complete all", "courses": ["ECS 122A", "ECS 140A", "ECS 150", "ECS 154A"], "units": "16"},
    {"id": "REQ-6", "section": "Depth Subject Matter", "name": "ECS 120 or ECS 122B",
     "rule": "Choose one", "courses": ["ECS 120", "ECS 122B"], "units": "4"},
    {"id": "REQ-7", "section": "Depth Subject Matter", "name": "Probability",
     "rule": "Choose one", "courses": ["ECS 132", "MAT 135A", "STA 131A"], "units": "4"},
    {"id": "REQ-8", "section": "Depth Subject Matter", "name": "Upper Division Composition Requirement",
     "rule": "Choose one of the listed courses, or pass the Upper Division Composition Exam",
     "courses": ["UWP 101 (or UWP 101V or UWP 101Y)",
                 "UWP 102A", "UWP 102B", "UWP 102C", "UWP 102D", "UWP 102E", "UWP 102F", "UWP 102G",
                 "UWP 102H", "UWP 102I", "UWP 102J", "UWP 102K", "UWP 102L", "UWP 102M", "UWP 102N",
                 "UWP 104A (or UWP 104AV or UWP 104AY)", "UWP 104B", "UWP 104C", "UWP 104D", "UWP 104E",
                 "UWP 104F (or UWP 104FV or UWP 104FY)", "UWP 104I", "UWP 104J", "UWP 104T"],
     "units": "4"},
    {"id": "REQ-9", "section": "Depth Subject Matter", "name": "Computer Science Electives",
     "rule": ("Choose a minimum of seven courses, including at least one Mathematics (MAT) or Statistics (STA) "
              "course. A minimum of four electives must be (ECS) courses. No course can count as both a "
              "required course and a Computer Science elective."),
     "eligible_courses": ELECTIVES_TEXT, "units": "26-31"},
]

POLICIES = [
    {"id": "POL-1", "source": "units", "title": "Unit requirement (university)",
     "text": "A minimum of 180 quarter units is required for graduation. These must be distributed according "
             "to the minimum requirements set forth by the faculty of your college."},
    {"id": "POL-2", "source": "engineering", "title": "College of Engineering degree requirements",
     "text": "Each candidate must complete a program of study under an approved curriculum in Engineering, "
             "totaling at least 180 units. College of Engineering students are required to maintain at least a "
             "2.000 grade point average for all undergraduate course work within the College of Engineering at "
             "UC Davis."},
    {"id": "POL-3", "source": "engineering", "title": "Catalog rights (College of Engineering)",
     "text": "College of Engineering students must complete the major requirements in effect in the academic "
             "year of graduation or in the immediately preceding academic year."},
    {"id": "POL-4", "source": "engineering", "title": "Composition requirements (College of Engineering)",
     "text": "Once the Entry Level Writing Requirement has been satisfied, there are two distinct composition "
             "requirements for engineering students: lower division composition (Advanced Placement English "
             "exam with a score of 4 or 5, International Baccalaureate credit for English 3, or completion of "
             "certain coursework with a grade of C- or better; courses allowed vary by major) and upper "
             "division composition (requirements vary by major). When you use coursework to satisfy either of "
             "the composition requirements, you must earn a grade of C- or better."},
    {"id": "POL-5", "source": "residence", "title": "Senior residence requirement",
     "text": "The minimum senior residence requirement for a bachelor's degree is one academic year (three "
             "quarters). Thirty-five of the final 45 quarter units completed by each candidate must be earned "
             "while in residence on the UC Davis campus. Each summer session in which a student completes a "
             "course of at least 2 quarter units may be counted as half a quarter's residence."},
    {"id": "POL-6", "source": "course_load", "title": "Full-time course load",
     "text": "Undergraduate students need to carry a study load of at least 12 units each quarter in order to "
             "be certified as full-time students."},
    {"id": "POL-7", "source": "pass_times", "title": "Registration unit maximums (undergraduate)",
     "text": "Max enrollment units (including registered and wait-listed courses): Pass One 17 units; "
             "Pass Two 19 units; Schedule Adjustment 28.5 units."},
    {"id": "POL-8", "source": "units", "title": "Internship and special study limits",
     "text": "A maximum of 15 units of internship courses may be counted toward the 180-unit bachelor's degree "
             "requirement. Unless the student has completed a minimum of 84 units, the student shall not "
             "receive University credit for an internship course numbered 192 or a special study course "
             "numbered 194H or 199."},
]

COVERAGE = (
    "This dataset contains the 2026-27 catalog requirements for the CS B.S., selected university and College "
    "of Engineering policies, and catalog entries for ECS undergraduate courses plus the non-ECS courses that "
    "appear in the major requirements or their prerequisites. It does NOT contain: which quarters a course is "
    "offered, instructors, meeting times, seat or waitlist availability, General Education (GE) requirement "
    "details, a student's official degree audit, or decisions on transfer-credit petitions or course "
    "substitutions."
)

EXTRA_COURSES = {
    "MAT": ["MAT 021A", "MAT 021B", "MAT 021C", "MAT 021D", "MAT 022A", "MAT 022AL", "MAT 022B", "MAT 027A", "MAT 067"],
    "STA": ["STA 013", "STA 032", "STA 035A", "STA 035B", "STA 100", "STA 106", "STA 108", "STA 131A", "STA 131B",
            "STA 131C", "STA 141A", "STA 141B", "STA 141C", "STA 142A", "STA 142B"],
    "LIN": ["LIN 001", "LIN 001Y", "LIN 127", "LIN 177"],
    "PSC": ["PSC 001", "PSC 100", "PSC 101", "PSC 120"],
    "ECN": ["ECN 122"],
    "EEC": ["EEC 100", "EEC 161", "EEC 170", "EEC 171", "EEC 172"],
    "STS": ["STS 115"],
    "PHY": ["PHY 009A", "PHY 009B", "PHY 009C", "PHY 009HA", "PHY 009D"],
    "COM": ["COM 002"],
}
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


def wanted(code):
    subj, num = code.split(" ", 1)
    n = int(re.match(r"\d+", num).group())
    if subj == "ECS":
        return n < 200
    if subj == "MAT" and 100 <= n <= 189:
        return True
    if subj == "UWP" and n in (1, 101, 102, 104):
        return True
    return code in EXTRA_COURSES.get(subj, [])


def main():
    catalog = {}
    for s in SUBJECTS:
        catalog.update(parse_courses(fetch(SOURCES["courses"].replace("<subject>", s), f"courses_{s}.html")))
    courses = [c for code, c in catalog.items() if wanted(code)]
    dataset = {
        "meta": {
            "title": "UC Davis Computer Science, B.S. (College of Engineering) - academic requirements dataset",
            "catalog_year": "2026-2027",
            "retrieved": date.today().isoformat(),
            "sources": SOURCES,
            "coverage": COVERAGE,
        },
        "degree_requirements": {
            "degree": "Computer Science, Bachelor of Science",
            "college": "College of Engineering",
            "minimum_major_units": 103,
            "notes": [
                "The major requirements are in addition to meeting University Degree Requirements & College "
                "Degree Requirements, unless otherwise noted.",
                "Subtotals: Preparatory Subject Matter 49-51 units; Depth Subject Matter 54-59 units; "
                "Total 103-110 units.",
            ],
            "requirements": REQUIREMENTS,
        },
        "policies": POLICIES,
        "courses": sorted(courses, key=lambda c: c["code"]),
    }
    out = os.path.join(HERE, "ucd_cs_bs_2026-27.json")
    with open(out, "w") as f:
        json.dump(dataset, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(courses)} courses")


if __name__ == "__main__":
    main()
