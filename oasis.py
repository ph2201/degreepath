"""Turns text copied from OASIS's Courses page (Cmd+A, Cmd+C) into DegreePath's one-quarter-per-line record.

    record, units = parse_oasis(pasted)

Course rows look like "202310 ECS 036A - Programming 4.00 A+ GE3 (SE)": a term code (year and starting month), the
course, its title, units and grade. AP and transfer credit is in brackets, "(MAT 021A) - APMB - ADV PLAC ...", and
transfer courses without a UC Davis equivalent ("(ECS TR1)") are skipped. Withdrawals, fails and incompletes are
dropped. Names, IDs and grades are never kept.
"""
import re

from checker import norm

SEASON = {"01": "Winter", "03": "Spring", "05": "Summer", "07": "Summer", "10": "Fall"}
ORDER = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}
CREDIT = "AP/IB/transfer credit"
ROW_RE = re.compile(r"\b(20\d\d)(01|03|05|07|10)\s+(\()?([A-Z]{2,4})\s+(\d{1,3}[A-Z]{0,2})\)?\s+-\s+(.*)$")
GRADE_RE = re.compile(r"(\d+\.\d\d)\s+(In Progress|[A-Z][A-Z0-9]*[+*-]?)(?=\s|$)")
UNITS_RE = re.compile(r"TOTAL UNITS COMPLETED:\s*([\d.]+)", re.I)
NOT_PASSED = {"F", "NP", "I", "U", "NS", "NG", "Y"}


def parse_oasis(text):
    """(record text, units completed or None). Quarters are in date order, AP and transfer credit first, and the
    quarter with courses in progress is marked "(in progress)"."""
    credit, terms, current = [], {}, set()
    for line in text.splitlines():
        m = ROW_RE.search(line)
        if not m:
            continue
        year, month, bracket, subject, number, rest = m.groups()
        code = norm(f"{subject} {number}")
        if bracket:
            credit.append(code)
            continue
        grade = GRADE_RE.search(rest)
        if grade and (grade.group(2).startswith("W") or grade.group(2) in NOT_PASSED
                      or (float(grade.group(1)) == 0 and grade.group(2) != "In Progress")):
            continue
        term = (int(year), ORDER[SEASON[month]])
        terms.setdefault(term, [])
        if code not in terms[term]:
            terms[term].append(code)
        if grade and grade.group(2) == "In Progress":
            current.add(term)
    lines = [f"{CREDIT}: {', '.join(dict.fromkeys(credit))}"] if credit else []
    for (year, i), codes in sorted(terms.items()):
        lines.append(f"{list(ORDER)[i]} {year}{' (in progress)' if (year, i) in current else ''}: {', '.join(codes)}")
    units = UNITS_RE.search(text)
    return "\n".join(lines), float(units.group(1)) if units else None
