"""Class meeting times from the UC Davis Class Search Tool, and a clash check for planned quarters.

Build the times file (redo it when the schedule changes):
  1. On https://registrar-apps.ucdavis.edu/courses/search/ pick a term and a subject area, click Search,
     select everything on the page (Ctrl/Cmd+A), copy, and paste it into a text file in
     data/class_times/raw/. Start the file name with the term, for example "Winter 2027 ECS.txt".
  2. python3 class_times.py        writes data/class_times_2026-27.json and prints a summary

In code:
  from class_times import load_times, find_clashes, render_times
  times = load_times()
  find_clashes(plan, times)        # plan = {"Winter 2027": ["ECS 150", ...]}, as planner.parse_plan returns
  render_times(codes, terms, times)  # text listing the meeting times of these courses, for the plan prompt

A course's section (A01, 001, ...) is one registration choice: the student gets all of its meetings, usually a
lecture shared by every section plus that section's own discussion or lab. Two courses clash in a quarter only if
no choice of sections lets all the planned courses fit without overlapping.
"""
from collections import Counter
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "class_times", "raw")
OUT = os.path.join(ROOT, "data", "class_times_2026-27.json")
TERM_RE = re.compile(r"^(Winter|Spring|Summer|Fall) \d{4}")
ROW_RE = re.compile(r"^(?:(\d{1,2}):(\d{2}) - (\d{1,2}):(\d{2}) (AM|PM), ([MTWRFS]+)|TBA)\t+([A-Z]{2,4} \d{3}[A-Z]{0,2})\s*$")
DAY_NAMES = {"M": "Mon", "T": "Tue", "W": "Wed", "R": "Thu", "F": "Fri", "S": "Sat"}
DAY_ORDER = {d: i for i, d in enumerate("MTWRFS")}


def _clock(h, m, meridiem):
    """Minutes after midnight for an hour and minute in a given half of the day."""
    h, m = int(h), int(m)
    return (h % 12 + (12 if meridiem == "PM" else 0)) * 60 + m


def _span(h1, m1, h2, m2, meridiem):
    """The tool writes AM/PM only after the end time ("11:00 - 1:50 PM"), so the start takes the end's half of the
    day unless that would put it after the end."""
    end = _clock(h2, m2, meridiem)
    start = _clock(h1, m1, meridiem)
    if start > end:
        start -= 12 * 60
    return start, end


def parse_paste(text):
    """{course: {section: [{"days": "MWF", "start": 660, "end": 710}, ...]}} from one copied results page."""
    lines = [l.rstrip("\r") for l in text.splitlines()]
    out = {}
    for i, line in enumerate(lines):
        m = ROW_RE.match(line.strip("\n"))
        if not m:
            continue
        course = m.group(7)
        section = lines[i + 1].strip() if i + 1 < len(lines) else "-"
        meetings = out.setdefault(course, {}).setdefault(section, [])
        if m.group(1):  # "TBA" rows have no time to check
            start, end = _span(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))
            meeting = {"days": m.group(6), "start": start, "end": end}
            if meeting not in meetings:
                meetings.append(meeting)
    return out


def build(raw=RAW, out=OUT):
    """Read every pasted file in data/class_times/raw/ and write the combined times file."""
    times = {}
    for name in sorted(os.listdir(raw)):
        if not name.endswith(".txt"):
            continue
        term = TERM_RE.match(name)
        if not term:
            print(f"Skipped {name}: the file name must start with the term, like 'Winter 2027 ECS.txt'")
            continue
        with open(os.path.join(raw, name), encoding="utf-8") as f:
            for course, sections in parse_paste(f.read()).items():
                times.setdefault(term.group(0), {}).setdefault(course, {}).update(sections)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"source": "UC Davis Class Search Tool (registrar-apps.ucdavis.edu/courses/search), copied by hand",
                   "times": times}, f, indent=1, sort_keys=True)
    return times


def load_times(path=OUT):
    """{term: {course: {section: [meetings]}}}, or {} if the times file hasn't been built."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)["times"]


def _fmt_time(minutes):
    h, m = divmod(minutes, 60)
    return f"{(h - 1) % 12 + 1}:{m:02d} {'AM' if h < 12 else 'PM'}"


def describe(meetings):
    return ", ".join(f"{m['days']} {_fmt_time(m['start'])}-{_fmt_time(m['end'])}" for m in meetings) or "time TBA"


def _overlap(a, b):
    return bool(set(a["days"]) & set(b["days"])) and a["start"] < b["end"] and b["start"] < a["end"]


def _fits(x, y):
    """True if no meeting of section x overlaps a meeting of section y."""
    return not any(_overlap(a, b) for a in x for b in y)


def _meeting_key(m):
    return (-len(m["days"]), tuple(DAY_ORDER.get(d, 9) for d in m["days"]), m["start"], m["end"])


def _options(sections):
    """The distinct timed meeting sets a student could pick for one course."""
    out = []
    for meetings in sections.values():
        if meetings:
            canon = sorted(meetings, key=_meeting_key)
            if canon not in out:
                out.append(canon)
    return out


def _choose(options, picked=()):
    """One section per course with no overlaps (backtracking), or None if none exists."""
    if len(picked) == len(options):
        return list(picked)
    for option in options[len(picked)]:
        if all(_fits(option, p) for p in picked):
            found = _choose(options, picked + (option,))
            if found:
                return found
    return None


def find_clashes(plan, times):
    """{"clashes": [message, ...], "unchecked": [message, ...]} for a plan {term: [course codes]}."""
    clashes, unchecked = [], []
    for term, codes in plan.items():
        if term not in times:
            unchecked.append(f"{term}: no class times on file yet, so this quarter wasn't checked for clashes.")
            continue
        known = [c for c in dict.fromkeys(codes) if _options(times[term].get(c, {}))]
        missing = [c for c in dict.fromkeys(codes) if c not in known]
        if missing:
            unchecked.append(f"{term}: no published meeting times for {', '.join(missing)}.")
        options = [_options(times[term][c]) for c in known]
        if _choose(options) is not None:
            continue
        pairs = [(a, b) for i, a in enumerate(known) for b in known[i + 1:]
                 if not any(_fits(x, y) for x in _options(times[term][a]) for y in _options(times[term][b]))]
        for a, b in pairs:
            clashes.append(f"{term}: {a} ({describe(_options(times[term][a])[0])}) and {b} "
                           f"({describe(_options(times[term][b])[0])}) overlap in every section.")
        if not pairs:
            clashes.append(f"{term}: {', '.join(known)} can't all fit together; every mix of sections has an overlap.")
    return {"clashes": clashes, "unchecked": unchecked}


def _format_group(group, limit=12):
    if len(group) == 1:
        return describe(group[0])
    shared = [m for m in group[0] if all(m in o for o in group)]
    extras = sorted([[m for m in o if m not in shared] for o in group],
                    key=lambda ms: tuple(_meeting_key(m) for m in ms))
    rest = list(dict.fromkeys(describe(e) if e else "no extra meeting" for e in extras))
    text = describe(shared)
    if len(rest) == 1:
        return text if rest[0] == "no extra meeting" else f"{text}, {rest[0]}"
    more = f" | ...{len(rest) - limit} more" if len(rest) > limit else ""
    return f"{text}, plus one of: " + " | ".join(rest[:limit]) + more


def _compact(sections, limit=12):
    """One course's times in a short form, grouped by shared lecture so multi-lecture courses keep every lecture.
    For example "MWF 11:00 AM-11:50 AM, plus one of: F 12:10 PM-1:00 PM | F 1:10 PM-2:00 PM"."""
    options = _options(sections)
    if not options:
        return ""
    if len(options) == 1:
        return describe(options[0])
    remaining = list(options)
    groups = []
    while remaining:
        counts = Counter(k for o in remaining for k in {_meeting_key(m) for m in o})
        best_key, best_n = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_n < 2:
            remaining.sort(key=lambda o: tuple(_meeting_key(m) for m in o))
            groups.extend([o] for o in remaining)
            break
        group = [o for o in remaining if any(_meeting_key(m) == best_key for m in o)]
        remaining = [o for o in remaining if o not in group]
        groups.append(group)
    parts = [_format_group(g, limit) for g in groups]
    if len(parts) == 1:
        return parts[0]
    if all(len(g) == 1 for g in groups):
        more = f" | ...{len(parts) - limit} more" if len(parts) > limit else ""
        return "one of: " + " | ".join(parts[:limit]) + more
    return "one of: " + " ; ".join(f"({p})" if len(g) > 1 else p for g, p in zip(groups, parts))


def render_times(codes, terms, times):
    """Meeting times of these courses in these quarters, one short line per course, for the plan prompt."""
    lines = []
    for term in terms:
        for code in dict.fromkeys(codes):
            text = _compact(times.get(term, {}).get(code, {}))
            if text:
                lines.append(f"{code}, {term}: {text}")
    if not lines:
        return ""
    return ("Class meeting times (from the UC Davis Class Search Tool). Where a course says \"one of:\","
            " the student picks one option:\n" + "\n".join(lines))


if __name__ == "__main__":
    built = build()
    for term, courses in sorted(built.items()):
        timed = sum(1 for c in courses.values() if _options(c))
        print(f"{term}: {len(courses)} courses, {timed} with meeting times")
    print(f"Wrote {os.path.relpath(OUT, ROOT)}")
    sys.exit(0 if built else 1)
