"""Pure formatting and plan logic shared by the DegreePath UI; no Streamlit imports."""

import math
import re
from datetime import date

import planner as P
from checker import FULL_TIME, ORDER, PASS_ONE, PASS_TWO, chronological, history_courses, norm, prereq_met, quarter
from class_times import find_clashes
from ml.ranker import fits, is_pick

MAJORS = {
    "cs": "Computer Science B.S.",
    "npb": "Neurobiology, Physiology, and Behavior B.S.",
    "ds": "Data Science B.S. or Statistics B.S. (Statistical Data Science track)",
}
MODELS = {
    "haiku-5.5": "Claude Haiku 5.5",
    "gemini-3-flash": "Gemini 3 Flash (free tier: 20 plans/day)",
}
REF_RE = re.compile(r"\[((?:REQ|POL)-\d+(?:\s*,\s*(?:REQ|POL)-\d+)*)\]")
EXAMPLE = """AP/IB/transfer credit: MAT 021A, MAT 021B
Fall 2025: ECS 036A, MAT 021C, UWP 001
Winter 2026: ECS 036B, ECS 020, MAT 022A
Fall 2026 (in progress): ECS 036C, STA 032"""
SORT_MODES = {
    "Readiness first": 0.15,
    "Balanced": 0.5,
    "Interests first": 0.85,
}
DEFAULT_CARDS = 4
WORKLOAD = {"Lighter": (2, 2), "Normal": (3, 1), "Heavier": (4, 0)}
WORKLOAD_LABELS = {
    "Lighter": "Lighter (2 major + 2 GE)",
    "Normal": "Normal (3 major + 1 GE)",
    "Heavier": "Heavier (4 major)",
}
BADGE_TONE = {
    "Scheduled": "green",
    "High": "green",
    "Medium": "amber",
    "Low": "red",
    "Not scheduled": "red",
    "No data": "gray",
}


def next_quarters(after, n=6):
    year, i = after
    out = []
    while len(out) < n:
        i += 1
        if i > 3:
            year, i = year + 1, 0
        if i != ORDER["Summer"]:
            out.append(f"{list(ORDER)[i]} {year}")
    return out


def parse_record(text):
    terms, bad = [], []
    for line in filter(str.strip, text.splitlines()):
        label, sep, codes = line.partition(":")
        if not sep or not (quarter(label) or "credit" in label.lower()):
            bad.append(line.strip())
            continue
        term = {
            "term": re.sub(r"\s*\(in progress\)", "", label, flags=re.I).strip(),
            "courses": [norm(c) for c in re.split(r"[,;]", codes) if c.strip()],
        }
        if "in progress" in label.lower():
            term["status"] = "in progress"
        terms.append(term)
    return terms, bad


def ge_mix(plan_terms, ge_units, quarters_left, workload):
    """How many major courses and GE slots each planned quarter gets, as {term: (major, ge)}."""
    ordered = sorted(plan_terms, key=lambda t: quarter(t) or (0, 0))
    major, ge = WORKLOAD[workload]
    if ge_units is None:
        return {t: (major, ge) for t in ordered}
    left = math.ceil(ge_units / 4)
    pace = math.ceil(left / max(quarters_left, 1))
    mix = {}
    for t in ordered:
        n = min(max(ge, pace), left, 2)
        mix[t] = (4 - n, n) if n else (3 if workload == "Lighter" else 4, 0)
        left -= n
    return mix


def example_label(chk, h):
    """Human-readable label for an anonymous example student."""
    done, cur = history_courses(h)
    res = chk.audit(done | cur, h.get("track"))
    met, total = sum(r.satisfied for r in res), len(res)
    parts = []
    if h.get("track"):
        track = h["track"].replace("Statistics B.S. (Statistical Data Science track)", "Stats (Data Science)")
        parts.append(track)
    prefix = "Transfer, " if h.get("transfer_student") else ""
    parts.append(f"{prefix}entered {h['entered']}" if h.get("entered") else "Example student")
    status = f"{met} of {total} reqs met" + (" (complete)" if met == total else "")
    return f"{' · '.join(parts)} — {status}"


def course_requirement_label(chk, code, track, missing_ids=None):
    """Plain-English requirement name(s) that `code` satisfies on `track`."""
    for ids in (missing_ids, None):
        fixed, picks = [], []
        for r in chk.requirements:
            check = chk._on_track(r["check"], track)
            if check is None:
                continue
            if ids is not None and r["id"] not in ids:
                continue
            if fits(check, code, track):
                (picks if is_pick(check, track) else fixed).append(r["name"])
        matched = fixed or picks
        if matched:
            return ", ".join(dict.fromkeys(matched))
    return "Additional elective / prerequisite"


def clean_elective_reason(r):
    if r.get("because"):
        return r["because"]
    parts = [p.strip() for p in (r.get("why") or "").split(";") if p.strip() and p.strip().lower() != "counts toward a missing elective"]
    return "; ".join(parts).capitalize() if parts else "Eligible based on your completed courses"


def format_units(raw):
    raw = str(raw or "").strip()
    if not raw:
        return "units TBD"
    if "-" in raw:
        return f"{raw.replace('-', '–')} units (varies)"
    return f"{raw} unit" if raw == "1" else f"{raw} units"


def humanize_missing(text):
    return re.sub(r"\s*\|\s*", " or ", text or "")


def humanize_refs(text, chk):
    """Replace internal [REQ-n] and [POL-n] IDs with plain names and strip raw JSON blocks."""
    cleaned = re.sub(r"```json\s*\{.*?\}\s*```", "", text, flags=re.S).strip()
    lookup = {r["id"]: r["name"] for r in chk.requirements}
    lookup.update({p["id"]: p["title"] for p in chk.data.get("policies", [])})

    def repl(match):
        ids = [i.strip() for i in match.group(1).split(",")]
        names = [lookup.get(i, i) for i in ids]
        return f"({', '.join(names)})"

    return REF_RE.sub(repl, cleaned)


def candidate_time_codes(chk, hist, ranked, chosen):
    """Scoped untaken course codes to include in the meeting-times prompt block."""
    done, current = history_courses(hist)
    taken = done | current
    codes = [r["code"] for r in (ranked or [])] + list(chosen or [])
    track = hist.get("track")
    missing_ids = {r.id for r in chk.audit(taken, track) if not r.satisfied}
    for r in chk.requirements:
        if r["id"] not in missing_ids:
            continue
        check = chk._on_track(r["check"], track)
        if check is None or is_pick(check, track):
            continue
        for c in r.get("courses") or ():
            nc = norm(c)
            if nc not in taken:
                codes.append(nc)
    if not ranked:
        for c in chk.data.get("courses") or ():
            nc = norm(c["code"])
            if nc not in taken:
                codes.append(nc)
    return list(dict.fromkeys(norm(c) for c in codes))


def evaluate_clashes(plan, times):
    """Run deterministic meeting-time clash check and count planned courses with published times."""
    res = find_clashes(plan, times)
    checked = 0
    total = 0
    for term, codes in plan.items():
        term_times = times.get(term, {})
        for code in dict.fromkeys(codes):
            total += 1
            if any(term_times.get(code, {}).values()):
                checked += 1
    return {
        "clashes": res["clashes"],
        "unchecked": res["unchecked"],
        "checked_courses": checked,
        "total_courses": total,
    }


def variant_label(name, term_count):
    if name == "Plan A":
        return "Plan A · Best fit"
    if name == "Plan B":
        return "Plan B · Alt electives"
    if name == "Plan C":
        return "Plan C · Alt mix" if term_count < 2 else "Plan C · Alt order"
    return name


def merge_alternative_results(existing_variants, alt_results, term_count):
    """Deduplicate completed alternative plans against existing variants. Returns (variants, errors, skipped_dups)."""
    merged = dict(existing_variants)
    seen_sigs = set()
    for entry in merged.values():
        sig = P.plan_signature(P.parse_plan(entry["reply"])) if entry.get("reply") else None
        if sig is not None:
            seen_sigs.add(sig)
    errors = []
    skipped_dups = 0
    for name, item in alt_results.items():
        if item.get("error") or not item.get("reply"):
            errors.append(f"{name}: {item.get('error') or 'no reply returned'}")
            continue
        sig = P.plan_signature(P.parse_plan(item["reply"]))
        if sig is not None and sig in seen_sigs:
            skipped_dups += 1
            continue
        if sig is not None:
            seen_sigs.add(sig)
        merged[name] = {
            "label": variant_label(name, term_count),
            "reply": item["reply"],
            "usage": item["usage"],
            "model": item["used_model"],
            "error": None,
        }
    return merged, errors, skipped_dups


def build_plan_cards_data(chk, hist, plan, mix, offering, report, clash_info=None):
    """Structured per-quarter data for both quarter cards and the advisor download."""
    done, current = history_courses(hist)
    running_done = set(done | current)
    track = hist.get("track")
    before_missing = {r.id for r in chk.audit(running_done, track) if not r.satisfied}
    prob_map = {}
    for p in report.problems:
        if p.code:
            prob_map.setdefault((p.term, norm(p.code)), []).append(p.why)
    warn_map = {}
    for w in report.warnings:
        if w.code:
            warn_map.setdefault((w.term, norm(w.code)), []).append(w.why)
    all_clashes = (clash_info or {}).get("clashes") or []

    cards = []
    for term, raw_codes in chronological(plan):
        codes = [norm(c) for c in raw_codes]
        rows = []
        for code in codes:
            course = chk.courses.get(code)
            units_str = course["units"] if course else "?"
            title = course["title"] if course else "Not found in 2026-27 catalog"
            req_name = course_requirement_label(chk, code, track, before_missing) if course else "Unrecognized code"
            off_label = offering.predict(course or {"code": code}, term)["label"]
            met = prereq_met(course.get("prerequisites", ""), running_done, codes) if course else None
            flags = []
            for reason in prob_map.get((term, code), []):
                flags.append(("err", reason.capitalize()))
            if course and met is None and not prob_map.get((term, code)):
                flags.append(("warn", "Confirm non-course prerequisites in catalog"))
            for reason in warn_map.get((term, code), []):
                flags.append(("warn", "Not offered in this season recently — check Schedule Builder"))
            rows.append({
                "code": code,
                "title": title,
                "units_display": format_units(units_str),
                "req": req_name,
                "offering": off_label,
                "flags": flags,
            })
        ge_slots = (mix or {}).get(term, (0, 0))[1]
        total_units = report.term_units.get(term, 0.0)
        cap_note = None
        if total_units > PASS_TWO:
            cap_note = "Over the 19-unit registration cap"
        elif total_units > PASS_ONE:
            cap_note = "Over 17 units — add the last course in Pass Two"
        elif total_units < FULL_TIME:
            cap_note = "Under 12 units (minimum for full-time status)"
        term_clashes = [msg.removeprefix(f"{term}: ") for msg in all_clashes if msg.startswith(f"{term}:")]
        cards.append({
            "term": term,
            "rows": rows,
            "ge_slots": ge_slots,
            "total_units": total_units,
            "cap_note": cap_note,
            "clashes": term_clashes,
        })
        running_done |= set(codes)
    return cards


def build_advisor_export(major_name, hist, cards, report, offering_summary, clash_info=None, variant_label_txt=None):
    """Plain-text summary ready to save, print, or email to an academic advisor."""
    header = f"DegreePath Plan ({variant_label_txt}) — {major_name}" if variant_label_txt else f"DegreePath Plan — {major_name}"
    lines = [
        header,
        f"Generated {date.today().isoformat()} from the 2026-27 UC Davis General Catalog",
    ]
    if hist.get("track"):
        lines.append(f"Track: {hist['track']}")
    lines += [
        "",
        "IMPORTANT: DegreePath is a planning aid, not an official degree audit.",
        "Please confirm prerequisites, GE requirements, and course availability with your advisor.",
        "",
        "RULE CHECK",
        "----------",
    ]
    if not report.problems:
        lines.append("PASS — No rule problems found (every course is in the 2026-27 catalog, prerequisites met, no repeats, within 19-unit cap).")
    else:
        lines.append(f"PROBLEMS FOUND ({len(report.problems)}):")
        for p in report.problems:
            lines.append(f"  - {p}")
    if clash_info is not None:
        if clash_info.get("clashes"):
            lines.append(f"TIME CLASHES FOUND ({len(clash_info['clashes'])}):")
            for msg in clash_info["clashes"]:
                lines.append(f"  - {msg}")
        elif clash_info.get("checked_courses", 0) > 0:
            lines.append("CLASS TIMES: PASS — No meeting-time clashes found among checked courses.")
        for note in clash_info.get("unchecked") or ():
            lines.append(f"  Note: {note}")
    if report.warnings:
        lines.append("Offering warnings (check Schedule Builder):")
        for w in report.warnings:
            lines.append(f"  - {w}")
    if offering_summary:
        lines.append(f"Offering confidence: {offering_summary}")

    lines += ["", "PLANNED QUARTERS", "----------------"]
    for q in cards:
        u = f"{q['total_units']:g} units" + (" (est., includes GEs)" if q["ge_slots"] else "")
        lines.append(f"\n{q['term']} ({u})")
        if q["cap_note"]:
            lines.append(f"  Note: {q['cap_note']}")
        for msg in q.get("clashes") or ():
            lines.append(f"  ! Time clash: {msg}")
        for c in q["rows"]:
            lines.append(f"  * {c['code']} — {c['title']} ({c['units_display']})")
            lines.append(f"    Requirement: {c['req']} | Offering: {c['offering']}")
            for _, msg in c["flags"]:
                lines.append(f"    ! {msg}")
        for _ in range(q["ge_slots"]):
            lines.append("  * GE course (your choice) (~4 units)")

    after_met = sum(r.satisfied for r in report.results)
    still_missing = [f"{r.name}: {humanize_missing(r.missing)}" for r in report.results if not r.satisfied]
    lines += [
        "",
        "PROGRESS AFTER THIS PLAN",
        "------------------------",
        f"Major requirements covered: {after_met} of {len(report.results)}",
    ]
    if report.total_units is not None:
        lines.append(f"Projected total units: {report.total_units:g} of 180 needed (excluding unplanned GEs)")
    if still_missing:
        lines.append("Still remaining:")
        for item in still_missing:
            lines.append(f"  - {item}")
    else:
        lines.append("All major requirements covered.")

    if hist.get("terms"):
        lines += ["", "COURSE RECORD USED", "------------------", *P.term_lines(hist)]
    if hist.get("notes"):
        lines += ["Notes: " + "; ".join(hist["notes"])]
    return "\n".join(lines) + "\n"
