"""HTML builders for the DegreePath UI; no Streamlit imports."""

import os
from html import escape

from ui.formatting import BADGE_TONE, format_units, humanize_missing


def load_styles():
    with open(os.path.join(os.path.dirname(__file__), "styles.css"), encoding="utf-8") as f:
        return f"<style>\n{f.read().strip()}\n</style>"


STYLE = load_styles()


def badge_html(text, label_key=None):
    tone = BADGE_TONE.get(label_key or text, "gray")
    return f'<span class="dp-badge dp-badge--{tone}">{escape(text)}</span>'


def offering_legend_html():
    return (
        '<div class="dp-legend">'
        '<span>Offering likelihood:</span>'
        f'{badge_html("Scheduled / High", "High")}'
        f'{badge_html("Medium", "Medium")}'
        f'{badge_html("Low / Not scheduled", "Low")}'
        f'{badge_html("No data (<3 quarters)", "No data")}'
        '</div>'
    )


def render_requirements_html(results):
    rows = []
    for r in results:
        status = badge_html("Done", "High") if r.satisfied else badge_html("Missing", "Medium")
        detail = ", ".join(r.used) if r.satisfied else humanize_missing(r.missing)
        rows.append(
            '<div class="dp-req-row">'
            '<div class="dp-req-top">'
            f'<span class="dp-req-name">{escape(r.name)}</span>'
            f'{status}'
            '</div>'
            f'<div class="dp-req-detail">{escape(detail)}</div>'
            '</div>'
        )
    return f'<div class="dp-req-list">{"".join(rows)}</div>'


def render_verdict_html(report, offering_summary, clash_info=None):
    clashes = (clash_info or {}).get("clashes") or []
    unchecked = (clash_info or {}).get("unchecked") or []
    checked_courses = (clash_info or {}).get("checked_courses", 0)
    passed = not report.problems and not clashes
    cls = "dp-verdict--pass" if passed else "dp-verdict--fail"
    if passed:
        title = (
            "Verified against 2026-27 catalog rules & class times"
            if checked_courses > 0
            else "Verified against 2026-27 catalog rules"
        )
    elif report.problems and clashes:
        title = (
            f"{len(report.problems)} rule problem{'' if len(report.problems) == 1 else 's'} & "
            f"{len(clashes)} time clash{'' if len(clashes) == 1 else 'es'} — review before enrolling"
        )
    elif clashes:
        title = f"{len(clashes)} class time clash{'' if len(clashes) == 1 else 'es'} found — review before enrolling"
    else:
        title = f"{len(report.problems)} rule problem{'' if len(report.problems) == 1 else 's'} found — review before enrolling"
    why_texts = [p.why for p in report.problems]
    checks = [
        ("Catalog courses", not any("not in catalog" in w for w in why_texts)),
        ("Prerequisites met", not any("prerequisites" in w for w in why_texts)),
        ("No repeats", not any("already taken" in w or "no credit" in w for w in why_texts)),
        ("Within 19-unit cap", not any("unit cap" in w for w in why_texts)),
        ("Requested quarters", not any(w.startswith("quarter ") for w in why_texts)),
    ]
    if clash_info is not None and (clashes or checked_courses > 0):
        checks.append(("No time clashes", not clashes))
    pills = "".join(
        f'<span class="dp-check-pill {"dp-check-pill--ok" if ok else "dp-check-pill--bad"}">'
        f'{escape(label)}</span>'
        for label, ok in checks
    )
    prob_list = ""
    all_issues = [str(p) for p in report.problems] + list(clashes)
    if all_issues:
        items = "".join(f"<li>{escape(issue)}</li>" for issue in all_issues)
        prob_list = f'<ul class="dp-verdict-list">{items}</ul>'
    sub = f'<div class="dp-verdict-sub"><strong>Offering confidence:</strong> {escape(offering_summary)}</div>' if offering_summary else ""
    times_note = ""
    if clash_info is not None:
        if unchecked:
            times_note = (
                '<div class="dp-verdict-note"><strong>Class times not checked:</strong> '
                f'{escape(" ".join(unchecked))} Confirm sections and GEs in Schedule Builder.</div>'
            )
        elif checked_courses > 0:
            times_note = (
                '<div class="dp-verdict-note">Class times checked against published UC Davis schedules '
                '(GE slots aren\'t checked).</div>'
            )
    parts = [
        f'<div class="dp-verdict {cls}">'
        f'<div class="dp-verdict-head"><span>{escape(title)}</span></div>'
        f'<div class="dp-verdict-checks">{pills}</div>'
        f'{prob_list}{sub}{times_note}'
        '</div>'
    ]
    if report.warnings:
        items = "".join(f"<li>{escape(str(w))} — check Schedule Builder before registering.</li>" for w in report.warnings)
        parts.append(
            '<div class="dp-warn-box">'
            '<strong>Offering warnings</strong>'
            f'<ul>{items}</ul>'
            '</div>'
        )
    return "".join(parts)


def render_quarter_cards_html(cards):
    blocks = []
    for q in cards:
        units_txt = f"{q['total_units']:g} units" + (" (est.)" if q["ge_slots"] else "")
        cap_html = f'<div class="dp-qcard-cap">{escape(q["cap_note"])}</div>' if q["cap_note"] else ""
        clash_html = "".join(
            f'<div class="dp-qcard-cap dp-qcard-cap--err">Time clash: {escape(msg)}</div>'
            for msg in q.get("clashes") or ()
        )
        row_html = []
        for c in q["rows"]:
            flag_html = "".join(
                f'<div class="dp-course-flag{" dp-course-flag--err" if kind == "err" else ""}">{escape(msg)}</div>'
                for kind, msg in c["flags"]
            )
            row_html.append(
                '<div class="dp-course-row">'
                '<div class="dp-course-top">'
                f'<span class="dp-course-code">{escape(c["code"])}</span>'
                f'<span class="dp-course-units">{escape(c["units_display"])}</span>'
                '</div>'
                f'<div class="dp-course-title">{escape(c["title"])}</div>'
                '<div class="dp-course-meta">'
                f'<span class="dp-course-req">{escape(c["req"])}</span>'
                f'{badge_html(c["offering"])}'
                '</div>'
                f'{flag_html}'
                '</div>'
            )
        for _ in range(q["ge_slots"]):
            row_html.append(
                '<div class="dp-course-row dp-course-row--ge">'
                '<div class="dp-course-top">'
                '<span class="dp-course-code">GE course (your choice)</span>'
                '<span class="dp-course-units">~4 units</span>'
                '</div>'
                '<div class="dp-course-req">General Education slot — pick any course that fills your remaining GEs</div>'
                '</div>'
            )
        blocks.append(
            '<section class="dp-qcard">'
            f'<div class="dp-qcard-head"><h3>{escape(q["term"])}</h3>'
            f'<span class="dp-qcard-units">{escape(units_txt)}</span></div>'
            f'{cap_html}{clash_html}'
            f'{"".join(row_html)}'
            '</section>'
        )
    return f'<div class="dp-quarters">{"".join(blocks)}</div>'


def render_elective_card_html(course_row, req_label, reason, offering_labels_dict):
    r = course_row
    badge_row = "".join(badge_html(f"{t}: {v}", v) for t, v in offering_labels_dict.items())
    return (
        '<div class="dp-elective-head">'
        f'<span class="dp-elective-code">{escape(r["code"])}</span>'
        f'<span class="dp-elective-units">{escape(format_units(r["units"]))}</span>'
        '</div>'
        f'<div class="dp-elective-title">{escape(r["title"])}</div>'
        f'<div class="dp-elective-req">Counts toward: {escape(req_label)}</div>'
        f'<div class="dp-elective-why">{escape(reason)}</div>'
        f'<div class="dp-badges-row">{badge_row}</div>'
        '<div class="dp-pick-state">✓ Added to your plan</div>'
    )


def render_after_plan_html(report):
    after_met = sum(x.satisfied for x in report.results)
    still_missing = [f"{x.name} ({humanize_missing(x.missing)})" for x in report.results if not x.satisfied]
    proj_txt = (
        f" · Projected total: {report.total_units:g} of 180 units"
        if report.total_units is not None
        else ""
    )
    rem_html = (
        f'<div class="dp-after-muted">Still remaining: {escape("; ".join(still_missing))}</div>'
        if still_missing
        else '<div class="dp-after-muted">All major requirements covered by this plan.</div>'
    )
    return (
        '<div class="dp-after">'
        f'<strong>After this plan:</strong> {after_met} of {len(report.results)} major requirements covered'
        f'{escape(proj_txt)}'
        f'{rem_html}'
        '</div>'
    )


def render_eval_cards_html():
    return (
        '<div class="dp-eval-list">'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Rule checker &amp; record parser (checker.py, oasis.py)</span>'
        '<span class="dp-eval-stat">Deterministic · 2026-27 catalog</span></div>'
        '<div class="dp-eval-desc">Audits requirement trees, evaluates tri-state prerequisites, and flags unknown codes, repeats, and quarters over the 19-unit cap.</div>'
        '</div>'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Class meeting times &amp; clash checker (class_times.py)</span>'
        '<span class="dp-eval-stat">Deterministic · Winter &amp; Spring 2027</span></div>'
        '<div class="dp-eval-desc">Passes compact UC Davis Class Search meeting times into the planner and runs a backtracking section solver to verify no quarter has unavoidable overlaps.</div>'
        '</div>'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Course-ranking random forest (ml/ranker.py)</span>'
        '<span class="dp-eval-stat">0.73 Recall@10 (vs 0.56 rules, 0.42 popularity)</span></div>'
        '<div class="dp-eval-desc">15 features over 11 anonymous UC Davis histories (leave-one-student-out; 95% bootstrap gain +0.07 to +0.29).</div>'
        '</div>'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Interest matching (ml/interests.py)</span>'
        '<span class="dp-eval-stat">TF-IDF unigrams &amp; bigrams</span></div>'
        '<div class="dp-eval-desc">Scores elective titles and descriptions against selected topic tiles, post-graduation goal, and free text.</div>'
        '</div>'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Offering random forest (ml/offering.py)</span>'
        '<span class="dp-eval-stat">80.3% accuracy · 0.862 AUC (vs 71.2% rule)</span></div>'
        '<div class="dp-eval-desc">Predicts offering likelihood from Cattlelog history; the published Winter 2027 schedule overrides it where complete.</div>'
        '</div>'
        '<div class="dp-eval-row">'
        '<div class="dp-eval-top"><span class="dp-eval-name">Planner (planner.py · Claude Haiku 5.5)</span>'
        '<span class="dp-eval-stat">0 problems in 27 plans · 13.7/14 red-team · ~$0.01/plan</span></div>'
        '<div class="dp-eval-desc">Streams via SSE with ephemeral prompt caching; Gemini 3 Flash acts as the free-tier fallback (4 prerequisite errors across 15 scored plans).</div>'
        '</div>'
        '</div>'
    )
