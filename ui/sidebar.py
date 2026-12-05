"""Sidebar step list and requirement tree for the DegreePath UI."""

import os
import re
from html import escape

import streamlit as st

from checker import norm


def _plural_missing(text):
    """Checker text like "2 more Track-Specific Depth Elective(s)" -> "2 more track-specific depth electives"."""
    def fix(m):
        n, noun = int(m.group(1)), m.group(2)
        return f"{n} more {noun}{'' if n == 1 else 's'}"
    return re.sub(r"(\d+) more ([^;]*?)\(s\)", fix, text)


def _describe_option(node):
    """Short label for one option of an "any", e.g. "PHY 007A–C" or "BIS 102 + BIS 103"."""
    if isinstance(node, str):
        return norm(node)
    parts = node.get("all") if isinstance(node, dict) else None
    if parts and all(isinstance(p, str) for p in parts):
        codes = [norm(p) for p in parts]
        stem = os.path.commonprefix(codes)
        if len(codes) > 2 and len(stem) >= len(codes[0]) - 1:
            return f"{codes[0]}–{codes[-1][len(stem):]}"
        return " + ".join(codes)
    return None


def requirement_slots(chk, node, done, current, track, result=None, elsewhere=frozenset()):
    """Flatten one requirement's check into (label, state) rows; state is "done", "now" or "todo".

    A single course is one row. "all" lists every part. "any" shows the option the student took, or one
    row naming the options. A pick list ("pick N from ...") shows the courses counted toward it plus one row
    per thing still missing, using the audit's own result when it is the whole requirement. `elsewhere` holds
    courses another requirement already counts, so a course is never shown under two requirements.
    """
    taken = (done | current) - elsewhere

    def state(code):
        return "done" if code in done else "now" if code in current else "todo"

    def again(n):
        return requirement_slots(chk, n, done, current, track, elsewhere=elsewhere)

    if node is None:
        return []
    if isinstance(node, str):
        code = norm(node)
        return [(code, state(code))]
    if "by_track" in node:
        return again(chk._on_track(node, track))
    if "all" in node:
        return [row for n in node["all"] for row in again(n)]
    if "any" in node:
        options = node["any"]
        for n in options:
            if chk._eval(n, taken, set(), track).satisfied:
                return again(n)
        if all(isinstance(n, str) for n in options):
            codes = [norm(n) for n in options]
            if len(codes) <= 3:
                label = codes[0] if len(codes) == 1 else ", ".join(codes[:-1]) + " or " + codes[-1]
            else:
                label = f"1 of {len(codes)} options, e.g. {codes[0]}"
            return [(label, "todo")]
        # Options that are themselves groups (an emphasis area, a course series): show the one with most progress
        evals = [(chk._eval(n, taken, set(), track), n) for n in options]
        best, node_best = max(evals, key=lambda e: len(e[0].used))
        if best.used:
            return again(node_best)
        labels = [_describe_option(n) for n in options]
        if len(options) <= 3 and all(labels):
            return [(" or ".join(labels), "todo")]
        return [(f"Choose 1 of {len(options)} options (see the catalog)", "todo")]
    outcome = result or chk._eval(node, taken, set(), track)
    rows = [(c, state(c)) for c in outcome.used]
    if not outcome.satisfied and outcome.missing:
        for part in _plural_missing(outcome.missing).split("; "):
            rows.append((part[0].upper() + part[1:], "todo"))
    return rows


def requirement_groups(chk, results, done, current, track):
    """[(section, [(name, satisfied, rows)])] in catalog order, for the sidebar's course list."""
    by_id = {r.id: r for r in results}
    sections = {}
    for req in chk.requirements:
        res = by_id.get(req["id"])
        if res is None:
            continue
        check = chk._on_track(req["check"], track)
        whole = res if isinstance(check, dict) and ("pick" in check or "pick_sets" in check) else None
        elsewhere = frozenset(c for r in results if r.id != res.id for c in r.used)
        rows = requirement_slots(chk, check, done, current, track, whole, elsewhere)
        name = re.sub(r"\s*\([^)]*only\)", "", res.name)
        sections.setdefault(req.get("section") or "Requirements", []).append((name, res.satisfied, rows))
    return list(sections.items())


def render_side_groups(groups):
    marks = {"done": "✓", "now": "◐", "todo": ""}
    out = ['<div class="dp-side-finished"><div class="dp-side-stat-label">Your requirements</div>']
    for section, reqs in groups:
        out.append(f'<div class="dp-side-section">{escape(section)}</div>')
        for name, satisfied, rows in reqs:
            have = sum(state == "done" for _, state in rows)
            items = "".join(
                f'<li class="dp-side-course dp-side-course-{state}"><span class="dp-side-cmark">{marks[state]}</span>'
                f"<span>{escape(label)}</span></li>"
                for label, state in rows
            )
            badge = "✓" if satisfied else f"{have}/{len(rows)}"
            out.append(
                f'<details class="dp-side-req{" dp-side-req-done" if satisfied else ""}">'
                f'<summary><span class="dp-side-req-name">{escape(name)}</span>'
                f'<span class="dp-side-req-count">{badge}</span></summary>'
                f'<ul class="dp-side-courses">{items}</ul></details>'
            )
    out.append("</div>")
    return "".join(out)


def render_sidebar_html(major_name, has_record, has_interests, chosen, met, total, groups, planning, planned):
    """Step list with live progress in the sidebar; each step links to its section."""
    steps = [
        ("record", "Your record", has_record, False),
        ("interests", "Your interests", has_interests, True),
        ("standing", "Where you stand", has_record, False),
        ("electives", "Recommended electives", bool(chosen), True),
        ("plan", "Your plan", planned, False),
    ]
    current = next((a for a, _, done, optional in steps if not done and not optional), None)
    rows = []
    for i, (anchor, label, done, optional) in enumerate(steps, 1):
        if done:
            state, mark, note = "done", "✓", ""
        elif anchor == current:
            state, mark, note = "current", str(i), "Building…" if planning and anchor == "plan" else "Next"
        else:
            state, mark, note = "todo", str(i), "Optional" if optional else ""
        rows.append(
            f'<a class="dp-side-step dp-side-{state}" href="#{anchor}">'
            f'<span class="dp-side-mark">{mark}</span>'
            f'<span class="dp-side-label">{escape(label)}</span>'
            + (f'<span class="dp-side-note">{note}</span>' if note else "")
            + "</a>"
        )
    pct = round(100 * met / total) if total else 0
    summary = (
        f'<div class="dp-side-stat"><div class="dp-side-stat-label">{met} of {total} major requirements met</div>'
        f'<div class="dp-side-track"><div class="dp-side-fill" style="width:{pct}%"></div></div></div>'
        if total else '<div class="dp-side-stat dp-side-muted">Add your courses to see your progress.</div>'
    )
    finished = render_side_groups(groups) if groups else ""
    picks = (
        f'<div class="dp-side-picks"><div class="dp-side-stat-label">Electives added ({len(chosen)})</div>'
        + "".join(f'<span class="dp-side-chip">{escape(c)}</span>' for c in chosen)
        + "</div>"
        if chosen else ""
    )
    return (
        '<div class="dp-side">'
        '<div class="dp-side-title">DegreePath</div>'
        f'<div class="dp-side-major">{escape(major_name)}</div>'
        f'<nav class="dp-side-steps" aria-label="Planning steps">{"".join(rows)}</nav>'
        f"{summary}{finished}{picks}"
        '<div class="dp-side-loading" role="status">'
        '<span class="dp-side-spin"></span>Loading met requirements…</div></div>'
    )


def render_sidebar(major_name, has_record, has_interests, chosen, met, total, groups, planning, planned):
    """Step list with live progress in the sidebar; each step links to its section."""
    with st.sidebar:
        st.html(render_sidebar_html(major_name, has_record, has_interests, chosen, met, total, groups, planning, planned))
