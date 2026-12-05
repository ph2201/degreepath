"""The five steps of the "Plan my quarters" tab, each rendered top to bottom in page order."""
import math
import os
import threading
from dataclasses import dataclass
from html import escape

import streamlit as st

import planner as P
from checker import ORDER, history_courses, quarter
from ml.offering import summarise
from ml.ranker import recommend, render_ranked
from ui.formatting import (
    DEFAULT_CARDS,
    EXAMPLE,
    MAJORS,
    SORT_MODES,
    WORKLOAD,
    WORKLOAD_LABELS,
    build_advisor_export,
    build_plan_cards_data,
    candidate_time_codes,
    clean_elective_reason,
    course_requirement_label,
    evaluate_clashes,
    example_label,
    ge_mix,
    humanize_refs,
    next_quarters,
    parse_record,
    variant_label,
)
from ui.jobs import (
    create_alt_job,
    create_plan_job,
    render_alt_job_status,
    render_plan_job_status,
    run_alt_jobs,
    run_plan_job,
)
from ui.render import (
    offering_legend_html,
    render_after_plan_html,
    render_elective_card_html,
    render_quarter_cards_html,
    render_requirements_html,
    render_verdict_html,
)
from ui.sidebar import requirement_groups
from ui.state import added, clear_record, load_example, load_oasis, switch_major


@dataclass
class RecordContext:
    major: str
    chk: object
    track: str | None
    terms: list
    hist: dict
    done: set
    current: set
    units: float | None
    notes: str
    seen: list
    choices: list
    active_terms: list


@dataclass
class InterestsContext:
    picked: list
    goal: str
    interests: str
    has_interests: bool


@dataclass
class StandingContext:
    met: int
    total: int
    req_groups: list
    missing_ids: set


def render_record_step(checkers, examples):
    st.header("1. Your record", anchor="record")
    major = st.selectbox("Major", list(MAJORS), format_func=MAJORS.get, key="major_select", on_change=switch_major)
    st.session_state._major = major
    chk = checkers[major]
    track = st.selectbox("Track", chk.tracks, key=f"track_{major}") if chk.tracks else None

    major_examples = [i for i, h in examples.items() if h["major"] == major]
    ex_labels = {i: example_label(chk, examples[i]) for i in major_examples}
    # Put students with remaining requirements first (most useful for demos)
    major_examples.sort(key=lambda i: ("(complete)" in ex_labels[i], i))
    st.selectbox(
        "Or try an example student",
        [""] + major_examples,
        format_func=lambda i: "Pick an anonymous UC Davis record…" if not i else ex_labels[i],
        key=f"example_{major}",
        on_change=load_example,
        args=(major, examples),
        help="Anonymous course histories collected for testing (no names, IDs, or grades).",
    )

    with st.expander("Paste from OASIS"):
        st.text_area(
            "On OASIS's Courses page, select all and copy the page (tap and hold → Select All on phone, or Cmd+A / Ctrl+A on desktop), then paste below",
            key="oasis",
            height=160,
            help="Read in this browser session only. Names, student IDs, and grades are dropped and nothing is saved.",
        )
        st.button("Fill in my courses from OASIS", on_click=load_oasis)
        if st.session_state.get("oasis_error"):
            st.warning("Couldn't find any course rows. Copy the whole Courses page from OASIS, grouped by term.")

    st.text_area(
        "Your courses, one quarter per line",
        key="record",
        height=190,
        placeholder="Sample:\n" + EXAMPLE,
        help='Write "(in progress)" after the current quarter. Course codes like ECS 36A or ECS 036A both work.',
    )
    if st.session_state.get("record", "").strip():
        st.button("Clear record", type="tertiary", on_click=clear_record, args=(major,))

    left, right = st.columns(2)
    units = left.number_input(
        "Units completed (optional)",
        min_value=0.0,
        value=None,
        step=1.0,
        format="%g",
        placeholder="e.g. 96",
        key="units",
        help="From your transcript or MyDegree on OASIS.",
    )
    notes = right.text_input(
        "Notes for the planner (optional)",
        placeholder="e.g. studying abroad Spring 2027",
        key="notes",
    )

    record_text = st.session_state.get("record", "")
    terms, bad = parse_record(record_text)
    if bad:
        st.warning("Couldn't read these lines (each needs a quarter, a colon, then the courses): " + "; ".join(bad))
    first = next((t["term"] for t in terms if quarter(t["term"])), "")
    equivalents = (
        dict(st.session_state.get("_example_equivalents") or {})
        if record_text and record_text == st.session_state.get("_example_record")
        else {}
    )
    hist = {
        "id": "you",
        "major": major,
        "track": track,
        "entered": first,
        "units_completed": units or None,
        "notes": [notes] if notes.strip() else [],
        "equivalents": equivalents,
        "terms": terms,
    }
    done, current = history_courses(hist)
    if unknown := sorted((done | current) - set(chk.courses)):
        st.warning(
            "Not in the 2026-27 catalog (may be a typo, transfer credit, or a retired course): "
            + ", ".join(unknown)
        )

    # Keep Step 5's `plan_terms` synced with the student's latest quarter before Step 4 reads it
    seen = [q for t in terms if (q := quarter(t["term"]))]
    choices = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]))
    choices_sig = tuple(choices)
    if "plan_terms" not in st.session_state:
        st.session_state["plan_terms"] = choices[:2]
        st.session_state["_choices_sig"] = choices_sig
    elif st.session_state.get("_choices_sig") != choices_sig:
        valid = [t for t in st.session_state.get("plan_terms", []) if t in choices]
        st.session_state["plan_terms"] = valid or choices[:2]
        st.session_state["_choices_sig"] = choices_sig
    active_terms = [t for t in st.session_state.get("plan_terms", []) if t in choices]

    return RecordContext(
        major=major,
        chk=chk,
        track=track,
        terms=terms,
        hist=hist,
        done=done,
        current=current,
        units=units,
        notes=notes,
        seen=seen,
        choices=choices,
        active_terms=active_terms,
    )


def render_interests_step(major, matcher):
    st.header("2. Your interests", anchor="interests")
    picked = st.pills(
        "Pick a few topics (optional)",
        list(matcher.tiles),
        selection_mode="multi",
        key=f"tiles_{major}",
    )
    left, right = st.columns(2)
    goal = left.selectbox("After graduation (optional)", [""] + list(matcher.goals), key="goal")
    interests = right.text_input("Anything else you're into (optional)", placeholder="e.g. robotics, memory", key="interests")
    return InterestsContext(
        picked=picked,
        goal=goal,
        interests=interests,
        has_interests=bool(picked or goal or interests.strip()),
    )


def render_standing_step(chk, terms, done, current, track):
    st.header("3. Where you stand", anchor="standing")
    if not terms:
        st.info("Add your courses in step 1 to see which requirements you've already met.")
        return StandingContext(met=0, total=0, req_groups=[], missing_ids=set())
    results = chk.audit(done | current, track)
    met = sum(r.satisfied for r in results)
    total = len(results)
    rem = total - met
    st.progress(
        met / total,
        text=f"{met} of {total} major requirements met (includes in-progress courses)",
    )
    st.caption("All major requirements covered." if rem == 0 else f"{rem} remaining — expand below for details.")
    with st.expander("See each requirement"):
        st.html(render_requirements_html(results))
    return StandingContext(
        met=met,
        total=total,
        req_groups=requirement_groups(chk, results, done, current, track),
        missing_ids={r.id for r in results if not r.satisfied},
    )


def render_electives_step(rec, int_ctx, stand_ctx, use_ranker, ranker_fn, offering_fn, matcher):
    """Step 4. Returns (ranked shortlist for the planner, codes the student added); `ranker_fn` and
    `offering_fn` are only called once ranking can actually run, so their cached models load lazily."""
    st.header("4. Recommended electives", anchor="electives")
    if not use_ranker:
        st.info("Elective ranking is turned off in the How it works tab.")
        return [], []
    if not rec.terms:
        st.info("Add your courses in step 1 to see electives you're eligible for.")
        return [], []
    if not rec.active_terms:
        st.info("Pick at least one quarter in step 5 to see offering likelihood on electives.")
        return [], []

    major, chk, track = rec.major, rec.chk, rec.track
    sort_mode = st.segmented_control(
        "Sort electives by",
        list(SORT_MODES),
        default="Balanced",
        required=True,
        key="sort_mode",
        disabled=not int_ctx.has_interests,
        help="Balance electives students usually take next against your chosen topics and goal.",
    )
    if not int_ctx.has_interests:
        st.caption("Pick a topic or post-graduation goal in step 2 to sort by your interests.")
    weight = SORT_MODES.get(sort_mode, 0.5) if int_ctx.has_interests else 0.0
    ranker = ranker_fn()
    offering = offering_fn()
    ranked, electives = recommend(
        ranker, offering, matcher, chk, rec.hist, rec.active_terms,
        int_ctx.picked, int_ctx.goal or None, int_ctx.interests, weight,
    )
    if not electives:
        st.info("You've already covered your major's elective requirements.")
        return ranked, []

    st.caption(
        f"Eligible electives for your remaining requirements. Offering likelihood shown for "
        f"{', '.join(rec.active_terms)} (change quarters in step 5)."
    )
    st.html(offering_legend_html())
    st.markdown("**Click a course to add it to your plan.**")
    show_key = f"show_more_{major}"
    show_all = st.session_state.get(show_key, False)
    visible = electives[:12] if show_all else electives[:DEFAULT_CARDS]
    with st.grid(2, min_column_width=280, gap="small"):
        for r in visible:
            course = chk.courses.get(r["code"], {"code": r["code"]})
            labels = {t: offering.predict(course, t)["label"] for t in rec.active_terms}
            # The card itself is the control: the toggle below is stretched over the whole card and hidden
            # (see "Clickable elective cards" in ui/styles.css), so a click anywhere on the card adds or removes it.
            with st.container(border=True, key=f"elcard_{major}_{r['code']}"):
                st.html(render_elective_card_html(
                    r,
                    course_requirement_label(chk, r["code"], track, stand_ctx.missing_ids),
                    clean_elective_reason(r),
                    labels,
                ))
                key = f"add_{major}_{r['code']}"
                st.toggle(f"Add {r['code']} to plan", key=key, on_change=added, args=(r["code"], key))
    if len(electives) > DEFAULT_CARDS:
        extra_n = min(len(electives), 12) - DEFAULT_CARDS
        btn_label = "Show fewer electives" if show_all else f"Show {extra_n} more electives"
        if st.button(btn_label, key=f"toggle_more_{major}"):
            st.session_state[show_key] = not show_all
            st.rerun()
    chosen = [r["code"] for r in electives if st.session_state.get(f"add_{major}_{r['code']}")]
    return ranked, chosen


def render_plan_step(rec, int_ctx, ranked, chosen, model, checkers, offering_fn, class_times_fn, draw_sidebar):
    """Step 5: plan inputs, the Make my plan button, and the latest result. Draws the sidebar last."""
    major, chk, hist, terms = rec.major, rec.chk, rec.hist, rec.terms
    st.header("5. Your plan", anchor="plan")
    plan_terms = sorted(st.multiselect("Quarters to plan", rec.choices, key="plan_terms"), key=quarter)
    future = next_quarters(max(rec.seen) if rec.seen else (2026, ORDER["Fall"]), n=15)
    last_plan = max((future.index(t) for t in plan_terms if t in future), default=0)
    grad_choices = future[last_plan:]
    c1, c2, c3 = st.columns(3)
    ge_left = c1.number_input(
        "GE units still needed",
        min_value=0,
        value=None,
        step=1,
        placeholder="e.g. 24",
        key="ge_left",
        help="Check MyDegree on OASIS if you know it, or leave blank to use your workload choice.",
    )
    grad = c2.selectbox(
        "Expected graduation",
        grad_choices,
        index=min(max(5 - last_plan, 0), len(grad_choices) - 1),
        key="grad",
    )
    workload = c3.selectbox(
        "Workload",
        list(WORKLOAD),
        format_func=WORKLOAD_LABELS.get,
        index=1,
        key="workload",
        help="Sets how many major courses and GE slots go into each quarter.",
    )
    quarters_left = future.index(grad) + 1
    mix = ge_mix(plan_terms, ge_left, quarters_left, workload)
    if ge_left and math.ceil(ge_left / 4) > 2 * quarters_left:
        st.warning(
            "Finishing your GEs by then would take more than 2 GE courses a quarter. The plan uses 2 per quarter; "
            "check with an advisor, or pick a later graduation quarter."
        )
    if chosen:
        st.caption(f"Including your picked electives: {', '.join(chosen)}.")

    input_sig = (
        major,
        rec.track,
        tuple((t["term"], t.get("status"), tuple(t["courses"])) for t in terms),
        rec.units,
        rec.notes.strip(),
        tuple(plan_terms),
        tuple(chosen),
        ge_left,
        grad,
        workload,
    )

    # Live streaming progress mounts ABOVE the button so it stays on screen on phones
    if st.session_state.get("plan_job"):
        render_plan_job_status()

    if err := st.session_state.get("plan_error"):
        st.error("We couldn't build a plan right now — the planning service didn't respond. Try again in a moment.")
        with st.expander("Technical details"):
            st.code(err)

    job_running = bool(st.session_state.get("plan_job"))
    disabled_reason = None
    if not terms:
        disabled_reason = "Add your courses in step 1 to unlock planning."
    elif not plan_terms:
        disabled_reason = "Pick at least one quarter above to make a plan."
    if disabled_reason and not job_running:
        st.html(f'<p class="dp-hint">{escape(disabled_reason)}</p>')

    btn_text = "Building your plan…" if job_running else "Make my plan"
    if st.button(btn_text, type="primary", disabled=bool(disabled_reason) or job_running, width="stretch"):
        primary_key = P.API_KEYS[P.MODELS[model][0]]
        fallback_key = P.API_KEYS[P.MODELS[P.FALLBACK][0]]
        if not os.environ.get(primary_key) and not os.environ.get(fallback_key):
            st.error(
                "DegreePath's planner isn't configured on this deployment yet. Please let the DegreePath team know."
            )
            draw_sidebar()
            st.stop()
        extra = render_ranked(ranked)
        if chosen:
            extra += f"\n\nCourses I've chosen to add: {', '.join(chosen)}."
        extra += (
            "\n\nCourse load for each quarter: "
            + "; ".join(
                f"{t}: {m} major courses and {g} GE slot{'' if g == 1 else 's'}" for t, (m, g) in mix.items()
            )
            + "."
        )
        extra = extra.strip()
        times_text = P.times_block(
            candidate_time_codes(chk, hist, ranked, chosen), plan_terms, times=class_times_fn()
        )
        prompt = P.plan_prompt({"cut": None, "terms": plan_terms}, P.render_history(hist), extra, times_text)
        if old_alt := st.session_state.pop("alt_job", None):
            old_alt["cancelled"] = True
        job = create_plan_job(major, model, hist, plan_terms, mix, input_sig, extra, times_text, len(ranked))
        st.session_state.pop("plan_error", None)
        st.session_state["plan_job"] = job
        threading.Thread(
            target=run_plan_job,
            args=(job, P.system_prompt(chk.data), prompt),
            daemon=True,
        ).start()
        st.rerun()

    if (r := st.session_state.get("result")) and r["major"] == major:
        render_plan_result(r, input_sig, job_running, checkers, offering_fn, class_times_fn)

    draw_sidebar()


def render_plan_result(r, input_sig, job_running, checkers, offering_fn, class_times_fn):
    """The verified plan: verdict, quarter cards, advisor download, alternatives, and detail expanders."""
    chk_r = checkers[r["major"]]
    variants = r.get("variants") or {
        "Plan A": {
            "label": variant_label("Plan A", len(r["terms"])),
            "reply": r["reply"],
            "usage": r["usage"],
            "model": r["model"],
            "error": None,
        }
    }
    stale = r.get("input_sig") != input_sig
    if stale:
        st.info("Your courses or settings changed since this plan was made. Tap **Make my plan** above to refresh it.")
    st.subheader(" and ".join(r["terms"]), anchor=False)
    if len(variants) > 1:
        if st.session_state.get("active_variant") not in variants:
            st.session_state["active_variant"] = "Plan A"
        active_name = st.segmented_control(
            "Compare plans",
            list(variants),
            format_func=lambda k: variants[k]["label"],
            default="Plan A",
            required=True,
            key="active_variant",
        )
    else:
        active_name = "Plan A"
    active = variants.get(active_name) or next(iter(variants.values()))
    plan = P.parse_plan(active["reply"])
    if plan is None:
        st.warning("The planner's reply wasn't in a format the rule checker could verify. Try generating again.")
        st.markdown(humanize_refs(active["reply"], chk_r))
        return

    ge_slots = {t: ge for t, (_, ge) in (r.get("mix") or {}).items()}
    report = chk_r.check_plan(r["hist"], plan, terms=r["terms"], ge_slots=ge_slots)
    clash_info = evaluate_clashes(plan, class_times_fn())
    cards = build_plan_cards_data(chk_r, r["hist"], plan, r.get("mix"), offering_fn(), report, clash_info)
    offering_summary = summarise([c["offering"] for q in cards for c in q["rows"]])

    st.html(render_verdict_html(report, offering_summary, clash_info))
    st.html(offering_legend_html())
    st.html(render_quarter_cards_html(cards))
    st.html(render_after_plan_html(report))

    active_label = active["label"] if len(variants) > 1 else None
    slug = f"-{active_name.lower().replace(' ', '-')}" if len(variants) > 1 else ""
    export_txt = build_advisor_export(
        MAJORS[r["major"]], r["hist"], cards, report, offering_summary, clash_info, active_label
    )
    st.download_button(
        "Save plan for your advisor",
        data=export_txt,
        file_name=f"degreepath-{r['major']}{slug}-plan.txt",
        mime="text/plain",
        icon=":material/download:",
        width="stretch",
    )
    st.caption("Plain-text file with your schedule, offering confidence, rule & class-time checks, and disclaimer.")

    if st.session_state.get("alt_job"):
        render_alt_job_status()
    elif not r.get("alt_ran"):
        fell_back = r["model"] == P.FALLBACK and r.get("requested_model", r["model"]) != P.FALLBACK
        if st.button(
            "Compare 2 alternative plans",
            disabled=job_running or stale or fell_back,
            width="stretch",
        ):
            alt_prompts = P.alternative_prompts(
                {"cut": None, "terms": r["terms"]},
                P.render_history(r["hist"]),
                r.get("extra", ""),
                r.get("times_text", ""),
                plan_a=P.parse_plan(variants["Plan A"]["reply"]),
            )
            alt_job = create_alt_job(r.get("id"), r["model"], len(r["terms"]), alt_prompts)
            st.session_state["alt_job"] = alt_job
            threading.Thread(
                target=run_alt_jobs,
                args=(alt_job, P.system_prompt(chk_r.data), alt_prompts),
                daemon=True,
            ).start()
            st.rerun()
        if fell_back:
            st.caption("Alternative plans are disabled while using the free-tier Gemini fallback (20 requests/day).")
        elif stale:
            st.caption("Refresh your main plan above before generating alternatives.")
        elif len(r["terms"]) < 2:
            st.caption("Generates two different course mixes using your current inputs (~30 to 60s).")
        else:
            st.caption("Generates an alternate-electives option and an alternate-order option (~30 to 60s).")
    else:
        if len(variants) == 1 and r.get("alt_skipped_dups"):
            st.info(
                "We tried two alternatives, and your required courses and prerequisites leave only one "
                "valid schedule for these quarters."
            )
        elif r.get("alt_skipped_dups"):
            st.caption(f"{r['alt_skipped_dups']} alternative matched another plan and was hidden.")
        if r.get("alt_errors"):
            st.warning("Couldn't generate all alternatives: " + "; ".join(r["alt_errors"]))

    with st.expander("Why this order & things to verify"):
        st.markdown(humanize_refs(active["reply"], chk_r))
    with st.expander("Full rule check breakdown"):
        st.markdown(report.markdown())
        if clash_info["clashes"]:
            st.markdown(
                "### Class meeting-time clashes\n"
                + "\n".join(f"- {m}" for m in clash_info["clashes"])
            )
        elif clash_info["checked_courses"] > 0:
            st.markdown("### Class meeting times\nNo meeting-time clashes found among checked courses.")
        if clash_info["unchecked"]:
            st.markdown("**Unchecked:** " + " ".join(clash_info["unchecked"]))
