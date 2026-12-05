"""DegreePath Streamlit web application entrypoint."""
import streamlit as st

import planner as P
from class_times import load_times
from ml.offering import OfferingModel
from ml.ranker import Ranker
from ui.formatting import (  # noqa: F401
    BADGE_TONE,
    DEFAULT_CARDS,
    EXAMPLE,
    MAJORS,
    MODELS,
    REF_RE,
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
    format_units,
    ge_mix,
    humanize_missing,
    humanize_refs,
    merge_alternative_results,
    next_quarters,
    parse_record,
    variant_label,
)
from ui.how_it_works import render_how_it_works_tab
from ui.jobs import (  # noqa: F401
    create_alt_job,
    create_plan_job,
    render_alt_job_status,
    render_plan_job_status,
    run_alt_jobs,
    run_plan_job,
)
from ui.render import (  # noqa: F401
    STYLE,
    badge_html,
    load_styles,
    offering_legend_html,
    render_after_plan_html,
    render_elective_card_html,
    render_eval_cards_html,
    render_quarter_cards_html,
    render_requirements_html,
    render_verdict_html,
)
from ui.sidebar import (  # noqa: F401
    _describe_option,
    _plural_missing,
    render_side_groups,
    render_sidebar,
    render_sidebar_html,
    requirement_groups,
    requirement_slots,
)
from ui.state import (  # noqa: F401
    RECORD_FIELDS,
    added,
    clear_record,
    load_example,
    load_keys,
    load_oasis,
    require_password,
    switch_major,
)
from ui.steps import (
    render_electives_step,
    render_interests_step,
    render_plan_step,
    render_record_step,
    render_standing_step,
)


@st.cache_resource(show_spinner="Loading the course catalog…")
def load():
    return P.load_checkers(), P.load_histories()


@st.cache_resource(show_spinner="Ranking courses for you…")
def load_ranker():
    """Course-ranking random forest, trained on anonymous histories using ml/params.json."""
    return Ranker.train(*load())


@st.cache_resource(show_spinner="Checking when courses are offered…")
def load_offering():
    """Course-offering random forest, trained on the Winter 2027 schedule (ml/offering.py)."""
    return OfferingModel.train(P.load_json(P.INDEX)["courses"])


@st.cache_resource(show_spinner="Matching courses to your interests…")
def load_matchers():
    return P.load_matchers(load()[0])


@st.cache_resource(show_spinner="Loading class times…")
def load_class_times():
    return load_times()


def main():
    st.set_page_config(
        page_title="DegreePath",
        page_icon=":material/school:",
        layout="centered",
        initial_sidebar_state="auto",
    )
    st.html(STYLE)
    checkers, examples = load()
    load_keys()

    st.title("DegreePath", anchor=False)
    st.caption(
        "Plan your upcoming quarters at UC Davis using the 2026–27 General Catalog! "
        "Every generated plan is checked against catalog requirements before being presented to you. "
        "This tool is designed to assist with academic planning and does not replace an official degree audit. "
        "Please review your plan with an academic advisor."
    )
    require_password()

    tab_plan, tab_how = st.tabs(["Plan my quarters", "How it works"])

    # Defaults for judge/demo controls housed in Tab 2
    model = st.session_state.get("model_choice", "haiku-5.5")
    use_ranker = st.session_state.get("use_ranker", True)

    ranked = []
    major = "cs"

    with tab_plan:
        rec = render_record_step(checkers, examples)
        major = rec.major
        matcher = load_matchers()[major]
        int_ctx = render_interests_step(major, matcher)
        stand = render_standing_step(rec.chk, rec.terms, rec.done, rec.current, rec.track)
        ranked, chosen = render_electives_step(rec, int_ctx, stand, use_ranker, load_ranker, load_offering, matcher)

        def draw_sidebar():
            render_sidebar(
                major_name=MAJORS[major],
                has_record=bool(rec.terms),
                has_interests=int_ctx.has_interests,
                chosen=chosen,
                met=stand.met,
                total=stand.total,
                groups=stand.req_groups,
                planning=bool(st.session_state.get("plan_job")),
                planned=bool((r := st.session_state.get("result")) and r["major"] == major),
            )

        render_plan_step(rec, int_ctx, ranked, chosen, model, checkers, load_offering, load_class_times, draw_sidebar)

    with tab_how:
        render_how_it_works_tab(major, ranked)


if __name__ == "__main__":
    main()
