"""Tab 2: architecture, evaluation numbers, live pipeline inspection, and demo settings."""
import os

import streamlit as st

import planner as P
from ui.formatting import MODELS
from ui.render import render_eval_cards_html


def render_how_it_works_tab(major, ranked):
    st.header("How DegreePath works", anchor=False)
    st.markdown(
        "Every plan is checked against the **2026-27 UC Davis General Catalog** before a student sees it. "
        "Deterministic code and two small random forests narrow the catalog to real courses the student is eligible "
        "for; the language model only writes the schedule, and the rule checker verifies every course, prerequisite, "
        "and unit cap."
    )
    diagram = os.path.join(P.ROOT, "docs", "system-diagram.png")
    if os.path.exists(diagram):
        st.image(
            diagram,
            caption="DegreePath pipeline: deterministic rules (grey), ML models (blue), language model (orange).",
            alt="Flowchart of DegreePath: student courses enter the record parser and rule checker, eligible courses are scored by the ranking random forest, TF-IDF interest matcher, and offering random forest, then passed to Claude Haiku 5.5 and verified by the rule checker.",
            width="stretch",
        )

    st.subheader("System components & evaluation", anchor=False)
    st.html(render_eval_cards_html())

    st.subheader("Live pipeline inspection", anchor=False)
    if (r := st.session_state.get("result")) and r["major"] == major:
        variants = r.get("variants") or {
            "Plan A": {"label": "Plan A", "model": r["model"], "usage": r["usage"]}
        }
        for entry in variants.values():
            u = entry["usage"]
            if not u:
                continue
            st.markdown(
                f"**{entry['label']}:** {MODELS[entry['model']]} · **{u['seconds']:.0f}s** · "
                f"est. **${P.cost(entry['model'], u):.3f}** "
                f"(input {u.get('input', 0):,}, cache read {u.get('cache_read', 0):,}, output {u.get('output', 0):,} tokens)."
            )
    else:
        st.caption("Generate a plan in Plan my quarters to see model latency, token counts, and estimated cost here.")

    if ranked:
        with st.expander(f"Current shortlist sent to planner ({len(ranked)} courses)"):
            st.dataframe(
                [
                    {
                        "Course": c["code"],
                        "Title": c["title"],
                        "Units": c["units"],
                        "Score": c["score"],
                        "Why": c["why"],
                        "Offering": c["offering"].removeprefix("offering: "),
                    }
                    for c in ranked
                ],
                hide_index=True,
                width="stretch",
            )
    else:
        st.caption("Enter courses in Plan my quarters to inspect the live ranked shortlist.")

    st.subheader("Demo & model settings", anchor=False)
    st.selectbox("Planner model", list(MODELS), format_func=MODELS.get, key="model_choice")
    st.toggle(
        "Rank eligible courses with the random forest first",
        value=True,
        key="use_ranker",
        help="Turn off to compare plans without the random-forest shortlist.",
    )

    st.caption(
        "Built by AI Collective (AIC) at UC Davis using the 2026-27 UC Davis General Catalog and Cattlelog offering history."
    )
