import hmac
import math
import os
import re

import streamlit as st

import planner as P
from checker import history_courses, norm
from ml.interests import MAJOR_KEYS, InterestMatcher, because, blend, shortlist
from ml.offering import OfferingModel, summarise
from ml.ranker import Ranker, render_ranked
from oasis import parse_oasis

MAJORS = {"cs": "Computer Science B.S.", "npb": "Neurobiology, Physiology, and Behavior B.S.",
          "ds": "Data Science B.S. or Statistics B.S. (Statistical Data Science track)"}
MODELS = {"haiku-5.5": "Claude Haiku 5.5", "gemini-3-flash": "Gemini 3 Flash (free tier: 20 plans a day)"}
ORDER = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}
TERM_RE = re.compile(r"(Winter|Spring|Summer|Fall)\b.*?(\d{4})")
EXAMPLE = """AP/IB/transfer credit: MAT 021A, MAT 021B
Fall 2025: ECS 036A, MAT 021C, UWP 001
Winter 2026: ECS 036B, ECS 020, MAT 022A
Fall 2026 (in progress): ECS 036C, STA 032"""
OFFERING_COLOR = {"Scheduled": "green", "High": "green", "Medium": "orange", "Low": "red", "Not scheduled": "red",
                  "No data": "gray"}
CARDS = 8
WORKLOAD = {"Lighter": (2, 2), "Normal": (3, 1), "Heavier": (4, 0)}  # (major courses, GE courses) per quarter
STYLE = """<style>
h1, h2, h3 { letter-spacing: -0.02em; }
h1 { line-height: 1.05; }
.eyebrow {
  margin: 1.5rem 0 -0.75rem; font-size: 0.8rem; font-weight: 600; letter-spacing: 0.04em;
  text-transform: uppercase; color: #6e6e73;
}
header[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.72);
  backdrop-filter: blur(20px) saturate(180%);
  -webkit-backdrop-filter: blur(20px) saturate(180%);
}
.stButton button { transition: transform 100ms ease-out; }
.stButton button:active { transform: scale(0.97); }
@media (prefers-reduced-motion: reduce) {
  .stButton button { transition: none; }
  .stButton button:active { transform: none; }
}
@media (prefers-reduced-transparency: reduce) {
  header[data-testid="stHeader"] { background: #fff; backdrop-filter: none; -webkit-backdrop-filter: none; }
}
</style>"""


@st.cache_resource
def load():
    checkers = P.load_checkers()
    return checkers, {i: h for i, h in P.load_histories().items() if h["major"] in checkers}


@st.cache_resource
def load_ranker():
    """The course-ranking random forest, trained on every anonymous history with the settings in ml/params.json."""
    return Ranker.train(CHECKERS, EXAMPLES)


@st.cache_resource
def load_offering():
    """The course-offering random forest, trained on the Winter 2027 schedule (see ml/offering.py)."""
    return OfferingModel.train(P.load_json(P.INDEX)["courses"])


@st.cache_resource
def load_matchers():
    tiles = P.load_json(P.DATA, "interest_tiles.json")
    return {k: InterestMatcher(CHECKERS[k].data["courses"], tiles["majors"][K], tiles["goals"])
            for k, K in MAJOR_KEYS.items() if k in CHECKERS}


def load_keys():
    P.load_env()
    try:
        for k in (*P.API_KEYS.values(), "APP_PASSWORD"):
            if k in st.secrets:
                os.environ.setdefault(k, st.secrets[k])
    except FileNotFoundError:
        pass


def require_password():
    password = os.environ.get("APP_PASSWORD")
    if not password or st.session_state.get("unlocked"):
        return
    entered = st.text_input("Password", type="password", help="Ask the DegreePath team for it.")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state.unlocked = True
        st.rerun()
    if entered:
        st.error("That's not the password.")
    st.stop()


def quarter(label):
    m = TERM_RE.search(label)
    return (int(m.group(2)), ORDER[m.group(1)]) if m else None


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
        term = {"term": re.sub(r"\s*\(in progress\)", "", label, flags=re.I).strip(),
                "courses": [norm(c) for c in re.split(r"[,;]", codes) if c.strip()]}
        if "in progress" in label.lower():
            term["status"] = "in progress"
        terms.append(term)
    return terms, bad


def audit_table(results):
    rows = ["| Requirement | Status | Courses used, or what's missing |", "| --- | --- | --- |"]
    for r in results:
        detail = ", ".join(r.used) if r.satisfied else r.missing
        rows.append(f"| [{r.id}] {r.name} | {'Done' if r.satisfied else 'Missing'} | {detail.replace('|', '/')} |")
    return "\n".join(rows)


def load_example():
    h = EXAMPLES.get(st.session_state.example)
    if h:
        st.session_state.record = "\n".join(P.term_lines(h))
        st.session_state.units = h.get("units_completed")
        if h.get("track"):
            st.session_state[f"track_{h['major']}"] = h["track"]


def load_oasis():
    record, units = parse_oasis(st.session_state.get("oasis", ""))
    if not record:
        st.session_state.oasis_error = True
        return
    st.session_state.oasis_error = False
    st.session_state.record = record
    if units is not None:
        st.session_state.units = units


def offering_labels(chk, code, terms):
    course = chk.courses.get(code, {"code": code})
    return {t: load_offering().predict(course, t)["label"] for t in terms}


def badges(labels):
    return " ".join(f":{OFFERING_COLOR[v]}-badge[{t}: {v}]" for t, v in labels.items())


def step(n, title):
    st.markdown(f'<p class="eyebrow">Step {n} of 5</p>\n\n### {title}', unsafe_allow_html=True)


def added(code, key):
    st.toast(f"{'Added' if st.session_state[key] else 'Removed'} {code}")
          
def ge_mix(plan_terms, ge_units, quarters_left, workload):
    """How many major courses and GE slots each planned quarter gets, as {term: (major, ge)}."""
    major, ge = WORKLOAD[workload]
    if ge_units is None:  # not sure how many GE units are left: use the workload's mix as is
        return {t: (major, ge) for t in plan_terms}
    left = math.ceil(ge_units / 4)  # GE courses still to take, at about 4 units each
    pace = math.ceil(left / max(quarters_left, 1))  # GE courses a quarter to finish by graduation
    mix = {}
    for t in plan_terms:
        n = min(max(ge, pace), left, 2)  # never more than 2 GEs in one quarter
        mix[t] = (4 - n, n) if n else (3 if workload == "Lighter" else 4, 0)
        left -= n
    return mix


st.set_page_config(page_title="DegreePath", page_icon="🎓", layout="centered", initial_sidebar_state="collapsed")
st.html(STYLE)
CHECKERS, EXAMPLES = load()
load_keys()

st.title("DegreePath", anchor=False)
st.caption("Plans your next UC Davis quarters from the 2026-27 catalog, then checks the plan against the catalog's rules."
           " A planning aid, not an official degree audit: confirm your plan with an advisor.")
require_password()

step(1, "Your record")
major = st.selectbox("Major", list(MAJORS), format_func=MAJORS.get)
chk = CHECKERS[major]
track = st.selectbox("Track", chk.tracks, key=f"track_{major}") if chk.tracks else None
st.selectbox("Or try an example student", [""] + [i for i, h in EXAMPLES.items() if h["major"] == major],
             key="example", on_change=load_example, help="Anonymous course histories collected for testing.")
with st.expander("Paste from OASIS"):
    st.text_area("On OASIS's Courses page, select everything (Cmd+A or Ctrl+A), copy, and paste it here", key="oasis",
                 height=160, help="Read on this page only; names, IDs and grades are dropped and nothing is saved.")
    st.button("Fill in my courses", on_click=load_oasis)
    if st.session_state.get("oasis_error"):
        st.warning("Couldn't find any course rows. Copy the whole Courses page, grouped by term.")
st.text_area("Your courses, one quarter per line", key="record", height=200, placeholder=EXAMPLE,
             help='Write "(in progress)" after the current quarter. Course codes like ECS 36A or ECS 036A both work.')
left, right = st.columns(2)
units = left.number_input("Units completed (optional)", min_value=0.0, value=None, step=1.0, format="%g",
                          placeholder="e.g. 96", key="units", help="From your transcript.")
notes = right.text_input("Anything the planner should know (optional)",
                         placeholder="e.g. abroad in Spring 2027")

terms, bad = parse_record(st.session_state.get("record", ""))
if bad:
    st.warning("Couldn't read these lines (each needs a quarter, a colon, then the courses): " + "; ".join(bad))
first = next((t["term"] for t in terms if quarter(t["term"])), "")
hist = {"id": "you", "major": major, "track": track, "entered": first, "units_completed": units or None,
        "notes": [notes] if notes.strip() else [], "equivalents": {}, "terms": terms}
done, current = history_courses(hist)
if unknown := sorted((done | current) - set(chk.courses)):
    st.warning(f"Not in the 2026-27 catalog (a typo, or a retired course): {', '.join(unknown)}")

step(2, "Your interests")
matcher = load_matchers()[major]
picked = st.pills("Pick a few topics", list(matcher.tiles), selection_mode="multi", key=f"tiles_{major}")
left, right = st.columns(2)
goal = left.selectbox("After graduation", [""] + list(matcher.goals), key="goal")
interests = right.text_input("Anything else you're into", placeholder="e.g. robotics, memory")

step(3, "Where you stand")
if terms:
    results = chk.audit(done | current, track)
    met = sum(r.satisfied for r in results)
    st.progress(met / len(results), text=f"{met} of {len(results)} major requirements met, counting courses in progress")
    with st.expander("See each requirement"):
        st.markdown(audit_table(results))
else:
    st.info("Add your courses in step 1 to see your progress.")

step(4, "Recommended electives")
seen = [q for t in terms if (q := quarter(t["term"]))]
choices = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]))
plan_terms = st.multiselect("Quarters to plan", choices, default=choices[:2])
future = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]), n=15)
c1, c2, c3 = st.columns(3)
ge_left = c1.number_input("GE units still needed", min_value=0, value=None, step=1, placeholder="e.g. 24",
                          key="ge_left", help="From your degree audit. Leave blank if you're not sure.")
grad = c2.selectbox("Expected graduation", future, index=5, key="grad")
workload = c3.selectbox("Workload", list(WORKLOAD), index=1, key="workload",
                        help="Lighter: 2 major courses + 2 GEs a quarter. Normal: 3 + 1. Heavier: 4 major courses.")
mix = ge_mix(plan_terms, ge_left, future.index(grad) + 1, workload)
if ge_left and math.ceil(ge_left / 4) > 2 * (future.index(grad) + 1):
    st.warning("Finishing your GEs by then would take more than 2 GE courses a quarter. The plan uses 2;"
               " check with an advisor, or pick a later graduation quarter.")
use_ranker = st.session_state.get("use_ranker", True)
ranked, chosen = [], []
if not (use_ranker and terms and plan_terms):
    st.info("Add your courses and pick at least one quarter to see recommendations." if use_ranker else
            "Ranking is off (see Advanced in step 5), so there are no recommendations.")
else:
    weight = st.slider("Interests vs readiness", 0.0, 1.0, 0.5, 0.1, format="%.1f", disabled=not (picked or goal or
                       interests.strip()), help="0 ranks electives by readiness only (a random forest trained on real"
                       " histories); 1 by your interests only.")
    scored = load_ranker().score(chk, hist, plan_terms)
    matches = matcher.match(picked, goal or None, interests)
    electives = blend([r for r in scored if r["elective"]], matches, weight)
    for r in electives:
        r["because"] = because(r["match"], picked)
    ranked = shortlist(scored, electives)
    for r in ranked:
        labels = offering_labels(chk, r["code"], plan_terms)
        r["offering"] = "offering: " + ", ".join(f"{t} {v}" for t, v in labels.items())
    st.caption("Electives that count toward a requirement you still need. Badges show how likely each course is to"
               " run, from a second random forest.")
    with st.grid(2, min_column_width=260, gap="small"):
        for r in electives[:CARDS]:
            with st.container(border=True):
                st.markdown(f"**{r['code']}** · {r['units']} units  \n{r['title']}")
                st.caption(r["because"] or r["why"].capitalize())
                st.markdown(badges(offering_labels(chk, r["code"], plan_terms)))
                key = f"add_{major}_{r['code']}"
                st.toggle("Add to plan", key=key, on_change=added, args=(r["code"], key))
    chosen = [r["code"] for r in electives if st.session_state.get(f"add_{major}_{r['code']}")]
    with st.expander(f"All {len(ranked)} courses sent to the planner"):
        st.dataframe([{"Course": r["code"], "Title": r["title"], "Units": r["units"], "Score": r["score"],
                       "Why": r["why"], "Offering": r["offering"].removeprefix("offering: ")} for r in ranked],
                     hide_index=True, width="stretch")

step(5, "Your plan")
with st.expander("Advanced"):
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
    st.toggle("Rank courses with the random forest first", value=True, key="use_ranker",
              help="A model trained on real student histories ranks catalog courses you can take next; the plan"
                   " prompt then includes the top 15.")
if chosen:
    st.caption(f"Including {', '.join(chosen)}.")
if st.button("Make my plan", type="primary", disabled=not terms or not plan_terms, width="stretch"):
    key = P.API_KEYS[P.MODELS[model][0]]
    if not os.environ.get(key):
        st.error(f"{key} isn't set. Add it to .env, or to the app's secrets when deployed.")
        st.stop()
    extra = render_ranked(ranked)
    if chosen:
        extra += f"\n\nCourses I've chosen to add: {', '.join(chosen)}."
    extra += "\n\nCourse load for each quarter: " + "; ".join(
          f"{t}: {m} major courses and {g} GE slot{'' if g == 1 else 's'}" for t, (m, g) in mix.items()) + "."
    prompt = P.plan_prompt({"cut": None, "terms": plan_terms}, P.render_history(hist), extra.strip())
    with st.spinner(f"Asking {MODELS[model]}. This takes about a minute, sometimes two."):
        try:
            reply, usage = P.ask(model, P.system_prompt(chk.data), [prompt])
        except (RuntimeError, OSError) as e:
            st.error(f"The model call failed: {e}")
            st.stop()
    st.session_state.result = {"major": major, "model": model, "hist": hist, "terms": plan_terms,
                               "reply": reply, "usage": usage}

if (r := st.session_state.get("result")) and r["major"] == major:
    chk_r = CHECKERS[r["major"]]
    plan = P.parse_plan(r["reply"])
    st.header(" and ".join(r["terms"]), anchor=False)
    if plan is None:
        st.warning("The reply had no plan in the expected format, so it couldn't be checked.")
    else:
        report = chk_r.check_plan(r["hist"], plan)
        for problem in report.problems:
            st.error(str(problem))
        if not report.problems:
            st.success("No rule problems: every course is in the catalog, prerequisites are met, nothing is"
                       " repeated, and no quarter is over the 19-unit cap.")
        for warning in report.warnings:
            st.warning(f"{warning}. Check the registrar's schedule.")
        rows = [{"Quarter": t, "Course": norm(c), "Offering": offering_labels(chk_r, norm(c), [t])[t]}
                for t, codes in plan.items() for c in codes]
        st.markdown(f"**Offering confidence:** {summarise([x['Offering'] for x in rows])}")
    st.markdown(re.sub(r"```json\s*\{.*?\}\s*```", "", r["reply"], flags=re.S))
    if plan is not None:
        with st.expander("Rule check details"):
            st.markdown(report.markdown())
        with st.expander("Offering confidence per course"):
            st.caption("Scheduled means it's on the published Winter 2027 schedule; High, Medium and Low come from the"
                       " offering forest; No data means fewer than 3 recorded quarters.")
            st.dataframe(rows, hide_index=True, width="stretch")
    u = r["usage"]
    st.caption(f"{MODELS[r['model']]} took {u['seconds']:.0f}s and cost about ${P.cost(r['model'], u):.3f}.")
