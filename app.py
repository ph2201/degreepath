"""DegreePath web app: enter the courses you've taken, get a plan for the next quarters, checked against the catalog.

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/streamlit run app.py

The prompt and model calls are the ones in eval/harness.py, so the app runs the setup we evaluated. Keys come from
ANTHROPIC_API_KEY and GEMINI_API_KEY in .env or in Streamlit secrets. Setting APP_PASSWORD there makes visitors enter
that shared password before they can use the app.
"""
import hmac
import os
import re
import sys

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import harness as H  # noqa: E402
from checker import Checker, history_courses, norm  # noqa: E402

MAJORS = {"cs": "Computer Science B.S.", "npb": "Neurobiology, Physiology, and Behavior B.S.",
          "ds": "Data Science B.S. or Statistics B.S. (Statistical Data Science track)"}
MODELS = {"haiku-5.5": "Claude Haiku 5.5", "gemini-3-flash": "Gemini 3 Flash (free tier: 20 plans a day)"}
ORDER = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}
TERM_RE = re.compile(r"(Winter|Spring|Summer|Fall)\b.*?(\d{4})")
EXAMPLE = """AP/IB/transfer credit: MAT 021A, MAT 021B
Fall 2025: ECS 036A, MAT 021C, UWP 001
Winter 2026: ECS 036B, ECS 020, MAT 022A
Fall 2026 (in progress): ECS 036C, STA 032"""


@st.cache_resource
def load():
    index = H.load_json(H.INDEX)
    datasets = {k: H.load_json(H.DATA, v) for k, v in H.DATASETS.items()}
    folder = os.path.join(H.DATA, "histories")
    examples = [H.load_json(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".json") and f != "TEMPLATE.json"]
    return ({k: Checker(d, index) for k, d in datasets.items()},
            {k: H.system_prompt(d) for k, d in datasets.items()},
            {k: tracks(d) for k, d in datasets.items()},
            {h["id"]: h for h in examples if h["major"] in datasets})


def load_keys():
    H.load_env()
    try:
        for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "APP_PASSWORD"):
            if k in st.secrets:
                os.environ.setdefault(k, st.secrets[k])
    except FileNotFoundError:
        pass


def require_password():
    """Stop the page until the visitor enters APP_PASSWORD, if one is set."""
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


def tracks(dataset):
    found = []

    def walk(node):
        if isinstance(node, dict):
            found.extend(k for k in node.get("by_track", {}) if k not in found)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk([r["check"] for r in dataset["degree_requirements"]["requirements"]])
    return found


def quarter(label):
    m = TERM_RE.search(label)
    return (int(m.group(2)), ORDER[m.group(1)]) if m else None


def next_quarters(after, n=6):
    """The next `n` Fall, Winter and Spring quarters after the (year, season) pair `after`."""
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
    """Lines like "Fall 2025: ECS 036A, MAT 021C", with "(in progress)" after the term -> (terms, unreadable lines)."""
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


def record_text(h):
    return "\n".join(f"{t['term']}{' (in progress)' if t.get('status') else ''}: {', '.join(t['courses'])}"
                     for t in h["terms"])


def audit_table(results):
    rows = ["| Requirement | Status | Courses used, or what's missing |", "| --- | --- | --- |"]
    for r in results:
        detail = ", ".join(r.used) if r.satisfied else r.missing
        rows.append(f"| [{r.id}] {r.name} | {'Done' if r.satisfied else 'Missing'} | {detail.replace('|', '/')} |")
    return "\n".join(rows)


def load_example():
    h = EXAMPLES.get(st.session_state.example)
    if h:
        st.session_state.record = record_text(h)
        st.session_state.units = h.get("units_completed")
        if h.get("track"):
            st.session_state[f"track_{h['major']}"] = h["track"]


st.set_page_config(page_title="DegreePath", layout="wide")
CHECKERS, SYSTEMS, TRACKS, EXAMPLES = load()
load_keys()

st.title("DegreePath")
st.caption("Plans your next UC Davis quarters from the 2026-27 catalog, then checks the plan against the catalog's rules."
           " A planning aid, not an official degree audit: confirm your plan with an advisor.")
require_password()

with st.sidebar:
    major = st.selectbox("Major", list(MAJORS), format_func=MAJORS.get)
    track = st.selectbox("Track", TRACKS[major], key=f"track_{major}") if TRACKS[major] else None
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
    st.selectbox("Or start from an example student", [""] + [i for i, h in EXAMPLES.items() if h["major"] == major],
                 key="example", on_change=load_example, help="Anonymous course histories collected for testing.")

st.text_area("Your courses, one quarter per line", key="record", height=240, placeholder=EXAMPLE,
             help='Write "(in progress)" after the current quarter. Course codes like ECS 36A or ECS 036A both work.')
left, right = st.columns(2)
units = left.number_input("Units completed so far (optional, from your transcript)", min_value=0.0, value=None,
                          step=1.0, format="%g", placeholder="e.g. 96", key="units")
notes = right.text_input("Anything the planner should know (optional)",
                         placeholder="e.g. studying abroad in Spring 2027; want to graduate by Spring 2028")

terms, bad = parse_record(st.session_state.get("record", ""))
chk = CHECKERS[major]
if bad:
    st.warning("Couldn't read these lines (each needs a quarter, a colon, then the courses): " + "; ".join(bad))
first = next((t["term"] for t in terms if quarter(t["term"])), "")
hist = {"id": "you", "major": major, "track": track, "entered": first, "units_completed": units or None,
        "notes": [notes] if notes.strip() else [], "equivalents": {}, "terms": terms}
done, current = history_courses(hist)
if unknown := sorted((done | current) - set(chk.courses)):
    st.warning(f"Not in the 2026-27 catalog (a typo, or a retired course): {', '.join(unknown)}")

if terms:
    results = chk.audit(done | current, track)
    met = sum(r.satisfied for r in results)
    with st.expander(f"Where you stand: {met} of {len(results)} major requirements met, counting courses in progress"):
        st.markdown(audit_table(results))

seen = [q for t in terms if (q := quarter(t["term"]))]
choices = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]))
plan_terms = st.multiselect("Quarters to plan", choices, default=choices[:2])

if st.button("Make my plan", type="primary", disabled=not terms or not plan_terms):
    key = "ANTHROPIC_API_KEY" if H.MODELS[model][0] == "anthropic" else "GEMINI_API_KEY"
    if not os.environ.get(key):
        st.error(f"{key} isn't set. Add it to .env, or to the app's secrets when deployed.")
        st.stop()
    prompt = H.plan_prompt({"cut": None, "terms": plan_terms}, H.render_history(hist))
    with st.spinner(f"Asking {MODELS[model]}. This takes about a minute, sometimes two."):
        try:
            reply, usage = H.ask(model, SYSTEMS[major], [prompt])
        except (RuntimeError, OSError) as e:
            st.error(f"The model call failed: {e}")
            st.stop()
    st.session_state.result = {"major": major, "model": model, "hist": hist, "terms": plan_terms,
                               "reply": reply, "usage": usage}

if (r := st.session_state.get("result")) and r["major"] == major:
    st.header("Your plan: " + " and ".join(r["terms"]))
    plan = H.parse_plan(r["reply"])
    left, right = st.columns([3, 2], gap="large")
    left.markdown(re.sub(r"```json\s*\{.*?\}\s*```", "", r["reply"], flags=re.S))
    with right:
        st.subheader("Rule check")
        if plan is None:
            st.warning("The reply had no plan in the expected format, so it couldn't be checked.")
        else:
            report = CHECKERS[r["major"]].check_plan(r["hist"], plan)
            for term, code, why in report.problems:
                st.error(f"{term}: {code or ''} {why}".replace("  ", " "))
            if not report.problems:
                st.success("No rule problems: every course is in the catalog, prerequisites are met, nothing is"
                           " repeated, and no quarter is over the 19-unit cap.")
            for term, code, why in report.warnings:
                st.warning(f"{term}: {code} {why}. Check the registrar's schedule.")
            st.markdown(report.markdown())
        u = r["usage"]
        st.caption(f"{MODELS[r['model']]} took {u['seconds']:.0f}s and cost about ${H.cost(r['model'], u):.3f}.")
