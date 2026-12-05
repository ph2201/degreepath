"""Session-state callbacks and the password gate."""
import hmac
import os

import streamlit as st

import planner as P
from oasis import parse_oasis

RECORD_FIELDS = ("record", "units", "notes", "_example_record", "_example_equivalents")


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
    entered = st.text_input("Password", type="password", help="Ask the DegreePath team for the showcase password.")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state.unlocked = True
        st.rerun()
    if entered:
        st.error("That password didn't match.")
    st.stop()


def load_example(major, examples):
    ex_id = st.session_state.get(f"example_{major}", "")
    h = examples.get(ex_id)
    if h:
        text = "\n".join(P.term_lines(h))
        st.session_state.record = text
        st.session_state._example_record = text
        st.session_state._example_equivalents = dict(h.get("equivalents") or {})
        st.session_state.units = h.get("units_completed")
        if h.get("track"):
            st.session_state[f"track_{h['major']}"] = h["track"]


def switch_major():
    """Give each major its own record: stash the old major's inputs and bring back the new one's.

    Switching back restores what the student typed, so a mistaken tap in the Major menu loses nothing.
    """
    ss = st.session_state
    old, new = ss.get("_major"), ss.major_select
    if old and old != new:
        saved = {k: ss.get(k) for k in RECORD_FIELDS}
        saved["picks"] = {k: v for k, v in ss.items() if k.startswith(f"add_{old}_") and v}
        saved["example"] = ss.get(f"example_{old}", "")
        ss[f"_saved_{old}"] = saved
    clear_record(new)
    if saved := ss.pop(f"_saved_{new}", None):
        for k in RECORD_FIELDS:
            ss[k] = saved[k]
        ss.update(saved["picks"])
        ss[f"example_{new}"] = saved["example"]
    ss._major = new


def load_oasis():
    record, units = parse_oasis(st.session_state.get("oasis", ""))
    if not record:
        st.session_state.oasis_error = True
        return
    st.session_state.oasis_error = False
    st.session_state.record = record
    st.session_state._example_record = None
    st.session_state._example_equivalents = {}
    if units is not None:
        st.session_state.units = units


def clear_record(major):
    st.session_state.record = ""
    st.session_state.units = None
    st.session_state.notes = ""
    st.session_state[f"example_{major}"] = ""
    st.session_state._example_record = None
    st.session_state._example_equivalents = {}
    if old_alt := st.session_state.pop("alt_job", None):
        old_alt["cancelled"] = True
    st.session_state.pop("active_variant", None)
    st.session_state.pop("result", None)
    st.session_state.pop("plan_error", None)
    for k in list(st.session_state):
        if k.startswith(f"add_{major}_"):
            st.session_state[k] = False


def added(code, key):
    st.toast(f"{'Added' if st.session_state[key] else 'Removed'} {code}")
