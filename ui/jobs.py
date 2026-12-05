"""Background streaming jobs for the main plan and the two alternatives, plus their live status fragments.

The `run_*` workers run on daemon threads and touch no Streamlit APIs; they only mutate the job dicts that the
`render_*_status` fragments poll from session state.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

import planner as P
from ui.formatting import MODELS, merge_alternative_results, variant_label


def _stream_into_state(state, model, system, prompt, cancel_check, fallback=P.FALLBACK, track_fallback=False):
    """Stream one planner reply into `state`, recording phase, progress counts, and the final result."""
    def on_event(kind, payload):
        if kind == "phase":
            state["phase"] = payload
        elif kind == "thinking":
            state["phase"] = "thinking"
            state["thinking_chars"] += len(payload)
        elif kind == "text":
            state["phase"] = "writing"
            state["text_chars"] += len(payload)
        elif kind == "fallback" and track_fallback:
            state["fallback_from"] = state["used_model"]
            state["used_model"] = payload
            state["phase"] = "connecting"

    try:
        reply, usage, used = P.stream_ask_with_fallback(
            model,
            system,
            [prompt],
            on_event=on_event,
            cancel_check=cancel_check,
            fallback=fallback,
        )
        if cancel_check():
            state["phase"] = "cancelled"
        else:
            state["reply"] = reply
            state["usage"] = usage
            state["used_model"] = used
            state["phase"] = "done"
    except P.Cancelled:
        state["phase"] = "cancelled"
    except (RuntimeError, OSError, KeyError) as e:
        state["error"] = str(e)
        state["phase"] = "error"
    finally:
        state["done"] = True


def run_plan_job(job, system, prompt):
    """Background worker for streaming plan generation, with the free-tier fallback model."""
    _stream_into_state(job, job["model"], system, prompt, lambda: job["cancelled"], track_fallback=True)


def run_alt_jobs(alt_job, system, prompts):
    """Background worker for streaming Plan B and Plan C in parallel without using Gemini fallback quota."""
    def run_one(name, prompt):
        _stream_into_state(
            alt_job["variants"][name], alt_job["model"], system, prompt, lambda: alt_job["cancelled"], fallback=None
        )

    try:
        if prompts:
            with ThreadPoolExecutor(len(prompts)) as pool:
                futs = [pool.submit(run_one, name, prompt) for name, prompt in prompts.items()]
                for fut in futs:
                    fut.result()
    finally:
        alt_job["done"] = True


def create_plan_job(major, model, hist, plan_terms, mix, input_sig, extra, times_text, ranked_count):
    return {
        "id": time.time_ns(),
        "major": major,
        "model": model,
        "hist": hist,
        "terms": list(plan_terms),
        "mix": dict(mix),
        "input_sig": input_sig,
        "extra": extra,
        "times_text": times_text,
        "ranked_count": ranked_count,
        "started": time.time(),
        "phase": "connecting",
        "used_model": model,
        "fallback_from": None,
        "text_chars": 0,
        "thinking_chars": 0,
        "cancelled": False,
        "reply": None,
        "usage": None,
        "error": None,
        "done": False,
    }


def create_alt_job(result_id, model, term_count, alt_prompts):
    return {
        "id": time.time_ns(),
        "result_id": result_id,
        "model": model,
        "term_count": term_count,
        "started": time.time(),
        "cancelled": False,
        "done": False,
        "variants": {
            name: {
                "phase": "connecting",
                "text_chars": 0,
                "thinking_chars": 0,
                "reply": None,
                "usage": None,
                "used_model": model,
                "error": None,
                "done": False,
            }
            for name in alt_prompts
        },
    }


@st.fragment(run_every=0.5)
def render_plan_job_status():
    job = st.session_state.get("plan_job")
    if not job:
        return
    elapsed = int(time.time() - job["started"])
    if not job["done"]:
        with st.status(f"Building and checking your plan ({elapsed}s)…", expanded=True, state="running"):
            st.markdown("1. **Done** — Checked your courses and remaining requirements")
            if job["ranked_count"]:
                st.markdown(f"2. **Done** — Shortlisted {job['ranked_count']} eligible courses with offering likelihood")
            else:
                st.markdown("2. **Done** — Prepared catalog rules for your major")
            if job["fallback_from"]:
                st.caption(f"Primary planner didn't respond; switched to {MODELS[job['used_model']]}.")
            if job["phase"] == "writing":
                st.markdown(f"3. **In progress** — Drafting your quarter schedule ({job['text_chars']:,} chars)…")
            elif job["phase"] == "thinking":
                st.markdown(f"3. **In progress** — Checking prerequisites, offerings, and unit caps ({elapsed}s)…")
            else:
                st.markdown(f"3. **In progress** — Contacting planner ({elapsed}s)…")
            st.markdown("4. **Next** — Verify every course against 2026-27 catalog rules & class times")
            st.caption("Keep this tab open — this usually takes 40 to 90 seconds. Editing other fields won't cancel this run.")
            if st.button("Cancel", key=f"cancel_job_{job['id']}"):
                job["cancelled"] = True
                st.session_state.pop("plan_job", None)
                st.rerun(scope="app")
        return

    st.session_state.pop("plan_job", None)
    if job["phase"] == "cancelled":
        st.rerun(scope="app")
    elif job["phase"] == "error":
        st.session_state["plan_error"] = job["error"]
        st.rerun(scope="app")
    else:
        st.session_state.pop("plan_error", None)
        st.session_state.pop("active_variant", None)
        st.session_state["result"] = {
            "id": job["id"],
            "major": job["major"],
            "model": job["used_model"],
            "requested_model": job["model"],
            "hist": job["hist"],
            "terms": job["terms"],
            "mix": job["mix"],
            "input_sig": job["input_sig"],
            "extra": job.get("extra", ""),
            "times_text": job.get("times_text", ""),
            "reply": job["reply"],
            "usage": job["usage"],
            "variants": {
                "Plan A": {
                    "label": variant_label("Plan A", len(job["terms"])),
                    "reply": job["reply"],
                    "usage": job["usage"],
                    "model": job["used_model"],
                    "error": None,
                }
            },
            "alt_ran": False,
            "alt_errors": [],
            "alt_skipped_dups": 0,
        }
        st.rerun(scope="app")


@st.fragment(run_every=0.5)
def render_alt_job_status():
    alt_job = st.session_state.get("alt_job")
    if not alt_job:
        return
    elapsed = int(time.time() - alt_job["started"])
    if not alt_job["done"]:
        with st.status(f"Building 2 alternative plans ({elapsed}s)…", expanded=True, state="running"):
            for name, state in alt_job["variants"].items():
                label = variant_label(name, alt_job["term_count"])
                if state["phase"] == "done":
                    st.markdown(f"- **{label}** — Done")
                elif state["phase"] == "error":
                    st.markdown(f"- **{label}** — Failed")
                elif state["phase"] == "writing":
                    st.markdown(f"- **{label}** — Drafting schedule ({state['text_chars']:,} chars)…")
                elif state["phase"] == "thinking":
                    st.markdown(f"- **{label}** — Checking alternatives and rules ({elapsed}s)…")
                else:
                    st.markdown(f"- **{label}** — Contacting planner ({elapsed}s)…")
            st.caption("Both alternatives stream in parallel and reuse your cached catalog (~30 to 60 seconds).")
            if st.button("Cancel alternatives", key=f"cancel_alt_{alt_job['id']}"):
                alt_job["cancelled"] = True
                st.session_state.pop("alt_job", None)
                st.rerun(scope="app")
        return

    st.session_state.pop("alt_job", None)
    r = st.session_state.get("result")
    if not alt_job["cancelled"] and r and r.get("id") == alt_job["result_id"]:
        merged, errors, skipped = merge_alternative_results(r["variants"], alt_job["variants"], len(r["terms"]))
        r["variants"] = merged
        r["alt_errors"] = errors
        r["alt_skipped_dups"] = skipped
        r["alt_ran"] = True
    st.rerun(scope="app")
