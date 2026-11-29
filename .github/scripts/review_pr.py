"""Review a PR diff with Claude through the Cursor SDK and emit a structured JSON verdict."""

from __future__ import annotations

import json
import os
import sys
import tempfile

from cursor_sdk import Agent, AgentOptions, CursorAgentError, LocalAgentOptions

MAX_DIFF_CHARS = 60_000
MAX_ATTEMPTS = 2
DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = """\
You are reviewing a pull request for DegreePath (a UC Davis Streamlit course-planning app).
The repo owner is away for the holidays and wants PRs auto-approved and merged UNLESS something serious is flagged.

Flag ONLY serious issues:
- Leaked secrets, API keys, passwords, or `.env` files.
- Personal data in `data/histories/` (real student names, student IDs, emails, or grades).
- Broken Python syntax, crashes, or clear logic bugs that would break `app.py`, `planner.py`, `checker.py`, or the live Streamlit deployment.
- Corrupt JSON or broken schema in `data/`.
- Changes that weaken or delete tests or tamper with `.github/workflows/`.

Do NOT block on minor style nits, naming preferences, or small refactors.

Respond with ONLY a raw JSON object (no markdown fences) matching:
{"approve": true or false, "serious_issues": ["..."], "summary": "1-2 sentence plain summary"}
Set "approve" to true only when "serious_issues" is empty.
"""


def call_cursor(api_key: str, model: str, prompt: str) -> dict:
    # The diff is untrusted, so the agent gets no tools and an empty folder.
    with tempfile.TemporaryDirectory() as empty:
        run = Agent.prompt(
            f"<instructions>\n{SYSTEM_PROMPT}</instructions>\n\n{prompt}",
            AgentOptions(api_key=api_key, model=model, tools=[], local=LocalAgentOptions(cwd=empty)),
        )
    if run.status != "finished":
        raise ValueError(f"Cursor run {run.id} ended as {run.status}")

    text = (run.result or "").strip()
    print(f"Raw reply from run {run.id}:\n{text or '(empty)'}", file=sys.stderr)

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError(f"No JSON object in reply: {text[:200]!r}")
    result = json.loads(text[start : end + 1])
    if not isinstance(result.get("approve"), bool) or not isinstance(
        result.get("serious_issues"), list
    ):
        raise ValueError(f"Unexpected review payload: {result}")
    return result


def main() -> int:
    api_key = os.environ.get("CURSOR_API_KEY", "").strip()
    if not api_key:
        print("CURSOR_API_KEY is not set", file=sys.stderr)
        return 1

    out_path = sys.argv[1] if len(sys.argv) > 1 else "review_result.json"
    diff = sys.stdin.read()
    title = os.environ.get("PR_TITLE", "")
    body = os.environ.get("PR_BODY", "")
    tests_passed = os.environ.get("TESTS_PASSED", "true").lower() == "true"

    truncated = len(diff) > MAX_DIFF_CHARS
    if truncated:
        diff = diff[:MAX_DIFF_CHARS] + "\n\n[DIFF TRUNCATED]"

    prompt = (
        f"PR Title: {title}\n"
        f"PR Description:\n{body or '(none)'}\n\n"
        f"Unit tests passed: {tests_passed}\n"
        f"Diff truncated: {truncated}\n\n"
        f"Diff:\n{diff}"
    )

    model = os.environ.get("REVIEW_MODEL", DEFAULT_MODEL)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            verdict = call_cursor(api_key, model, prompt)
            break
        except (CursorAgentError, ValueError, json.JSONDecodeError) as exc:
            print(f"Review attempt {attempt} failed: {exc}", file=sys.stderr)
            verdict = {
                "approve": False,
                "serious_issues": [f"Automated review failed to run cleanly: {exc}"],
                "summary": "Could not complete automated review; leaving PR open for manual check.",
            }

    if not tests_passed:
        verdict["approve"] = False
        verdict["serious_issues"].insert(0, "Unit tests (`unittest`) failed.")

    if verdict["serious_issues"]:
        verdict["approve"] = False

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)

    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
