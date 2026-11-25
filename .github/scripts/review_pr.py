"""Review a PR diff with Claude and emit a structured JSON verdict."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

MAX_DIFF_CHARS = 60_000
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


def call_anthropic(api_key: str, model: str, prompt: str) -> dict:
    payload = json.dumps({
        "model": model,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    text = "".join(
        block.get("text", "")
        for block in body.get("content", [])
        if block.get("type") == "text"
    ).strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    result = json.loads(text)
    if not isinstance(result.get("approve"), bool) or not isinstance(
        result.get("serious_issues"), list
    ):
        raise ValueError(f"Unexpected review payload: {result}")
    return result


def main() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("ANTHROPIC_API_KEY is not set", file=sys.stderr)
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

    model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
    try:
        verdict = call_anthropic(api_key, model, prompt)
    except (urllib.error.URLError, ValueError, json.JSONDecodeError) as exc:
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
