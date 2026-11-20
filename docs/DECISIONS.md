# Design decisions and constraints

This file records why parts of DegreePath exist when the code and `README.md` cannot show the reason.

## Model choice

DegreePath defaults to Claude Haiku 5.5 (`claude-haiku-5-5`) with Gemini 3 Flash (`gemini-3-flash-preview`) as the free fallback.

We compared four models on five real student plan cuts and 14 trick prompts that tested fake courses, prompt injections, false premises, discontinued series, and impossible graduation timelines. Across three repeat runs (57 requests per model), Claude Haiku 5.5 made zero checker errors in 15 plans and passed 14 of 14 trick prompts in every run for $0.27 total, averaging 34 seconds per request and about $0.006 per plan with prompt caching. Gemini 3 Flash made four prerequisite errors across 15 plans (ECS 120 before ECS 036C and upper division UWP before UWP 001) and passed 13, 13, and 12 of 14 trick prompts. Gemini answers in about 14 seconds on a free tier capped at 20 requests per day, so it remains the fallback.

Claude Opus 5.5 ($2.13 for one baseline run) and Claude Fable 5.2 ($4.13) made no fewer checker errors than Haiku ($0.11) on the same tests. Paying 20 to 40 times more gave no accuracy gain.

Haiku runs with high thinking effort, so a single plan can take up to two minutes. The extra entries in `planner.py` (`sonnet-5.5`, `opus-5.5`, and `fable-5.2`) stay because the local evaluation script imports `MODELS` and uses `sonnet-5.5` as its rubric grader.

## Direct HTTP in `planner.py`

`planner.py` calls the Anthropic and Gemini REST APIs with the standard library's `urllib.request` instead of provider SDKs. That keeps `requirements.txt` minimal and lets one function handle Anthropic ephemeral prompt caching and Gemini thinking token accounting without SDK churn.

## Checker rules and limits

- **Tri-state prerequisites in `checker.py`.** `prereq_met` returns `None` when a rule hinges on a non-course condition (unit totals, class standing, consent of instructor, ELWR, or "N courses from a list") or unparseable catalog prose. Substituting both `True` and `False` for `UNKNOWN` avoids guessing when non-course conditions control the outcome.
- **Season warnings use `MIN_OFFERINGS = 3`.** Cattlelog records start in Fall 2022 and omit Spring 2026 and Fall 2026. Fewer than three recorded quarters is too little history to claim a course skips a season. Even above three, the offering record is incomplete, so season mismatches are warnings rather than plan errors.
- **Elective search cap (`EXACT_PICK_POOL_LIMIT = 14`).** `itertools.combinations` grows too slowly past 14 eligible courses, so larger elective pools take the first `k` sorted candidates instead of searching every subset.
- **No petition logic.** `checker.py` never approves transfer credit or substitutions because those are advisor decisions outside the catalog. Approved substitutions enter through a history's `equivalents` map.

## Dataset scope and quirks

- **Combined Data Science dataset.** `data/ucd_ds_bs_2026-27.json` holds both the Data Science B.S. and the Statistics B.S. (Statistical Data Science track) under the `ds` key because the two degrees share calculus, linear algebra, STA 108, STA 141A, and the machine learning requirement. Requirements mapped to `null` for a track are dropped from `Checker.audit` so met counts stay accurate.
- **Full catalog index.** Each major dataset stores only in-major, elective, and key prerequisite courses (about 185 to 227 courses). `data/ucd_course_index_2026-27.json` stores all 10,365 catalog courses so `checker.py` can separate real GE courses from invented codes.
- **Discontinued and missing courses.** Several historical student records contain courses retired before the 2026-27 catalog (`BIS 002A` to `BIS 002C` and `MIC 102` in NPB), and the statistics department's Data Science domain-emphasis list names `ECI 119`, which has no catalog entry. Those codes have no course object in the JSON datasets.
- **Why `planner.py` skips `TEMPLATE.json`.** A local gitignored `TEMPLATE.json` can exist in `data/histories/` with id `cs-01`, so `load_histories` filters it out by name.

## Deployment password gate

Streamlit Community Cloud allows only one private app per account, and private apps require invited viewers to sign in. `app.py` checks `APP_PASSWORD` from Streamlit Secrets so a public deployment can still restrict API usage to people with the shared password.
