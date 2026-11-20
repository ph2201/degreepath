# DegreePath AI

UC Davis AI Collective (AIC) project: an AI-powered degree planner for UC Davis students.

## Web app

[app.py](app.py) is the DegreePath app. Pick a major (CS, NPB, or Data Science) and track, enter your courses one quarter per line or load an anonymous example student, and ask for a plan for the next quarters. Before you ask, it shows which major requirements you've met; afterwards, the checker lists rule problems and offering warnings next to the plan. The app and the model comparison below use the same prompt and model calls, both from [planner.py](planner.py). The app uses Claude Haiku 5.5 by default (about a minute and 1 cent per plan), or Gemini 3 Flash on the free tier.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.address localhost
```

It needs `ANTHROPIC_API_KEY` (or `GEMINI_API_KEY`) in `.env`. `--server.address localhost` keeps the app off the local network, so nobody else can spend the key.

The deployed copy runs on Streamlit Community Cloud from this repo. Its keys live in the app's Secrets settings (the same names as in `.env`, written as TOML), never in the repo. The Secrets also set `APP_PASSWORD`, a shared password visitors enter before they can use the app; ask Philip for it. Ryan's Anthropic key has a spend limit.

## Dataset

[data/ucd_cs_bs_2026-27.json](data/ucd_cs_bs_2026-27.json) comes from the 2026-27 UC Davis General Catalog (retrieved Nov 11, 2026):

- `meta`: catalog year, retrieval date, source URLs, and a coverage note listing what's missing.
- `degree_requirements.requirements`: `REQ-1` to `REQ-9`. These cover calculus, linear algebra, lower division ECS, lab science, required upper division ECS, ECS 120 or 122B, probability, upper division composition, and the elective rules.
- `policies`: `POL-1` to `POL-8`. These cover the 180-unit minimum, College of Engineering rules, catalog rights, composition, senior residence, full-time load, registration unit caps, and internship and special study limits.
- `courses`: 227 courses, covering every undergraduate ECS course, every elective-eligible course outside ECS, the UWP writing courses, and key prerequisites. Each has `code`, `title`, `units`, `description`, `prerequisites`, `enrollment_restrictions`, `credit_limitations`, `grade_mode`, `general_education`, and `learning_activities` where the catalog lists them.

Each course also has `offered`: up to the five most recent quarters it was taught, from the [Cattlelog](https://daviscattlelog.com) course API (records start in Fall 2022 and skip Spring and Fall 2026). It does not include the official schedule of future quarters, instructors, seats or waitlists, GE requirement details, degree audits, or petition decisions on transfer credit.

[data/ucd_npb_bs_2026-27.json](data/ucd_npb_bs_2026-27.json) has the same shape for the Neurobiology, Physiology, & Behavior B.S. (College of Biological Sciences). Its 191 courses cover every undergraduate NPB course and every course named in the requirements, the four track lists, and the college English composition list. Eight courses in the requirements are discontinued and have no entry.

`python3 data/build_dataset.py [cs] [npb] [ds] [index]` rebuilds them from catalog.ucdavis.edu and Cattlelog using only the standard library and `curl`. To add another major, add an entry to `MAJORS` in that script. Every requirement has a machine-readable `check` (the script's docstring lists the forms) next to the human-readable `rule`. `index` writes [data/ucd_course_index_2026-27.json](data/ucd_course_index_2026-27.json), every course in the catalog (code, title, units, prerequisites), so the checker can tell real GE courses from invented ones.

[checker.py](checker.py) checks a plan against any of these datasets: prerequisites, unit caps, and which requirements are still missing. It also warns when a course is placed in a Fall, Winter or Spring quarter that its recent offering history skips (with at least 3 recorded quarters to go on). `python3 checker.py data/ucd_npb_bs_2026-27.json data/histories/<file>.json` prints a quick audit.

## Model comparison

[eval/harness.py](eval/harness.py) compares models on the same tests: plan tests that hide the end of a real history and ask for the next quarters (scored by the checker, and against what the student actually took), plus the red-team prompts in [eval/redteam.json](eval/redteam.json), graded by Claude Sonnet 5.5 against a rubric. `python3 eval/harness.py gemini-3-flash haiku-5.5` runs both; replies are saved in `eval/results/raw/` and reused, and [eval/results/summary.md](eval/results/summary.md) has the table. It needs `GEMINI_API_KEY` and `ANTHROPIC_API_KEY` in `.env`.

[data/histories/](data/histories/) holds anonymous course histories (no names, IDs, or grades) for testing, one file per student, in the shape of [TEMPLATE.json](data/histories/TEMPLATE.json). `major` is the dataset key (`cs`, `npb` or `ds`), `track` is the NPB track or, for `ds`, either `Data Science B.S.` or `Statistics B.S. (Statistical Data Science track)`, and `equivalents` maps transfer or petitioned courses to the catalog course they count as. We collect them with a [Google Form](https://forms.gle/8HgRcMr52rVgHWoZ7). Raw transcripts go in `data/histories/raw/`, which git ignores.

## Layout

- `data/`: the CS, NPB and Data Science catalog datasets (Data Science covers the Data Science B.S. and the Statistics B.S. Statistical Data Science track), the build script, and `histories/` (anonymous test histories and the template).
- `app.py`: the Streamlit web app.
- `checker.py`: the rule-based plan checker for any major dataset.
- `planner.py`: the dataset loading, prompt and model calls that the app and the model comparison share.
- `eval/`: the model comparison harness, red-team prompts, and results.
- `docs/MODEL_CHOICE.md`: why DegreePath uses Claude Haiku 5.5, with the comparison results.
- `requirements.txt`: Python dependencies for running the app locally.
