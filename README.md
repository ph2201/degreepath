# DegreePath AI

UC Davis AI Collective (AIC) project: an AI-powered degree planner for UC Davis students.

## Web app

**Live app:** https://degreepath.streamlit.app/ — password: `<set-in-streamlit-secrets>`

[app.py](app.py) is the DegreePath app. Pick a major (CS, NPB, or Data Science) and track, enter your courses one quarter per line or load an anonymous example student, and ask for a plan for the next quarters. Before you ask, it shows which major requirements you've met; afterwards, the checker lists rule problems and offering warnings next to the plan. The app and the model comparison below use the same prompt and model calls, both from [planner.py](planner.py). The app uses Claude Haiku 5.5 by default (about a minute and 1 cent per plan), or Gemini 3 Flash on the free tier.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.address localhost
```

It needs `ANTHROPIC_API_KEY` (or `GEMINI_API_KEY`) in `.env`. `--server.address localhost` keeps the app off the local network, so nobody else can spend the key.

The deployed copy runs on Streamlit Community Cloud from this repo. Its API keys and `APP_PASSWORD` live in the app's Secrets settings (the same names as in `.env`, written as TOML); never commit API keys to the repo.

## Dataset

[data/ucd_cs_bs_2026-27.json](data/ucd_cs_bs_2026-27.json) comes from the 2026-27 UC Davis General Catalog (retrieved Nov 11, 2026):

- `meta`: catalog year, retrieval date, source URLs, and a coverage note listing what's missing.
- `degree_requirements.requirements`: `REQ-1` to `REQ-9`. These cover calculus, linear algebra, lower division ECS, lab science, required upper division ECS, ECS 120 or 122B, probability, upper division composition, and the elective rules.
- `policies`: `POL-1` to `POL-8`. These cover the 180-unit minimum, College of Engineering rules, catalog rights, composition, senior residence, full-time load, registration unit caps, and internship and special study limits.
- `courses`: 227 courses, covering every undergraduate ECS course, every elective-eligible course outside ECS, the UWP writing courses, and key prerequisites. Each has `code`, `title`, `units`, `description`, `prerequisites`, `enrollment_restrictions`, `credit_limitations`, `grade_mode`, `general_education`, and `learning_activities` where the catalog lists them.

Each course also has `offered`: up to the five most recent quarters it was taught, from the [Cattlelog](https://daviscattlelog.com) course API (records start in Fall 2022 and skip Spring and Fall 2026). It does not include the official schedule of future quarters, instructors, seats or waitlists, GE requirement details, degree audits, or petition decisions on transfer credit.

[data/ucd_npb_bs_2026-27.json](data/ucd_npb_bs_2026-27.json) has the same shape for the Neurobiology, Physiology, & Behavior B.S. (College of Biological Sciences). Its 191 courses cover every undergraduate NPB course and every course named in the requirements, the four track lists, and the college English composition list. Eight courses in the requirements are discontinued and have no entry.

`python3 data/build_dataset.py [cs] [npb] [ds] [index]` rebuilds them from catalog.ucdavis.edu and Cattlelog using only the standard library. To add another major, add an entry to `MAJORS` in that script. Every requirement has a machine-readable `check` next to the human-readable `rule`. `index` writes [data/ucd_course_index_2026-27.json](data/ucd_course_index_2026-27.json), every course in the catalog (code, title, units, prerequisites), so the checker can tell real GE courses from invented ones.

[checker.py](checker.py) checks a plan against any of these datasets: prerequisites, unit caps, and which requirements are still missing. It also warns when a course is placed in a Fall, Winter or Spring quarter that its recent offering history skips (with at least 3 recorded quarters to go on). `python3 checker.py data/ucd_npb_bs_2026-27.json data/histories/<file>.json` prints a quick audit.

## Course-ranking random forest

[ml/ranker.py](ml/ranker.py) ranks real catalog courses for a student before the LLM writes the plan, so the plan prompt starts from courses that exist and that students like them actually took. The candidates are every course in the major's dataset that the student hasn't taken and whose prerequisites are met. A random forest scores each one from 15 features: whether it fills a still-missing requirement, how many needed courses it unlocks, whether it follows from the latest quarter, whether it's offered in the next quarter's season, and how similar it is to the student's past courses (plus any interests they type in). The app shows the top 15 and adds them to the plan prompt; the "Rank courses with the random forest first" checkbox turns this off.

Training data comes from the anonymous histories: each history is cut after every quarter, and a candidate counts as a positive if the student took it in the next two quarters. [ml/tune.py](ml/tune.py) picks the forest's settings (tree depth, leaf size, features per split, class weighting) by leave-one-student-out grid search, compares the result with a hand-written ranking, and writes the chosen settings to [ml/params.json](ml/params.json) and the scores to [ml/results.md](ml/results.md). The app retrains on start-up with those settings (a few seconds), so no model file is stored. Rerun `python ml/tune.py` whenever new histories arrive.

[ml/feature_matrix.py](ml/feature_matrix.py) exports the forest's training data: one row per student, cut and candidate course, the 15 features, and the `took_it` label. `python ml/feature_matrix.py` writes `ml/output/feature_matrix.csv` and `ml/output/feature_matrix.png`, a figure with the matrix's size, a heatmap of sample rows for one student, and each feature's average for taken and not-taken courses. `--student`, `--cut` and `--rows` pick the sample; `--show` also displays the figure (inline in Colab). `ml/output/` is not committed.

## Model comparison

[eval/harness.py](eval/harness.py) compares models on the same tests: plan tests that hide the end of a real history and ask for the next quarters (scored by the checker, and against what the student actually took), plus the red-team prompts in [eval/redteam.json](eval/redteam.json), graded by Claude Sonnet 5.5 against a rubric. `python3 eval/harness.py gemini-3-flash haiku-5.5` runs both; replies are saved in `eval/results/raw/` and reused (that folder stays local, so a fresh clone calls the APIs again), and [eval/results/summary.md](eval/results/summary.md) has the table. It needs `GEMINI_API_KEY` and `ANTHROPIC_API_KEY` in `.env`.

[data/histories/](data/histories/) holds anonymous course histories (no names, IDs, or grades) for testing, one JSON file per student. `major` is the dataset key (`cs`, `npb`, or `ds`), `track` is the NPB track or Data Science track, and `equivalents` maps transfer or petitioned courses to catalog codes.

## Layout

- `data/`: the CS, NPB, and Data Science catalog datasets (Data Science covers the Data Science B.S. and the Statistics B.S. Statistical Data Science track), the build script, and `histories/` (anonymous test histories).
- `app.py`: the Streamlit web app.
- `checker.py`: the rule-based plan checker for any major dataset.
- `planner.py`: the dataset loading, prompt and model calls that the app and the model comparison share.
- `ml/`: the course-ranking random forest, its tuning script, chosen settings and results.
- `eval/`: the model comparison harness, red-team prompts, and results.
- `docs/DECISIONS.md`: design choices, model comparison numbers, and external constraints that cannot be inferred from the code.
- `docs/WEBSITE_PLAN.md`: the plan for the final web page and where each algorithm runs in it.
- `requirements.txt`: Python dependencies for running the app locally.
- `.github/`: CODEOWNERS and the workflow that tests, reviews and merges pull requests.
