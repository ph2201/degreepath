# DegreePath AI

UC Davis AI Collective (AIC) project: a verified AI degree planner for UC Davis undergraduates.

DegreePath combines a deterministic 2026-27 catalog rule checker, two scikit-learn random forests (course ranking and offering prediction), TF-IDF interest matching, a class-time clash solver, and streaming LLM schedule generation (Claude Haiku 5.5 with Gemini 3 Flash fallback). Every generated plan is verified against real catalog courses, prerequisite boolean trees, no-credit repeat rules, the 19-unit cap, and published class meeting times before it is shown.

![DegreePath system architecture](docs/system-diagram.png)

## Highlights

- **Deterministic catalog checker ([checker.py](checker.py)):** parses UC Davis prerequisite expressions (tri-state logic for non-course conditions like consent or class standing), cross-listed twins, catalog no-credit repeat clauses, 19-unit registration caps, and seasonal offering warnings across **10,365** 2026-27 UC Davis courses (CS B.S., NPB B.S. across 4 tracks, Data Science B.S., and Statistics B.S. Statistical Data Science track).
- **Two ML models + interest matching ([ml/](ml/)):**
  - **Course-ranking random forest ([ml/ranker.py](ml/ranker.py)):** 15 features, **0.73 Recall@10** vs **0.56** hand-written rules and **0.42** popularity baseline in leave-one-student-out evaluation ([ml/results.md](ml/results.md)).
  - **Offering-prediction random forest ([ml/offering.py](ml/offering.py)):** predicts whether a course will be offered in a future season (**80%** 5-fold CV accuracy, **0.86** AUC vs **71%** rule baseline; [ml/offering_results.md](ml/offering_results.md)).
  - **Interest matching ([ml/interests.py](ml/interests.py)):** TF-IDF over catalog descriptions, topic tiles, goals, and free text blended with readiness scores.
- **Class-time clash solver ([class_times.py](class_times.py)):** checks whether a conflict-free section combination exists across published Winter/Spring 2027 schedules.
- **Evaluated LLM planner ([planner.py](planner.py), [eval/](eval/)):** direct standard-library HTTP with SSE streaming and Anthropic prompt caching; **0 checker problems across 27 Haiku 5.5 plans** and **13.7/14** red-team prompts passed ([eval/results/summary.md](eval/results/summary.md)).
- **131 unit tests ([tests/](tests/))** covering the rule checker, prerequisite parser, clash solver, OASIS transcript parser, ML pipelines, eval harness, and streaming UI helpers.

## Web app

**Live demo:** https://degreepath.streamlit.app/ *(password-gated to protect API credits; run locally with your own key below)*

[app.py](app.py) is the Streamlit app. Pick a major (CS, NPB, or Data Science) and track, enter courses one quarter per line (or paste from OASIS — names, IDs, and grades are stripped in the browser — or load an example student), pick interests, and generate a verified multi-quarter plan. The app uses Claude Haiku 5.5 by default (~1 minute and ~$0.01 per plan) with automatic fallback to Gemini 3 Flash.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.address localhost
```

Set `ANTHROPIC_API_KEY` (and/or `GEMINI_API_KEY`) in `.env`. `--server.address localhost` keeps the app off the local network. When deployed on Streamlit Community Cloud, API keys and an optional `APP_PASSWORD` live in Streamlit Secrets (TOML); never commit keys to the repo.

Run the full test suite:

```bash
.venv/bin/python -m unittest discover -s tests
```

## Datasets

[data/build_dataset.py](data/build_dataset.py) rebuilds the 2026-27 UC Davis General Catalog datasets and Cattlelog offering histories using only the Python standard library:

```bash
python3 data/build_dataset.py [cs] [npb] [ds] [index]
```

- [data/ucd_cs_bs_2026-27.json](data/ucd_cs_bs_2026-27.json): CS B.S. requirements (`REQ-1` to `REQ-9`), policies (`POL-1` to `POL-8`), and 227 courses.
- [data/ucd_npb_bs_2026-27.json](data/ucd_npb_bs_2026-27.json): NPB B.S. (4 tracks) and 191 courses.
- [data/ucd_ds_bs_2026-27.json](data/ucd_ds_bs_2026-27.json): Data Science B.S. & Statistics B.S. (Statistical Data Science track) and 185 courses.
- [data/ucd_course_index_2026-27.json](data/ucd_course_index_2026-27.json): all 10,365 catalog courses so the checker distinguishes real GE courses from hallucinated codes.
- Each course includes `offered` (up to the 5 most recent quarters taught, from the [Cattlelog](https://daviscattlelog.com) API).

> **Note on example histories:** To protect student privacy, [data/histories/](data/histories/) in this public repository contains **synthetic example histories** for local demo and testing. The evaluation metrics reported in [ml/results.md](ml/results.md) and [eval/results/summary.md](eval/results/summary.md) were measured on the private 11-student UC Davis cohort.

## Course-ranking & offering random forests

- [ml/ranker.py](ml/ranker.py): scores eligible untaken courses using 15 features (missing requirements filled, downstream courses unlocked, continuity from the latest quarter, seasonal offering history, and similarity to past courses). [ml/tune.py](ml/tune.py) runs leave-one-student-out grid search and writes [ml/params.json](ml/params.json) and [ml/results.md](ml/results.md).
- [ml/feature_matrix.py](ml/feature_matrix.py): exports the training feature matrix (`ml/output/feature_matrix.csv` and `ml/output/feature_matrix.png`).
- [ml/offering.py](ml/offering.py): predicts future-quarter course offering probability from recent Cattlelog timelines and compares against the Winter 2027 schedule.

## Model comparison

[eval/harness.py](eval/harness.py) compares models on holdout quarter-planning tests (scored by `checker.py` and against held-out choices) plus 14 red-team prompts in [eval/redteam.json](eval/redteam.json) graded by Claude Sonnet 5.5 against rubrics.

```bash
python3 eval/harness.py gemini-3-flash haiku-5.5
```

## Layout

- `app.py`: Streamlit web app entrypoint.
- `ui/`: Streamlit views, styling (`styles.css`), pure formatting/HTML helpers, sidebar, state callbacks, and background streaming jobs.
- `checker.py`: deterministic rule-based degree auditor and plan verifier.
- `planner.py`: shared dataset loading, prompt construction, SSE streaming, and LLM fallback logic.
- `class_times.py`: UC Davis schedule parser and backtracking section clash solver.
- `oasis.py`: browser-side OASIS transcript paste parser (strips names, IDs, grades, and withdrawals).
- `ml/`: course-ranking forest, offering-prediction forest, TF-IDF interest matcher, tuning scripts, and results.
- `data/`: 2026-27 catalog datasets, dataset builder, interest tiles, class times, and synthetic example histories.
- `eval/`: evaluation harness, red-team suite, and benchmark summary.
- `docs/`: design rationale ([DECISIONS.md](docs/DECISIONS.md)), architecture plan ([WEBSITE_PLAN.md](docs/WEBSITE_PLAN.md)), and system diagram.
- `tests/`: 131 unit tests across every module.
- `.github/`: CODEOWNERS and CI PR auto-review workflow.

## Licence

MIT — see [LICENSE](LICENSE).
