# DegreePath AI

UC Davis AI Collective (AIC) project: an AI-powered degree planner for UC Davis students. The full pitch is in [docs/PROPOSAL.md](docs/PROPOSAL.md). Team progress, deadlines, and decisions are tracked in [docs/PROGRESS.md](docs/PROGRESS.md).

## Web app

[app.py](app.py) is the DegreePath app. Pick a major (CS, NPB, or Data Science) and track, enter your courses one quarter per line or load an anonymous example student, and ask for a plan for the next quarters. Before you ask, it shows which major requirements you've met; afterwards, the checker lists rule problems and offering warnings next to the plan. The app and the model comparison below use the same prompt and model calls, both from [planner.py](planner.py). The app uses Claude Haiku 5.5 by default (about a minute and 1 cent per plan), or Gemini 3 Flash on the free tier.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.address localhost
```

It needs `ANTHROPIC_API_KEY` (or `GEMINI_API_KEY`) in `.env`. `--server.address localhost` keeps the app off the local network, so nobody else can spend the key.

The deployed copy runs on Streamlit Community Cloud from this repo. Its keys live in the app's Secrets settings (the same names as in `.env`, written as TOML), never in the repo. The Secrets also set `APP_PASSWORD`, a shared password visitors enter before they can use the app; ask Philip for it. Ryan's Anthropic key has a spend limit.

## Assignment 1: LLM-based academic planning assistant

[assignments/assignment1/assignment1.ipynb](assignments/assignment1/assignment1.ipynb) tests how well an LLM can read the UC Davis Computer Science B.S. requirements, answer course questions, and build a personalized two-quarter schedule when it may only use data we give it. It uses Gemini 3 Flash (`gemini-3-flash-preview`) and has four parts: model setup, the catalog dataset and system prompt, five test questions (three project-relevant questions, a personal schedule, and a curveball), and an evaluation. A small rule-based checker re-verifies every schedule the model proposes.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ph2201/degreepath-ai/blob/main/assignments/assignment1/assignment1.ipynb)

The repo is private, so the first time you open the notebook, Colab asks you to authorize GitHub; tick "Include private repos". The notebook's saved outputs show the full run, so you don't have to re-run anything to read the results.

### Re-running it

1. Create a free Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. In Colab, open Secrets (the key icon in the left sidebar), add `GEMINI_API_KEY`, and allow notebook access.
3. Download `data/ucd_cs_bs_2026-27.json` and `data/student_record.json` from this repo. Colab doesn't copy the repo's other files, so Part 2 asks you to upload these two.
4. Run all cells. A full run is 7 requests and takes about 3 minutes.

Free-tier limits change often. When I ran this, `gemini-3.6-flash` allowed only 20 requests a day per project, and the Pro models had no free quota. If the main model is out of quota or overloaded, the notebook falls back to `gemini-3.5-flash-lite` automatically, and the run log records which model answered.

To run it locally instead: `pip install -r requirements.txt jupyter`, put `GEMINI_API_KEY=...` in a `.env` file in the repo root (it's gitignored), and start Jupyter from the repo root or the notebook's folder.

## Dataset

[data/ucd_cs_bs_2026-27.json](data/ucd_cs_bs_2026-27.json) comes from the 2026-27 UC Davis General Catalog (retrieved Nov 11, 2026; Assignment 1 used the Nov 4 copy):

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

[data/histories/](data/histories/) holds anonymous course histories (no names, IDs, or grades) for testing, one file per student, in the shape of [TEMPLATE.json](data/histories/TEMPLATE.json). `major` is the dataset key (`cs`, `npb` or `ds`; maths was dropped, so the one `math` history isn't used), `track` is the NPB track or, for `ds`, either `Data Science B.S.` or `Statistics B.S. (Statistical Data Science track)`, and `equivalents` maps transfer or petitioned courses to the catalog course they count as. [FORM.md](data/histories/FORM.md) has the Google Form we collect them with. Raw transcripts go in `data/histories/raw/`, which git ignores.

[data/student_record.json](data/student_record.json) is my course history from OASIS, with grades, AP scores, and student ID removed. To plan for yourself, replace it with your own record in the same shape. The original run saw a version that still had my AP scores and one personal note; those were removed afterward (including from the prompts saved in `assignments/assignment1/results/`), so a re-run sees slightly different input.

## Results

[assignments/assignment1/results/assignment1_runs.json](assignments/assignment1/results/assignment1_runs.json) has every prompt and response, plus the model, latency, and token counts for each run, for comparing models across the team. Key findings, with details in Part 4 of the notebook:

- **Schedules were valid.** The rule-based checker found no invented courses, prerequisite gaps, or unit-cap violations in any of the three plans. The curveball plan (ECS 150 unavailable in Winter, graduating in Spring 2027) covered every major requirement.
- **It admitted what the data lacks.** With an explicit "say Not in the provided data" rule, it didn't invent course offerings or instructors.
- **Its most consistent error was reversing "no credit if you've already taken X" rules**, which it did four times across Q1 to Q3. Most errors were in side notes and "things to verify" lists rather than the main answers.
- **The system prompt mostly buys honesty.** A bare "helpful advisor" prompt produced an equally valid plan but dropped the caveats about unverified transfer credit and ECS 150's registration restriction.

## Layout

- `assignments/assignment1/`: the Assignment 1 notebook, with saved outputs, and its `results/` run log.
- `data/`: the CS, NPB and Data Science catalog datasets (Data Science covers the Data Science B.S. and the Statistics B.S. Statistical Data Science track), the build script, my student record, and `histories/` (anonymous test histories, the template, and the Google Form).
- `app.py`: the Streamlit web app.
- `checker.py`: the rule-based plan checker for any major dataset.
- `planner.py`: the dataset loading, prompt and model calls that the app and the model comparison share.
- `eval/`: the model comparison harness, red-team prompts, and results.
- `docs/MODEL_CHOICE.md`: why DegreePath uses Claude Haiku 5.5, with the comparison results.
- `docs/PROPOSAL.md`: the DegreePath AI project proposal.
- `docs/PROGRESS.md`: team progress tracker (deliverables, history counts, meetings, decisions).
- `requirements.txt`: Python dependencies for running the notebook and the app locally.
