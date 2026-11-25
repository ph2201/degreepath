# DegreePath website plan

DegreePath is a single-page Streamlit app that the student moves through in steps. Deterministic components narrow the catalog to real courses the student is eligible for: the record parser, the rule checker, two random forests and interest matching. The planner, Claude Haiku 5.5, only writes the plan, and the rule checker checks every plan before the student sees it.

## User flow

Inputs persist across steps, so the student can go back and revise them.

| Step | Input | Output | Components |
| --- | --- | --- | --- |
| 1. Welcome | Shared password | Scope, and a disclaimer that DegreePath is a planning aid, not a degree audit | Password gate |
| 2. Profile | Major, track, course history or an example student, units, notes | Flags for unknown and retired course codes | Record parser, catalog lookup |
| 3. Interests | At least 3 interest tiles, a post-graduation goal, optional free text | A tile grid for the major | Hand-made tiles with catalog keywords (`data/interest_tiles.json`) |
| 4. Progress | None | Each requirement as met or missing, with the courses that satisfy it | Rule checker audit |
| 5. Recommendations | A slider weighing interests against readiness, "Add to plan" buttons | Ranked elective cards with a rationale, prerequisite status and an offering confidence label (`High` / `Medium` / `Low` / `No data`) | Interest matching, ranking forest, offering forest |
| 6. Plan | Target quarters | One column per quarter, the planner's rationale as it streams, problems, warnings and a plan-level offering confidence summary | Planner, rule checker plan check |
| 7. Architecture | None | System diagram and model evaluation | None |

## Pipeline

White shapes are inputs and outputs, grey boxes are rules, blue boxes are machine learning, and orange is the language model. `docs/system-diagram.png` is the same diagram for slides.

```mermaid
flowchart TD
    IN[/"Major and courses, typed or pasted from OASIS"/] --> PARSE[Record parser]
    PARSE --> AUDIT["Rule checker: requirements met or missing"]
    AUDIT --> CAND[Eligible courses not yet taken]
    TILES[/Interest tiles, goal, free text/] --> INT
    CAND --> RANK["Ranking forest: readiness"]
    CAND --> INT["Interest matching: TF-IDF"]
    CAT[(Cattlelog offerings, Winter 2027 schedule)] --> OFF["Offering forest: chance a course runs each quarter"]
    RANK --> SHORT[Shortlist: required courses and blended electives]
    INT --> SHORT
    OFF --> SHORT
    SHORT --> LLM["Planner: Claude Haiku 5.5"]
    LLM --> CHECK["Rule checker: plan check"]
    CHECK --> OUT[/"Plan, problems, warnings, offering labels"/]

    classDef rules fill:#f5f5f7,stroke:#86868b,color:#1d1d1f
    classDef ml fill:#e8f2fd,stroke:#0071e3,color:#1d1d1f
    classDef llm fill:#fff4e5,stroke:#ff9500,color:#1d1d1f
    classDef io fill:#ffffff,stroke:#d2d2d7,color:#1d1d1f
    class IN,TILES,CAT,OUT io
    class PARSE,AUDIT,CAND,SHORT,CHECK rules
    class RANK,INT,OFF ml
    class LLM llm
```

| Component | Method | Input | Output |
| --- | --- | --- | --- |
| Record parser | Rules | Free-text course history | Terms and course codes |
| Rule checker | Rules over the major's requirement tree | Courses taken, or a plan | The status of each requirement; for a plan, problems and warnings |
| Offering forest | Random forest | Up to 5 recent offerings of a course from Cattlelog, and the target season | Offering probability, a per-course confidence label (`High` / `Medium` / `Low` / `No data`), and a plan-level summary |
| Ranking forest | Random forest over 15 features, including requirement fit, prerequisite unlocks, offering history, TF-IDF similarity to the student's courses and progress | The student's history and one candidate course | Readiness score |
| Interest matching | TF-IDF and cosine similarity | Tile keywords, free text, course text | Interest score and matched terms |
| Planner | Claude Haiku 5.5 | Catalog, history, ranked candidates, target quarters | Plan and rationale |

Problems are rule violations. Warnings mark a course planned in a season it has recently skipped. Offering confidence labels combine data coverage and probability: `High` (3+ records, ≥ 0.7), `Medium` (3+ records, 0.3–0.7), `Low` (3+ records, < 0.3), and `No data` (fewer than 3 records), with a plan-level summary at the top of Step 6. For Winter 2027 the published schedule overrides the forest: `Scheduled` or `Not scheduled`, except in subjects whose schedule looks unpublished (ECS among them). The forest learns from that schedule and is right on 80% of held-out courses, against 71% for the checker's rule (`ml/offering_results.md`).

Candidates are untaken courses in the major's dataset whose prerequisites are met or can't be checked automatically. The ranking forest also ranks required courses, because the planner needs them. The recommendations show electives only. In leave-one-student-out evaluation over 11 histories, the ranking forest reaches a Recall@10 of 0.73, against 0.56 for a hand-written rule baseline and 0.42 for a popularity baseline. A bootstrap over students puts the forest's lead over the rules at 0.07 to 0.29 (95% interval), so the gain isn't just noise (`ml/results.md`).

Every stage except the planner works on about 200 courses per major and finishes in under a second. The app trains the ranking forest once at startup and caches it. The planner takes 40 seconds to 2 minutes, so the app streams its reply.

## Interest matching

1. **Tiles.** 10 or 11 hand-made tiles per major, each with keywords taken from catalog descriptions, plus 9 post-graduation goals that each point to related tiles.
2. **Course vectors.** A TF-IDF vectoriser with single words and two-word phrases, fit per major, turns each course's title and description into a vector.
3. **Interest score.** The same vectoriser turns the student's tile keywords and free text into a vector, with the goal's tiles at half weight. A course's interest score is the cosine similarity between that vector and the course's vector.
4. **Blend.** Each elective's score is `w × interest + (1 − w) × readiness`, and the slider sets `w`.
5. **Rationale.** Each card names the best-matching tile and the shared terms, for example "Because you picked AI & machine learning (matched: learning, clustering)".

Interests only change the order of electives. Required and completed courses never appear in the recommendations. We measure the hit rate in the top 5 against 5 hand-labelled test profiles per major.

## Framework

The app stays on Streamlit, hosted on Streamlit Community Cloud. The current app already runs there, and Streamlit has a built-in feature for each step. Community Cloud documents no request timeout, which matters because a plan takes up to 2 minutes. The drawbacks are that Streamlit reruns the whole script on every interaction and gives limited control over layout.

| Need | Streamlit feature |
| --- | --- |
| Interest tiles | `st.pills` with `selection_mode="multi"`. Images need custom CSS or a custom component |
| Course cards | `st.grid`, new in 1.67.0. Cards in a row share one height, so they can't stagger like a masonry layout |
| Step navigation | `st.navigation` with `position="top"` or `position="hidden"` |
| Course details | `st.dialog` with `position="right"`, which opens a side drawer |
| Theming | The `[theme]` table in `.streamlit/config.toml` |
| Streaming | `st.write_stream` over Anthropic's streamed `text_delta` events. `planner.py` reads the stream with `urllib`, then parses and checks the plan when it ends |

Alternatives considered:

| Option | Trade-off |
| --- | --- |
| Next.js with FastAPI as a Vercel function | Most design freedom and a [300-second limit](https://vercel.com/docs/functions/configuring-functions/duration), but two codebases in two languages, and the free plan [excludes collaboration](https://vercel.com/docs/deployments/troubleshoot-project-collaboration) on private repos |
| Next.js on Vercel with FastAPI on Render | Render's free tier [cold-starts](https://render.com/docs/free) after 15 idle minutes, and Vercel [cuts proxied requests](https://vercel.com/docs/limits) at 120 seconds |
| Reflex or NiceGUI | Needs a full interface rewrite and self-hosting on Render or Cloud Run |
| Gradio | Looks like a machine learning demo, and Hugging Face Spaces [now charge](https://huggingface.co/docs/hub/spaces-overview) for Gradio and Docker |
| Plotly Dash | Built for dashboards; its handling of long requests is unverified |

Community Cloud constraints:

- Apps sleep after 12 hours without visitors.
- Each account gets one private app, and its viewers [must sign in](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app). So the app is public behind the password gate, and the API keys live in Streamlit secrets.
- Each app gets about 2.7 GB of memory and Python 3.12, enough for scikit-learn.

## Open questions

- Should course entry stay as free text, one quarter per line, or become a searchable picker that rules out typos?
- Should the app support phones? On narrow screens Streamlit collapses the sidebar, which holds the inputs, and stacks multi-column layouts. Phone support means moving the inputs into the main flow and using cards instead of tables.
- Should users see each plan's cost and latency?
- Are stateless sessions, with no accounts or saved plans, acceptable?
