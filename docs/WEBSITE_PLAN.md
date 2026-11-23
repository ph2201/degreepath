# DegreePath website plan

Delegated to Philip and Nishka. Due Fri Nov 20, updated Mon Nov 23. What the final web page looks like, and where each algorithm runs in it. The web research section compares ways to build it and recommends staying on Streamlit.

## The page, step by step

The site is one page that the student moves through in steps. Each step keeps what they entered, so they can go back and change it.

| Step | What the student does | What they see | What runs | Status |
| --- | --- | --- | --- | --- |
| 1. Welcome | Reads one line on what DegreePath does, enters the shared password, presses Start | Title, a short "how it works", and the disclaimer that this is a planning aid, not an official degree audit | Password check | Exists (password gate) |
| 2. About you | Picks major and track, enters past courses one quarter per line or loads an example student, adds units and notes | Typos and retired courses flagged once they finish typing | Record parser, catalog lookup | Exists |
| 3. Interests | Taps at least 3 interest tiles, picks a goal after graduating, optionally types more | A grid of tiles for their major, like Pinterest's first screen | Tiles come from clustering course descriptions | New |
| 4. Where you stand | Looks over their progress | A progress bar ("14 of 22 requirements met") and each requirement as done or missing, with the courses used | Rule checker (audit) | Exists as a table; new as a visual |
| 5. For you | Browses suggested electives, adds the ones they like | Course cards, best match first: code and title, "Because you picked AI", prerequisites met, chance it's offered next quarter, an "Add to plan" button. A slider sets interests against "can take it now" | Interest matching, ranking forest, offering forest, prerequisite check | New; the ranking forest's top 15 already show as a table |
| 6. Your plan | Picks which quarters to plan, presses "Make my plan" | One column per quarter with course cards, Claude's explanation as it's written, and a rule check panel listing problems and warnings | Claude Haiku 5.5 writes the plan; the rule checker checks it | Exists as text; new as columns |
| 7. How it works | Optional, for showcase visitors | The system diagram below and the model comparison results | Nothing | New |

Example: a CS student who finished ECS 36A picks "AI & machine learning" and "Security". In step 5, ECS 171 Machine Learning and ECS 153 Computer Security come first, each with a "because" line. They add ECS 171, and in step 6 Claude puts it in Winter 2027 next to the required courses they still need.

## How the algorithms fit

```mermaid
flowchart TD
    A[Student: major, track, past courses] --> B[Record parser]
    I[Student: interest tiles and text] --> M
    B --> C[Rule checker: requirements met and missing]
    C --> D[Candidate electives: real courses not yet taken]
    D --> O[Offering forest: chance each course runs next quarter]
    D --> R[Ranking forest: can and should take it now]
    D --> M[Interest matching: TF-IDF similarity to interests]
    O --> S[Blend into one score per course]
    R --> S
    M --> S
    S --> F[For you feed: top electives with reasons]
    F --> P[Claude Haiku 5.5 writes the plan from real courses]
    C --> P
    P --> V[Rule checker checks the plan]
    V --> W[Your plan: quarters, explanation, problems and warnings]
```

The order is the point. The rules and the two forests narrow the catalog to real courses the student can take. Interest matching orders them by what the student likes. Claude writes the plan from that short list, and the rule checker checks every plan before the student sees it. Claude never has to invent a course, and a plan with a rule problem is flagged, never shown as fine.

| Part | Kind | Input | Output | Shown in | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Record parser | Rules | Typed course list | Quarters and course codes | Step 2 | Philip | Done |
| Rule checker, audit | Rules | Courses taken, major dataset | Each requirement met or missing | Step 4 | Philip | Done |
| Offering forest | Random forest (scikit-learn) | A course's recent offering history, the quarter | Chance the course is offered that quarter | Step 5 cards, step 6 warnings | Philip | Due Wed Nov 25 |
| Ranking forest | Random forest (scikit-learn) | The student's history, each candidate course's features | "Can and should take it now" score | Step 5 order | Ryan | Done Nov 18, first version: 75% of the courses students took next are in its top 10, against 64% for simple rules |
| Interest matching | TF-IDF and cosine similarity; k-means to propose tiles | Interest picks and text, course titles and descriptions | Interest score and the "because" line | Steps 3 and 5 | Philip and Nishka | Not started. The ranking forest already takes typed interests as one of its inputs |
| Planner | Claude Haiku 5.5 | Catalog, history, suggested electives, quarters | Plan and explanation | Step 6 | Philip | Done |
| Rule checker, plan check | Rules | The plan | Problems and warnings | Step 6 | Philip | Done |

Speed: everything except the Claude call runs on about 200 courses per major. The ranking forest trains once when the app starts (about 5 seconds), then ranks a student's courses in about a tenth of a second. The Claude call takes about 40 seconds to 2 minutes. So steps 4 and 5 can appear instantly, and only step 6 waits on the model.

### Interest matching in brief

1. **Tiles.** Run k-means on the course descriptions of each major to group courses into 8 to 12 topics, then name and tidy each topic by hand. One becomes "AI & machine learning", another "Security".
2. **Course vectors.** Turn each course's title and description into word weights with TF-IDF. A word scores high when it's common in that course and rare in the catalog, such as "clustering".
3. **Interest score.** Turn the student's tiles and free text into the same kind of vector. The interest score of a course is the cosine similarity between the two, from 0 to 1.
4. **Blend.** `score = w × interest + (1 − w) × readiness`, where `readiness` is the ranking forest's score and `w` comes from the slider.
5. **Reason.** The tile that matches best and the shared words give the card's "Because you picked AI & machine learning (matched: learning, clustering)".

Interests only change which electives come first. Required courses and courses already taken never appear in the feed. The ranking forest also ranks required courses, because the planner needs them, so the feed keeps only the electives from its list. Nishka's test profiles (5 per major) check it: for each made-up student, how many of the expected electives land in the top 5.

## Web research

**Recommendation: stay on Streamlit and Streamlit Community Cloud, and spend the time on polish, not a rewrite.** Streamlit 1.67.0 ([release notes](https://docs.streamlit.io/develop/quick-reference/release-notes), Nov 5, 2026) has a built-in piece for every step above. The free host has no documented request limit, so a 2-minute plan isn't cut off. The current app already runs on it. The main risk is that Streamlit reruns the whole script on every tap and offers limited layout control, so without care the page can still feel like a dashboard.

If a teammate already knows React, a Next.js page with the Python code behind it as a FastAPI function on Vercel also works. It means two codebases in two languages, two weeks before the showcase.

Checked against the official docs on Nov 18, 2026.

### How the design maps to Streamlit

| Design | Streamlit feature |
| --- | --- |
| Interest tiles (step 3) | [`st.pills`](https://docs.streamlit.io/develop/api-reference/widgets/st.pills) with `selection_mode="multi"` gives tappable pills with icons. Pills can't show photos, so photo tiles need custom CSS or a [custom component](https://docs.streamlit.io/develop/concepts/custom-components/overview). |
| Course cards (step 5) | [`st.grid`](https://docs.streamlit.io/develop/api-reference/layout/st.grid), new in 1.67.0, lays out bordered cards that reflow with the screen width. Rows are as tall as their tallest card, so there's no Pinterest-style staggered layout. |
| Steps | [`st.navigation`](https://docs.streamlit.io/develop/api-reference/navigation/st.navigation) with `position="top"` puts the steps in the header, or `position="hidden"` gives a guided flow. |
| Course details | [`st.dialog`](https://docs.streamlit.io/develop/api-reference/execution-flow/st.dialog) with `position="right"` opens a side drawer. |
| Look and feel | The `[theme]` table in `.streamlit/config.toml` sets colours, corner radius and a [Google font](https://docs.streamlit.io/develop/concepts/configuration/theming-customize-fonts). |
| Plan appearing as it's written (step 6) | [`st.write_stream`](https://docs.streamlit.io/develop/api-reference/write-magic/st.write_stream) with Anthropic's streaming, described below. |
| Password | The existing gate in `app.py`, with `APP_PASSWORD` in the app's secrets. |

### Options compared

| Option | Design freedom | 2-minute plan on the free tier | Effort in 2 weeks | Cost |
| --- | --- | --- | --- | --- |
| Streamlit on Community Cloud | Medium | Yes, no documented limit | Low: builds on `app.py` | $0 |
| Next.js on Vercel, with FastAPI as a Vercel Python function | Highest | Yes, 300 s limit ([Vercel](https://vercel.com/docs/functions/configuring-functions/duration)) | High: new language, two codebases. The free plan doesn't support teamwork on private or organisation repos ([Vercel](https://vercel.com/docs/deployments/troubleshoot-project-collaboration)) | $0 |
| Next.js on Vercel, with FastAPI on Render | Highest | Render allows it, but takes about a minute to wake after 15 idle minutes ([Render](https://render.com/docs/free)). Vercel cuts requests it forwards to another server at 120 s ([Vercel](https://vercel.com/docs/limits)) | High | $0 |
| Reflex or NiceGUI (Python that builds a custom web page) | High | Yes when hosted on Render or Google Cloud Run | Medium to high: the whole interface is rewritten | $0 self-hosted. A free Reflex hosting plan isn't confirmed |
| Gradio | Medium, looks like an ML demo | Hugging Face now needs a paid plan for Gradio and Docker Spaces ([Hugging Face](https://huggingface.co/docs/hub/spaces-overview)) | Medium | $9 a month, or self-hosted |
| Plotly Dash | Medium, built for dashboards | Not confirmed | Medium | $0 |

### Hosting facts that matter

- Community Cloud puts an app to sleep after 12 hours without visitors ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)). Open it shortly before the showcase.
- Each account gets one private app, and its viewers must be invited and signed in ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)). A public app behind the shared password is the practical setup, which is what `app.py` already does.
- Community Cloud gives up to about 2.7 GB of memory and runs Python 3.12 by default, so scikit-learn for the forests and TF-IDF works.
- Two hosts would cut off a 2-minute request. Vercel cuts requests it forwards to another server at 120 s. Fly.io closes a connection after 60 s with no data ([Fly community](https://community.fly.io/t/60-second-timeout-for-http-server/1243)). Streaming the reply avoids idle cut-offs anywhere.

### Streaming the plan

Today the student watches a spinner for about a minute. With `"stream": true` in the request, Anthropic sends the reply in small pieces as it's written ([docs](https://platform.claude.com/docs/en/build-with-claude/streaming)). The text arrives in `text_delta` events. `st.write_stream` shows each piece as it arrives. When the last piece arrives, the app parses the plan and runs the rule checker as it does now. `planner.py` uses `urllib`, so it can read the stream line by line without adding the Anthropic SDK.

## Build order

| By | What |
| --- | --- |
| Mon Nov 23 | Current app online (Streamlit Community Cloud, behind the password), moved from Sat Nov 21. Ryan's ranking forest in the app. Meeting: agree how to build the page |
| Tue Nov 24 | Nishka: interest tiles and keywords for each major |
| Wed Nov 25 | Offering forest and the first interest matching (Philip). Nishka: sketches and wording for steps 3, 5 and 6, and the test with friends |
| Sat Nov 28 | MVP: every step working with every algorithm wired in. Nishka: 5 test profiles per major |
| Mon Nov 30 | Polish, the "How it works" step, slides |
| Tue Dec 1 | Practice run |

Nishka's dates are proposed and get confirmed at the Mon Nov 23 meeting.

## Split between Philip and Nishka

- **Nishka:** the interest tiles and their keywords for each major, 5 test profiles per major for interest matching, layout sketches and wording for steps 3, 5 and 6, and the test with friends (moved from Sun Nov 22, when the app wasn't online yet).
- **Philip:** the page code, wiring each algorithm into it, the offering forest, and deployment.
- **Ryan:** the ranking forest (first version done) and its "can and should take it now" score for the blend.

## Open questions

- Does the team agree to stay on Streamlit? Does anyone already know React?
- Course entry: keep typing one quarter per line, or add a course picker with search so typos can't happen?
- Should showcase visitors see the model's cost and time, or only the plan?
- Does it need to work on phones for the showcase?
- No accounts or saved plans: each visit starts fresh. Is that fine for Dec 2?
