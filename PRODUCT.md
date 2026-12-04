# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

UC Davis undergraduates in Computer Science B.S., Neurobiology, Physiology, and Behavior B.S., or Data Science B.S. / Statistics B.S. (Statistical Data Science track), working out which courses to take in their next one to six quarters. They usually arrive with a course history in their head, on a transcript, or on OASIS's Courses page, and often on a phone.

Secondary audience: judges and AI Collective (AIC) members at the DegreePath showcase on Wed 2 Dec 2026, who evaluate how the system works. The interface serves the student first; the architecture explanation exists for this audience.

## Product Purpose

DegreePath turns a student's course history into a plan for their next quarters, built from the 2026-27 UC Davis General Catalog, and checks that plan against the catalog's rules before showing it. Success is a plan the student can take to an advisor with no rule problems: every course real, prerequisites met, nothing repeated, no quarter over the 19-unit cap.

It is a planning aid, not an official degree audit. Every surface that presents a plan must keep that disclaimer and point the student to an advisor.

## Positioning

Every plan is checked against the catalog's rules before the student sees it. Deterministic components (record parser, rule checker, ranking forest, offering forest, interest matching) narrow the catalog to real courses the student is eligible for; the language model (Claude Haiku 5.5) only writes the plan, and the rule checker then reports any problems and offering warnings alongside it. A general chatbot cannot truthfully claim this, and a degree audit does not plan ahead.

## Operating Context

- One-page Streamlit app (`app.py`), deployed at https://degreepath.streamlit.app/ from `main`, public behind a shared `APP_PASSWORD`.
- The student moves through steps: their record (major, track, courses typed one quarter per line, pasted from OASIS, or an example student), interests (topic tiles, post-graduation goal, free text), where they stand (requirements met or missing), recommended electives (cards with offering badges, "Add to plan"), and the plan (quarters, graduation target, workload, GE units).
- A plan takes 40 seconds to 2 minutes; the reply streams. Inputs persist so the student can revise and re-run.
- Sessions are stateless: no accounts, no saved plans. OASIS pastes are read on the page only; names, IDs and grades are dropped.
- Planned flow and pipeline: `docs/WEBSITE_PLAN.md`. Design rationale and constraints: `docs/DECISIONS.md`.

## Capabilities and Constraints

- Majors: `cs`, `npb`, `ds` (the last combines Data Science B.S. and Statistics B.S. Statistical Data Science track). Maths was dropped.
- Data: 2026-27 catalog datasets per major, a 10,365-course catalog index, Cattlelog offering history (records from Fall 2022, missing Spring and Fall 2026), and the published Winter 2027 schedule.
- Terminology the UI uses: **problems** are rule violations; **warnings** mark a course planned in a season it recently skipped; offering confidence labels are `Scheduled`, `Not scheduled`, `High`, `Medium`, `Low`, `No data`.
- No petition or substitution logic; those are advisor decisions.
- Models: Claude Haiku 5.5 by default (about 1 cent per plan), Gemini 3 Flash as the free-tier fallback (20 plans a day).
- Stack: Streamlit on Streamlit Community Cloud, which limits layout control and reruns the script on every interaction. Apps sleep after 12 idle hours.
- Lifespan: a showcase project that may be retired after 2 Dec 2026. Favour work that lands before the showcase over long-term infrastructure.
- Open: free-text course entry versus a searchable picker; whether to show each plan's cost and latency to students.

## Brand Commitments

- Product name: DegreePath. Club name: AI Collective (AIC) at UC Davis; never "AI Club" in public.
- Voice: plain, direct, second person ("Your record", "Make my plan"), honest about limits.

## Evidence on Hand

- Model comparison: Claude Haiku 5.5 made zero checker errors in 15 plans and passed 14 of 14 trick prompts across three runs; Gemini 3 Flash made four prerequisite errors (`docs/DECISIONS.md`, `eval/results/summary.md`).
- Ranking forest: Recall@10 of 0.73 against 0.56 for a rule baseline and 0.42 for popularity, over 11 histories in leave-one-student-out evaluation (`ml/results.md`).
- Offering forest: right on 80% of held-out Winter 2027 courses against 71% for the checker's rule (`ml/offering_results.md`).
- Synthetic example student histories in `data/histories/` for public demo and testing (benchmark metrics measured on the private 11-student cohort). System diagram: `docs/system-diagram.png`.
- No testimonials, user counts, or advisor endorsements exist; do not invent them.

## Product Principles

1. The checker has the last word. Never present a plan without its rule check, and never soften a problem.
2. Honest about uncertainty. Offering labels, "No data", and the not-a-degree-audit disclaimer stay visible; the product never implies certainty it lacks.
3. Real courses only. Recommendations and plans come from the catalog the student is eligible for, never invented codes.
4. Student first, showcase second. The architecture story supports the student flow and never interrupts it.
5. Privacy by default. Nothing a student enters is stored or sent beyond the model call.

## Accessibility & Inclusion

Phone-first: every step must work comfortably on a narrow phone screen, and desktop must also work. Respect reduced-motion and reduced-transparency preferences.
