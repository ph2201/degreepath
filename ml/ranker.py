"""Course-ranking random forest: ranks real catalog courses for a student before the LLM writes the plan.

    from ml.ranker import Ranker
    ranker = Ranker.train(checkers, histories)            # params from ml/params.json (written by ml/tune.py)
    top = ranker.rank(checkers["cs"], history, ["Winter 2027", "Spring 2027"], k=15)
    print(render_ranked(top))

Every candidate is a course from the major's dataset that the student hasn't taken and whose prerequisites are met
(or can't be judged automatically), so the model can only ever suggest courses that exist. Training examples come
from the anonymous histories: cut a history after each quarter, and a candidate is a positive if the student
really took it in one of the next two quarters. The forest learns which features predict that.
"""
import json
import os
import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from checker import MIN_OFFERINGS, SEASONS, any_match, codes_in, history_courses, norm, prereq_met, quarter
from ml.interests import because, blend, shortlist

ML = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(ML, "params.json")
HORIZON = 2  # a candidate is a positive if the student took it within this many quarters after the cut
DEFAULT_PARAMS = {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5, "max_features": "sqrt",
                  "class_weight": "balanced_subsample"}

FEATURES = [
    "fills_missing_fixed",   # in a still-missing requirement with a fixed course list (e.g. REQ-5 ECS 150)
    "fills_missing_pick",    # counts toward a still-missing elective pick (e.g. REQ-9 CS electives)
    "in_any_requirement",    # named anywhere in the major's requirements on this track
    "course_number",         # 1-199; lower division is under 100
    "units",
    "unlocks",               # how many courses in the major's dataset list it as a prerequisite
    "unlocks_missing",       # ... of those, how many fill a still-missing requirement
    "follows_last_term",     # its prerequisites name a course the student finished in their latest quarter
    "has_prereqs",
    "offered_next_season",   # 1 offered recently in the next quarter's season, 0 not, 0.5 unknown
    "times_offered",         # recorded offerings (up to 5)
    "subject_share",         # share of the student's courses in this course's subject
    "text_similarity",       # TF-IDF cosine between this course and the student's courses (stand-in for interests)
    "progress",              # share of the major's requirements already met
    "courses_done",
]


mentions = codes_in


def fits(node, code, track):
    """True if `code` can count toward the requirement check `node` on `track` (None means any track)."""
    if node is None:
        return False
    if isinstance(node, str):
        return norm(node) == code
    if "all" in node or "any" in node:
        return any(fits(n, code, track) for n in node.get("all", node.get("any")))
    if "choose" in node:
        return any(fits(n, code, track) for n in node["of"])
    if "by_track" in node:
        if track in node["by_track"]:
            return fits(node["by_track"][track], code, track)
        return any(fits(n, code, track) for n in node["by_track"].values())
    sets = node["pick_sets"] if "pick_sets" in node else [{"from": node["from"], "exclude": node.get("exclude", [])}]
    return any(any_match(code, s["from"]) and not any_match(code, s.get("exclude", [])) for s in sets)


def is_pick(node, track):
    if not isinstance(node, dict):
        return False
    if "by_track" in node:
        options = [node["by_track"][track]] if track in node["by_track"] else node["by_track"].values()
        return any(is_pick(n, track) for n in options)
    if "any" in node:
        return any(is_pick(n, track) for n in node["any"])
    return "pick" in node or "pick_sets" in node


def course_number(code):
    m = re.search(r"\d+", code)
    return int(m.group()) if m else 0


def season_of(term):
    word = term.split()[0] if term.split() else ""
    return word if word in SEASONS else None


class MajorIndex:
    """Per-major lookups that don't depend on the student: prerequisite graph and course text vectors."""

    def __init__(self, chk):
        self.chk = chk
        self.courses = {c["code"]: c for c in chk.data["courses"]}
        self.codes = sorted(self.courses)
        self.prereqs = {c: mentions(self.courses[c].get("prerequisites")) for c in self.codes}
        self.unlocked_by = {c: {d for d in self.codes if c in self.prereqs[d]} for c in self.codes}
        texts = [f"{self.courses[c]['title']} {self.courses[c].get('description', '')}" for c in self.codes]
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        self.vectors = self.tfidf.fit_transform(texts)
        self.row = {c: i for i, c in enumerate(self.codes)}

    def profile(self, done, interests=""):
        rows = [self.row[c] for c in done if c in self.row]
        vec = np.asarray(self.vectors[rows].mean(axis=0)) if rows else np.zeros((1, self.vectors.shape[1]))
        if interests.strip():
            vec = vec + np.asarray(self.tfidf.transform([interests]).todense())
        norm_ = np.linalg.norm(vec)
        return vec / norm_ if norm_ else vec


def candidates_and_features(mi, done, last_term, track, next_term, interests=""):
    """(codes, feature matrix) for every course the student could take next."""
    chk = mi.chk
    audit = {r.id: r for r in chk.audit(done, track)}
    reqs = [(r, r["check"]) for r in chk.requirements]
    missing = [(r, check) for r, check in reqs if r["id"] in audit and not audit[r["id"]].satisfied]
    progress = sum(r.satisfied for r in audit.values()) / max(len(audit), 1)
    subjects = [c.split()[0] for c in done]
    profile = mi.profile(done, interests)
    sims = np.asarray(mi.vectors @ profile.T).ravel()
    season = season_of(next_term) if next_term else None

    codes, rows = [], []
    for code in mi.codes:
        if code in done or course_number(code) >= 200 or chk.credit_blocker(code, done):
            continue
        if prereq_met(mi.courses[code].get("prerequisites", ""), done) is False:
            continue
        rows.append(_course_features(mi, code, done, last_term, track, reqs, missing, season, subjects,
                                     sims[mi.row[code]], progress))
        codes.append(code)
    return codes, np.array(rows, dtype=float).reshape(-1, len(FEATURES))


def _course_features(mi, code, done, last_term, track, reqs, missing, season, subjects, similarity, progress):
    """One candidate's row, in FEATURES order."""
    course = mi.courses[code]
    offered = course.get("offered") or []
    if season is None or len(offered) < MIN_OFFERINGS:
        offered_next = 0.5
    else:
        offered_next = float(any(q.startswith(season) for q in offered))
    unlocks = mi.unlocked_by[code]
    units = re.match(r"[\d.]+", course.get("units", ""))
    picks = [is_pick(check, track) for _, check in missing if fits(check, code, track)]
    row = {
        "fills_missing_fixed": float(any(not p for p in picks)),
        "fills_missing_pick": float(any(picks)),
        "in_any_requirement": float(any(fits(check, code, track) for _, check in reqs)),
        "course_number": course_number(code),
        "units": float(units.group()) if units else 0.0,
        "unlocks": len(unlocks),
        "unlocks_missing": sum(any(fits(check, d, track) for _, check in missing) for d in unlocks),
        "follows_last_term": float(bool(mi.prereqs[code] & last_term)),
        "has_prereqs": float(bool(mi.prereqs[code])),
        "offered_next_season": offered_next,
        "times_offered": len(offered),
        "subject_share": subjects.count(code.split()[0]) / max(len(subjects), 1),
        "text_similarity": similarity,
        "progress": progress,
        "courses_done": len(done),
    }
    return [row[name] for name in FEATURES]


def is_credit_term(term):
    return quarter(term["term"]) is None or "credit" in term["term"].lower()


def training_queries(index, histories, horizon=HORIZON):
    """One query per (student, cut): candidates at the cut, labelled by what the student took in the next quarters."""
    queries = []
    for h in histories.values():
        if h["major"] not in index:
            continue
        mi = index[h["major"]]
        eq = {norm(k): norm(v) for k, v in h.get("equivalents", {}).items()}
        terms = [{"term": t["term"], "courses": [eq.get(norm(c), norm(c)) for c in t["courses"]]} for t in h["terms"]]
        for cut in range(len(terms) - 1):
            if not terms[cut]["courses"]:
                continue
            future = [t for t in terms[cut + 1:] if t["courses"]][:horizon]
            if not future or is_credit_term(future[0]):
                continue
            done = {c for t in terms[: cut + 1] for c in t["courses"]}
            truth = {c for t in future for c in t["courses"]}
            codes, X = candidates_and_features(mi, done, set(terms[cut]["courses"]), h.get("track"), future[0]["term"])
            y = np.array([c in truth for c in codes], dtype=int)
            if y.sum():
                queries.append({"student": h["id"], "cut": terms[cut]["term"], "codes": codes, "X": X, "y": y})
    return queries


def load_training_queries(checkers, histories):
    """`training_queries` over a fresh MajorIndex for each major's checker."""
    return training_queries({k: MajorIndex(chk) for k, chk in checkers.items()}, histories)


def load_params():
    if os.path.exists(PARAMS):
        with open(PARAMS) as f:
            return {**DEFAULT_PARAMS, **json.load(f)["params"]}
    return dict(DEFAULT_PARAMS)


def fit_forest(queries, params, seed=0):
    X = np.vstack([q["X"] for q in queries])
    y = np.concatenate([q["y"] for q in queries])
    # Predict on one core: the app predicts many tiny batches, and worker pools break across Streamlit reruns.
    return RandomForestClassifier(**params, random_state=seed, n_jobs=-1).fit(X, y).set_params(n_jobs=1)


def without_student(histories, student):
    """Every history except `student`, so a ranker cannot train on the student it will rank."""
    return {k: h for k, h in histories.items() if k != student}


class Ranker:
    def __init__(self, forest, index, students=()):
        self.forest, self.index, self.students = forest, index, frozenset(students)

    @classmethod
    def train(cls, checkers, histories, params=None):
        index = {k: MajorIndex(chk) for k, chk in checkers.items()}
        return cls(fit_forest(training_queries(index, histories), params or load_params()), index, histories)

    def score(self, chk, history, terms, interests=""):
        """Every candidate as {code, title, units, score, why, elective}, best first (in-progress courses count as
        done). `elective` marks courses that only fill a still-missing elective pick."""
        mi = next(m for m in self.index.values() if m.chk is chk)
        done, current = history_courses(history)
        dated = [t for t in history["terms"] if not is_credit_term(t)]
        last = {norm(c) for c in dated[-1]["courses"]} if dated else set()
        codes, X = candidates_and_features(mi, done | current, last, history.get("track"),
                                           terms[0] if terms else None, interests)
        if not codes:
            return []
        scores = self.forest.predict_proba(X)[:, 1]
        out = []
        for i in np.argsort(-scores, kind="stable"):
            c, f = mi.courses[codes[i]], dict(zip(FEATURES, X[i]))
            out.append({"code": codes[i], "title": c["title"], "units": c["units"], "score": round(float(scores[i]), 3),
                        "why": reasons(f), "elective": bool(f["fills_missing_pick"] and not f["fills_missing_fixed"])})
        return out

    def rank(self, chk, history, terms, k=15, interests=""):
        """Top-k of `score`."""
        return self.score(chk, history, terms, interests)[:k]


def reasons(f):
    out = []
    if f["fills_missing_fixed"]:
        out.append("required, still missing")
    elif f["fills_missing_pick"]:
        out.append("counts toward a missing elective")
    if f["unlocks_missing"]:
        n = int(f["unlocks_missing"])
        out.append(f"prerequisite for {n} course{'' if n == 1 else 's'} you still need")
    if f["follows_last_term"]:
        out.append("follows from your latest quarter")
    if f["offered_next_season"] == 0:
        out.append("not offered in that season recently")
    return "; ".join(out) or "related to your past courses"


def render_ranked(ranked):
    """The block added to the plan prompt."""
    if not ranked:
        return ""
    lines = ["Courses ranked for this student by DegreePath's course-ranking model (a random forest trained on real "
             "UC Davis student histories), with electives re-ordered by the student's interests. Every one is in the "
             "catalog and has its prerequisites met as of now. Choose electives from this list, preferring higher "
             "ones; required courses come from the degree requirements. Still check every rule yourself:"]
    for i, r in enumerate(ranked, 1):
        extra = "".join(f"; {r[k]}" for k in ("because", "offering") if r.get(k))
        lines.append(f"{i}. [{r['code']}] {r['title']} ({r['units']} units), score {r['score']:.2f}: {r['why']}{extra}")
    return "\n".join(lines)


def recommend(ranker, offering, matcher, chk, hist, terms, picked=(), goal=None, text="", weight=0.5):
    """The ranked list the app sends to the planner, plus the blended electives it shows.

    Default `picked`, `goal`, `text` and `weight` match a student who left the interest controls empty.
    """
    scored = ranker.score(chk, hist, terms)
    matches = matcher.match(picked, goal, text)
    electives = blend([r for r in scored if r["elective"]], matches, weight)
    for r in electives:
        r["because"] = because(r["match"], picked)
    ranked = shortlist(scored, electives)
    for r in ranked:
        course = chk.courses.get(r["code"], {"code": r["code"]})
        labels = {t: offering.predict(course, t)["label"] for t in terms}
        r["offering"] = "offering: " + ", ".join(f"{t} {v}" for t, v in labels.items())
    return ranked, electives
