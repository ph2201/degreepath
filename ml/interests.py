"""Interest matching: scores a major's courses against the interest tiles, goal and free text a student picks.

    from ml.interests import InterestMatcher, blend
    matcher = InterestMatcher(chk.data["courses"], tiles["majors"]["CS"], tiles["goals"])
    matches = matcher.match(["AI & machine learning"], goal="Research career", text="robots")
    electives = blend([r for r in ranker.score(...) if r["elective"]], matches, weight=0.5)

A TF-IDF vectoriser with single words and two-word phrases ("machine learning") is fit on the major's course titles
and descriptions. The student's query is the picked tiles' keywords plus their free text, with the goal's related
tiles added at half weight. A course's interest score is the cosine similarity between its vector and the query's.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAJOR_KEYS = {"cs": "CS", "ds": "DS", "npb": "NPB"}
GOAL_WEIGHT = 0.5


class InterestMatcher:
    def __init__(self, courses, tiles, goals=()):
        self.tiles = {t["tile"]: " ".join(t["keywords"]) for t in tiles}
        self.goals = {g["goal"]: [t for t in g["related_tiles"] if t in self.tiles] for g in goals}
        self.codes = [c["code"] for c in courses]
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.vectors = self.tfidf.fit_transform(f"{c['title']} {c.get('description', '')}" for c in courses)
        self.terms = self.tfidf.get_feature_names_out()

    def _vector(self, text):
        return np.asarray(self.tfidf.transform([text]).todense()).ravel()

    def match(self, tiles=(), goal=None, text=""):
        """{code: {"score", "tile", "terms"}} for courses with any overlap; tile is the best-matching picked (or goal)
        tile, terms up to 3 shared words or phrases."""
        goal_tiles = [t for t in self.goals.get(goal, []) if t not in tiles]
        parts = [(self._vector(self.tiles[t]), 1.0, t) for t in tiles if t in self.tiles]
        parts += [(self._vector(self.tiles[t]), GOAL_WEIGHT, t) for t in goal_tiles]
        if text.strip():
            parts.append((self._vector(text), 1.0, None))
        if not parts:
            return {}
        query = sum(w * v for v, w, _ in parts)
        if not np.linalg.norm(query):
            return {}
        query = query / np.linalg.norm(query)
        scores = self.vectors @ query
        out = {}
        for i in np.flatnonzero(scores):
            row = self.vectors[i].toarray().ravel()
            best = max(parts, key=lambda p: (row @ p[0]) * p[1])
            shared = np.flatnonzero(row * query)
            top = shared[np.argsort(-(row * query)[shared])][:3]
            out[self.codes[i]] = {"score": float(scores[i]), "tile": best[2], "terms": [self.terms[j] for j in top]}
        return out


def because(m, picked=()):
    if not m:
        return ""
    if m["tile"] is None:
        source = "your own interests"
    elif m["tile"] in picked:
        source = m["tile"]
    else:
        source = f"{m['tile']} (from your goal)"
    return f"Because you picked {source} (matched: {', '.join(m['terms'])})"


def blend(electives, matches, weight):
    """Electives re-sorted by weight × interest + (1 − weight) × readiness, where interest is scaled so the best
    match among these electives is 1. Adds "interest", "blended" and "match" to each row."""
    top = max((matches.get(r["code"], {}).get("score", 0.0) for r in electives), default=0.0)
    out = []
    for r in electives:
        m = matches.get(r["code"])
        interest = m["score"] / top if m and top else 0.0
        w = weight if top else 0.0
        out.append({**r, "interest": round(interest, 3), "blended": round(w * interest + (1 - w) * r["score"], 3),
                    "match": m})
    return sorted(out, key=lambda r: -r["blended"])


def shortlist(scored, electives, k=15, min_electives=5):
    """The courses sent to the planner: the forest's top k, with its elective slots (at least `min_electives`) filled
    by the blended elective order instead."""
    core = [r for r in scored[:k] if not r["elective"]]
    return core + electives[:max(k - len(core), min_electives)]
