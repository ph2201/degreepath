"""Course-offering random forest: how likely a course is to be taught in a given future quarter.

    from ml.offering import OfferingModel
    model = OfferingModel.train(index_courses)            # the "courses" list of ucd_course_index_2026-27.json
    model.predict(course, "Spring 2027")                  # {"p": 0.83, "label": "High"}

    python ml/offering.py                                 # evaluate and rewrite ml/offering_results.md

Cattlelog keeps each course's five most recent quarters (back to Fall 2022) plus the published Winter 2027 schedule,
and nothing for Spring or Fall 2026. Training uses that schedule as the answer: features come from each course's four
most recent quarters up to Winter 2026 (four, so courses on the Winter 2027 schedule, which lost one older quarter to
the five-quarter cap, look the same as the rest), and the label is whether it's on the Winter 2027 schedule.

Features are relative to the target season (how often the course ran in that season, whether it ran in the latest
observed one), so a forest trained on Winter answers also scores Spring and Fall. Subjects whose Winter 2027 list is
under half their Winter 2026 count are left out of training and testing, because their schedule looks unpublished
(ECS lists 11 courses against 42). Courses with fewer than 3 recorded quarters get "No data", never a guess.
"""
import os
import re
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier

SEASON_INDEX = {"Winter": 0, "Spring": 1, "Fall": 2}
TARGET = "Winter 2027"
DATA_END = "Winter 2026"
HISTORY = 4
MIN_RECORDS = 3
HIGH, LOW = 0.7, 0.3
PARAMS = {"n_estimators": 300, "min_samples_leaf": 5, "max_features": "sqrt"}

FEATURES = [
    "records",               # recorded quarters, up to 4
    "season_count",          # ... of those, in the target season
    "season_share",
    "latest_season",         # taught in the latest observed quarter of the target season (Winter 2026, Spring 2025, Fall 2025)
    "seasons_covered",       # distinct seasons among the records
    "span",                  # quarters from the oldest record to the newest (4 records over 3 quarters: every quarter)
    "quarters_since_last",   # quarters from the newest record to Winter 2026
    "course_number",
]


def quarter_index(term):
    """Fall, Winter, Spring as consecutive integers; None for summer sessions and unknown labels."""
    m = re.match(r"(Winter|Spring|Fall) (\d{4})$", term)
    return int(m.group(2)) * 3 + SEASON_INDEX[m.group(1)] if m else None


END = quarter_index(DATA_END)
LATEST = {s: max(q for q in range(END - 2, END + 1) if q % 3 == i) for s, i in SEASON_INDEX.items()}


def history(offered):
    """Indexes of the HISTORY most recent regular quarters up to Winter 2026 (never the target schedule itself)."""
    return sorted(q for q in map(quarter_index, offered or []) if q is not None and q <= END)[-HISTORY:]


def features(code, offered, season):
    qs = history(offered)
    n = re.search(r"\d+", code)
    same = [q for q in qs if q % 3 == SEASON_INDEX[season]]
    return [len(qs), len(same), len(same) / len(qs) if qs else 0.0, float(LATEST[season] in qs),
            len({q % 3 for q in qs}), qs[-1] - qs[0] if qs else 0, END - qs[-1] if qs else 99,
            int(n.group()) if n else 0]


def subject(code):
    return code.split()[0]


def unpublished_subjects(courses):
    """Subjects with at least 5 Winter 2026 courses but under half as many on the Winter 2027 schedule."""
    before = Counter(subject(c["code"]) for c in courses if DATA_END in (c.get("offered") or []))
    after = Counter(subject(c["code"]) for c in courses if TARGET in (c.get("offered") or []))
    return {s for s, n in before.items() if n >= 5 and after[s] < 0.5 * n}


def training_set(courses):
    """(codes, X, y) for courses with enough history in subjects whose Winter 2027 schedule looks complete."""
    skip = unpublished_subjects(courses)
    codes, rows, labels = [], [], []
    for c in courses:
        if subject(c["code"]) in skip or len(history(c.get("offered"))) < MIN_RECORDS:
            continue
        codes.append(c["code"])
        rows.append(features(c["code"], c.get("offered"), "Winter"))
        labels.append(TARGET in c["offered"])
    return codes, np.array(rows, dtype=float), np.array(labels, dtype=int)


def label(p):
    return "High" if p >= HIGH else "Medium" if p >= LOW else "Low"


class OfferingModel:
    def __init__(self, forest, unpublished):
        self.forest, self.unpublished = forest, unpublished

    @classmethod
    def train(cls, courses, params=None, seed=0):
        _, X, y = training_set(courses)
        forest = RandomForestClassifier(**(params or PARAMS), random_state=seed, n_jobs=-1).fit(X, y)
        return cls(forest.set_params(n_jobs=1), unpublished_subjects(courses))

    def predict(self, course, term):
        """{"p", "label"} for a course dict (code, offered) in a term like "Spring 2027"; p is None without a guess."""
        offered = course.get("offered") or []
        season = term.split()[0] if term.split() else ""
        if term == TARGET and TARGET in offered:
            return {"p": 1.0, "label": "Scheduled"}
        if term == TARGET and subject(course["code"]) not in self.unpublished:
            return {"p": 0.0, "label": "Not scheduled"}
        if season not in SEASON_INDEX or len(history(offered)) < MIN_RECORDS:
            return {"p": None, "label": "No data"}
        p = float(self.forest.predict_proba([features(course["code"], offered, season)])[0, 1])
        return {"p": round(p, 2), "label": label(p)}


def summarise(labels):
    """One line for a plan: how many planned courses fall under each label."""
    counts = Counter(labels)
    order = ["Scheduled", "High", "Medium", "Low", "Not scheduled", "No data"]
    return ", ".join(f"{counts[k]} {k}" for k in order if counts[k])


def evaluate(courses, folds=5, boot=2000, seed=0):
    """Stratified k-fold over courses: the forest against the checker's rule (taught in that season recently)."""
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    codes, X, y = training_set(courses)
    p = np.zeros(len(y))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        forest = RandomForestClassifier(**PARAMS, random_state=seed, n_jobs=-1).fit(X[train], y[train])
        p[test] = forest.predict_proba(X[test])[:, 1]
    f = {name: X[:, i] for i, name in enumerate(FEATURES)}
    rules = {"Taught in that season recently (the checker's rule)": (f["season_count"] > 0).astype(float),
             "Taught in the latest Winter (Winter 2026)": f["latest_season"]}
    rows = [("Offering forest", p)] + list(rules.items())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (boot, len(y)))
    forest_hit = ((p >= 0.5) == y).astype(float)
    out = {"n": len(y), "positive": int(y.sum()), "unpublished": sorted(unpublished_subjects(courses)), "rows": [],
           "labels": []}
    for name, s in rows:
        hit = ((s >= 0.5) == y).astype(float)
        gain = (forest_hit[idx] - hit[idx]).mean(axis=1)
        out["rows"].append({"name": name, "accuracy": hit.mean(), "auc": roc_auc_score(y, s),
                            "brier": brier_score_loss(y, s),
                            "gain": None if s is p else tuple(np.percentile(gain, [2.5, 97.5]))})
    for name in ["High", "Medium", "Low"]:
        mask = np.array([label(v) == name for v in p])
        out["labels"].append({"label": name, "courses": int(mask.sum()),
                              "offered": float(y[mask].mean()) if mask.any() else None})
    return out


def write_results(r, path):
    lines = ["# Offering forest evaluation", "",
             "Written by `python ml/offering.py`. Each course's four most recent quarters up to Winter 2026 predict "
             "whether it's on the published Winter 2027 schedule. Stratified 5-fold cross-validation over courses.", "",
             f"- Courses: {r['n']} with at least {MIN_RECORDS} recorded quarters; {r['positive']} "
             f"({r['positive'] / r['n']:.0%}) are on the Winter 2027 schedule.",
             f"- Left out because their Winter 2027 schedule looks unpublished: {', '.join(r['unpublished'])}.",
             "- Accuracy counts a probability of 0.5 or more as \"offered\". AUC measures how well the scores order "
             "offered courses above the rest (0.5 is chance). Brier is the mean squared error of the probability "
             "(lower is better). The interval is a 95% bootstrap over courses for the forest's accuracy gain.", "",
             "| Method | Accuracy | AUC | Brier | Forest's accuracy gain (95%) |", "| --- | --- | --- | --- | --- |"]
    for row in r["rows"]:
        gain = f"{row['gain'][0]:+.3f} to {row['gain'][1]:+.3f}" if row["gain"] else ""
        lines.append(f"| {row['name']} | {row['accuracy']:.3f} | {row['auc']:.3f} | {row['brier']:.3f} | {gain} |")
    lines += ["", "Confidence labels on held-out courses (`High` is 0.7 or more, `Low` under 0.3):", "",
              "| Label | Courses | Share actually on the Winter 2027 schedule |", "| --- | --- | --- |"]
    for row in r["labels"]:
        share = f"{row['offered']:.0%}" if row["offered"] is not None else ""
        lines.append(f"| {row['label']} | {row['courses']} | {share} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, ROOT)
    from planner import INDEX, load_json

    results = evaluate(load_json(INDEX)["courses"])
    out = os.path.join(ROOT, "ml", "offering_results.md")
    write_results(results, out)
    with open(out, encoding="utf-8") as f:
        print(f.read())
