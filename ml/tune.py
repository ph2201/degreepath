"""Tune the course-ranking random forest on the anonymous histories and write ml/params.json and ml/results.md.

    python ml/tune.py            # full grid
    python ml/tune.py --quick    # small grid, for a fast check

Evaluation is leave-one-student-out: train on every other student, rank the held-out student's candidates at each
cut, and compare the top of the list with what they really took next. Holding out whole students (not single cuts)
keeps a student's own later quarters out of training, which would otherwise leak their choices.

A random forest's settings apply to every tree in it (each tree differs only by its random bootstrap sample and
feature choices), so tuning means choosing those shared settings: tree depth, leaf size, features per split,
class weighting. More trees only reduce noise, so n_estimators is fixed rather than searched.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.model_selection import ParameterGrid

ML = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ML))
from ml.ranker import DEFAULT_PARAMS, FEATURES, PARAMS, MajorIndex, fit_forest, training_queries  # noqa: E402
from planner import load_checkers, load_histories  # noqa: E402

K = 10
GRID = {"n_estimators": [200], "max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 15],
        "max_features": ["sqrt", 0.5], "class_weight": ["balanced_subsample"]}
QUICK = {"n_estimators": [100], "max_depth": [4, None], "min_samples_leaf": [1, 10], "max_features": ["sqrt"],
         "class_weight": ["balanced_subsample"]}


def metrics(scores, y, k=K):
    """recall@k, precision@k and NDCG@k for one query."""
    order = np.argsort(-scores, kind="stable")[:k]
    hits = y[order]
    gains = hits / np.log2(np.arange(2, len(hits) + 2))
    ideal = (1 / np.log2(np.arange(2, min(k, y.sum()) + 2))).sum()
    return {"recall": hits.sum() / y.sum(), "precision": hits.sum() / k, "ndcg": gains.sum() / ideal}


def baseline_scores(X):
    """Hand-written ordering to beat: missing required courses, then missing electives, then prerequisites
    for missing requirements, then lower course numbers."""
    f = {name: X[:, i] for i, name in enumerate(FEATURES)}
    return (f["fills_missing_fixed"] * 1000 + f["fills_missing_pick"] * 100 + np.minimum(f["unlocks_missing"], 9) * 10
            + (1 - f["course_number"] / 200))


def average(rows):
    return {m: float(np.mean([r[m] for r in rows])) for m in ("recall", "precision", "ndcg")}


def loso(queries, params, seed=0):
    """Mean metrics over every held-out query, training a forest per held-out student."""
    rows = []
    for student in sorted({q["student"] for q in queries}):
        train = [q for q in queries if q["student"] != student]
        forest = fit_forest(train, params, seed)
        rows += [metrics(forest.predict_proba(q["X"])[:, 1], q["y"]) for q in queries if q["student"] == student]
    return average(rows)


def per_student(queries, scorer):
    out = {}
    for student in sorted({q["student"] for q in queries}):
        out[student] = average([metrics(scorer(q), q["y"]) for q in queries if q["student"] == student])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    checkers, histories = load_checkers(), load_histories()
    index = {k: MajorIndex(chk) for k, chk in checkers.items()}
    queries = training_queries(index, histories)
    students = sorted({q["student"] for q in queries})
    rows = sum(len(q["y"]) for q in queries)
    positives = sum(int(q["y"].sum()) for q in queries)
    print(f"{len(queries)} queries from {len(students)} students ({', '.join(students)}); "
          f"{rows} candidate rows, {positives} positives")

    base = average([metrics(baseline_scores(q["X"]), q["y"]) for q in queries])
    default = loso(queries, DEFAULT_PARAMS)
    print(f"baseline rules : {base}")
    print(f"default forest : {default}")

    results, start = [], time.time()
    grid = list(ParameterGrid(QUICK if args.quick else GRID))
    for i, params in enumerate(grid, 1):
        score = loso(queries, params)
        results.append((score, params))
        print(f"[{i}/{len(grid)}] ndcg@{K}={score['ndcg']:.3f} recall@{K}={score['recall']:.3f} {params}", flush=True)
    results.sort(key=lambda r: (r[0]["ndcg"], r[0]["recall"]), reverse=True)
    best_score, best = results[0]
    print(f"best ({time.time() - start:.0f}s): {best_score} {best}")

    final = fit_forest(queries, best)
    importance = sorted(zip(FEATURES, final.feature_importances_), key=lambda p: -p[1])
    with open(PARAMS, "w") as f:
        json.dump({"params": best, "loso": best_score, "k": K, "students": students, "queries": len(queries)}, f,
                  indent=1)

    forest_by_student = {}
    for student in students:
        forest = fit_forest([q for q in queries if q["student"] != student], best)
        forest_by_student[student] = forest
    tuned = per_student(queries, lambda q: forest_by_student[q["student"]].predict_proba(q["X"])[:, 1])
    rules = per_student(queries, lambda q: baseline_scores(q["X"]))

    fmt = lambda m: f"{m['recall']:.2f} | {m['precision']:.2f} | {m['ndcg']:.2f}"  # noqa: E731
    lines = [
        "# Course-ranking random forest: results",
        "",
        f"Written by `python ml/tune.py{' --quick' if args.quick else ''}`. Leave-one-student-out over "
        f"{len(students)} histories ({len(queries)} cuts, {rows} candidate courses, {positives} taken). A cut hides "
        f"everything after one quarter; a candidate counts as a hit if the student took it in the next "
        f"two quarters. Metrics are at k = {K}.",
        "",
        "| Ranker | Recall@10 | Precision@10 | NDCG@10 |", "| --- | --- | --- | --- |",
        f"| Hand-written rules (baseline) | {fmt(base)} |",
        f"| Random forest, default settings | {fmt(default)} |",
        f"| Random forest, tuned | {fmt(best_score)} |",
        "",
        f"The tuned score is the best of {len(grid)} settings scored on the same students, so it is a little "
        "optimistic; with this few histories, treat differences under about 0.05 as noise.",
        "",
        f"**Chosen settings:** `{json.dumps(best)}`",
        "",
        "## Top settings", "", "| NDCG@10 | Recall@10 | Settings |", "| --- | --- | --- |",
        *[f"| {s['ndcg']:.3f} | {s['recall']:.3f} | `{json.dumps(p)}` |" for s, p in results[:8]],
        "",
        "## Per student (tuned forest vs rules)", "",
        "| Student | Forest recall | Forest precision | Forest NDCG | Rules recall | Rules precision | Rules NDCG |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *[f"| {s} | {fmt(tuned[s])} | {fmt(rules[s])} |" for s in students],
        "",
        "## Feature importance (forest trained on every history)", "",
        "| Feature | Importance |", "| --- | --- |",
        *[f"| {name} | {imp:.3f} |" for name, imp in importance],
    ]
    with open(os.path.join(ML, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {PARAMS} and ml/results.md")


if __name__ == "__main__":
    main()
