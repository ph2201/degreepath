"""Export and draw the course-ranking random forest's feature matrix.

    python ml/feature_matrix.py                                   # writes ml/output/feature_matrix.csv and .png
    python ml/feature_matrix.py --student npb-02 --rows 12 --show

The matrix is exactly what ml/ranker.py trains on: one row per (student, cut, candidate course), the 15 columns in
FEATURES, and the label `took_it` (1 if the student took the course in the next two quarters). The figure shows its
size, a heatmap of a few rows for one student, and each feature's average for taken vs not-taken courses.
"""
import argparse
import csv
import os
import sys

import numpy as np

ML = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ML))
from ml.ranker import FEATURES, MajorIndex, training_queries  # noqa: E402
from planner import load_checkers, load_histories  # noqa: E402

OUT = os.path.join(ML, "output")
TAKEN, NOT_TAKEN = "#2a78d6", "#b4b2a9"
LABELS = {
    "fills_missing_fixed": "Fills a required course",
    "fills_missing_pick": "Counts as a needed elective",
    "in_any_requirement": "Named in the major",
    "course_number": "Course number",
    "units": "Units",
    "unlocks": "Prerequisite for (courses)",
    "unlocks_missing": "Prerequisite for (still needed)",
    "follows_last_term": "Follows last quarter",
    "has_prereqs": "Has prerequisites",
    "offered_next_season": "Offered next season",
    "times_offered": "Times offered recently",
    "subject_share": "Share in same subject",
    "text_similarity": "Similar to past courses",
    "progress": "Student's progress",
    "courses_done": "Courses done",
}
PER_STUDENT = {"progress", "courses_done"}


def build_queries():
    checkers = load_checkers()
    index = {k: MajorIndex(chk) for k, chk in checkers.items()}
    return training_queries(index, load_histories())


def write_csv(queries, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["student", "cut", "course", *FEATURES, "took_it"])
        for q in queries:
            for code, x, y in zip(q["codes"], q["X"], q["y"]):
                w.writerow([q["student"], q["cut"], code, *(f"{v:g}" for v in np.round(x, 4)), int(y)])


def pick_query(queries, student, cut):
    mine = [q for q in queries if q["student"] == student]
    if not mine:
        sys.exit(f"no cut points for {student}; students: {', '.join(sorted({q['student'] for q in queries}))}")
    if cut:
        match = [q for q in mine if q["cut"] == cut]
        if not match:
            sys.exit(f"{student} has no cut {cut!r}; cuts: {', '.join(q['cut'] for q in mine)}")
        return match[0]
    return next((q for q in mine if q["y"].sum() >= 3), mine[0])


def sample_rows(q, n):
    """Every course the student took next, then the not-taken courses that look most like requirements."""
    f = {name: i for i, name in enumerate(FEATURES)}
    taken = [i for i in range(len(q["y"])) if q["y"][i]][:n]
    likeness = lambda i: (q["X"][i][f["fills_missing_fixed"]], q["X"][i][f["fills_missing_pick"]],  # noqa: E731
                          q["X"][i][f["unlocks_missing"]], q["X"][i][f["text_similarity"]])
    rest = sorted((i for i in range(len(q["y"])) if not q["y"][i]), key=likeness, reverse=True)
    return taken + rest[: n - len(taken)]


def draw(queries, q, idx, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.vstack([qq["X"] for qq in queries])
    y = np.concatenate([qq["y"] for qq in queries])
    lo, hi = X.min(axis=0), X.max(axis=0)
    scale = lambda v: (v - lo) / np.where(hi > lo, hi - lo, 1)  # noqa: E731

    fig = plt.figure(figsize=(14, 13))
    grid = fig.add_gridspec(2, 1, height_ratios=[len(idx) + 4, 15], hspace=0.45, top=0.95)
    students = len({qq["student"] for qq in queries})
    fig.suptitle(f"Ranking forest feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features, "
                 f"{int(y.sum())} taken ({y.mean():.1%}), {students} students, {len(queries)} cut points",
                 fontsize=14, y=0.995)

    ax = fig.add_subplot(grid[0])
    sample = q["X"][idx]
    labels = q["y"][idx]
    shown = np.column_stack([scale(sample), labels])
    ax.imshow(shown, cmap="Blues", vmin=-0.15, vmax=1.6, aspect="auto")
    for r in range(len(idx)):
        for c, v in enumerate(sample[r]):
            ax.text(c, r, f"{v:g}" if float(v).is_integer() else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if shown[r, c] > 0.6 else "black")
        ax.text(len(FEATURES), r, str(int(labels[r])), ha="center", va="center", fontsize=9, fontweight="bold",
                color="white" if labels[r] else "#5f5e5a")
    ax.set_xticks(range(len(FEATURES) + 1), [*(LABELS[f] for f in FEATURES), "Took it"], rotation=50, ha="right",
                  fontsize=9)
    ax.set_yticks(range(len(idx)), [q["codes"][i] for i in idx], fontsize=9)
    ax.set_title(f"Hand-picked sample: {q['student']} after {q['cut']}, the courses taken next and the closest "
                 f"others, {len(idx)} of {len(q['codes'])} candidates (darker = higher within its column)",
                 fontsize=11, loc="left")
    ax.axvline(len(FEATURES) - 0.5, color="white", linewidth=3)

    ax = fig.add_subplot(grid[1])
    keep = [i for i, f in enumerate(FEATURES) if f not in PER_STUDENT]
    pos, neg = scale(X[y == 1]).mean(axis=0)[keep], scale(X[y == 0]).mean(axis=0)[keep]
    rows = np.arange(len(keep))
    ax.barh(rows - 0.2, pos, height=0.38, color=TAKEN, label=f"Courses students took ({int(y.sum())})")
    ax.barh(rows + 0.2, neg, height=0.38, color=NOT_TAKEN, label=f"Courses they didn't ({int((y == 0).sum()):,})")
    ax.set_yticks(rows, [LABELS[FEATURES[i]] for i in keep], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average value, scaled 0–1 per feature")
    ax.set_title("Average feature value: taken vs not taken (student-level features left out: the same for every "
                 "course at a cut)", fontsize=11, loc="left")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", color="#e1e0d9")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--student", default="cs-03", help="history to sample rows from (default cs-03)")
    ap.add_argument("--cut", help='quarter to cut after, e.g. "Winter 2024" (default: first with 3+ courses taken)')
    ap.add_argument("--rows", type=int, default=10, help="sample rows in the heatmap (default 10)")
    ap.add_argument("--out", default=OUT, help="output folder (default ml/output)")
    ap.add_argument("--show", action="store_true", help="also open the figure (or show it inline in Colab)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    queries = build_queries()
    csv_path = os.path.join(args.out, "feature_matrix.csv")
    png_path = os.path.join(args.out, "feature_matrix.png")
    write_csv(queries, csv_path)
    q = pick_query(queries, args.student, args.cut)
    draw(queries, q, sample_rows(q, args.rows), png_path, args.show)
    rows = sum(len(qq["y"]) for qq in queries)
    print(f"wrote {csv_path} ({rows:,} rows × {len(FEATURES)} features + label)")
    print(f"wrote {png_path} (sample: {q['student']} after {q['cut']})")


if __name__ == "__main__":
    main()
