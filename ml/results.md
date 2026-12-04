# Course-ranking random forest: results

> **Note:** These metrics were measured on the private 11-student UC Davis evaluation cohort. To protect student privacy, `data/histories/` in this public repository contains synthetic example histories instead.

Written by `python ml/tune.py`. Leave-one-student-out over 11 histories (97 cuts, 9139 candidate courses, 320 taken). A cut hides everything after one quarter; a candidate counts as a hit if the student took it in the next two quarters. Metrics are at k = 10.

| Ranker | Recall@10 | Precision@10 | NDCG@10 |
| --- | --- | --- | --- |
| Hand-written rules (baseline) | 0.56 | 0.18 | 0.39 |
| Popularity: what other students took next (baseline) | 0.42 | 0.12 | 0.25 |
| Random forest, default settings | 0.71 | 0.22 | 0.66 |
| Random forest, tuned | 0.73 | 0.23 | 0.67 |

The tuned score is the best of 18 settings scored on the same students, so it is a little optimistic.

## How sure we can be (2000 bootstrap resamples of whole students, 95% intervals)

A difference whose interval includes 0 could be noise from having so few students.

| Ranker | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Forest | 0.64 to 0.80 | 0.59 to 0.73 |
| Rules | 0.44 to 0.66 | 0.30 to 0.48 |
| Popularity | 0.30 to 0.51 | 0.19 to 0.29 |
| Forest minus rules | 0.07 to 0.29 | 0.17 to 0.37 |
| Forest minus popularity | 0.24 to 0.37 | 0.36 to 0.47 |

**Chosen settings:** `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200}`

## Top settings

| NDCG@10 | Recall@10 | Settings |
| --- | --- | --- |
| 0.668 | 0.729 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.659 | 0.728 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.658 | 0.741 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 200}` |
| 0.656 | 0.711 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.654 | 0.719 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 15, "n_estimators": 200}` |
| 0.652 | 0.740 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 1, "n_estimators": 200}` |
| 0.646 | 0.725 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 200}` |
| 0.645 | 0.707 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": 0.5, "min_samples_leaf": 15, "n_estimators": 200}` |

## Per student: recall | precision | NDCG

| Student | Forest | Rules | Popularity |
| --- | --- | --- | --- |
| cs-01 | 0.62 / 0.28 / 0.57 | 0.49 / 0.22 / 0.46 | 0.31 / 0.13 / 0.22 |
| cs-02 | 0.75 / 0.30 / 0.54 | 0.75 / 0.30 / 0.56 | 0.25 / 0.10 / 0.25 |
| cs-03 | 0.67 / 0.34 / 0.66 | 0.54 / 0.27 / 0.54 | 0.35 / 0.15 / 0.26 |
| cs-04 | 0.51 / 0.25 / 0.54 | 0.49 / 0.23 / 0.45 | 0.11 / 0.05 / 0.08 |
| ds-01 | 0.85 / 0.22 / 0.72 | 0.20 / 0.07 / 0.13 | 0.44 / 0.13 / 0.31 |
| ds-02 | 0.61 / 0.18 / 0.45 | 0.48 / 0.16 / 0.24 | 0.12 / 0.06 / 0.13 |
| ds-03 | 0.62 / 0.19 / 0.61 | 0.37 / 0.10 / 0.18 | 0.52 / 0.14 / 0.32 |
| npb-01 | 0.85 / 0.25 / 0.78 | 0.74 / 0.21 / 0.46 | 0.53 / 0.15 / 0.29 |
| npb-02 | 0.88 / 0.26 / 0.84 | 0.71 / 0.21 / 0.43 | 0.54 / 0.16 / 0.28 |
| npb-03 | 0.65 / 0.20 / 0.64 | 1.00 / 0.30 / 0.81 | 0.65 / 0.20 / 0.34 |
| npb-04 | 0.82 / 0.14 / 0.72 | 0.61 / 0.11 / 0.40 | 0.58 / 0.10 / 0.25 |

## Feature importance (forest trained on every history)

| Feature | Importance |
| --- | --- |
| text_similarity | 0.127 |
| fills_missing_fixed | 0.113 |
| unlocks_missing | 0.111 |
| unlocks | 0.103 |
| times_offered | 0.098 |
| course_number | 0.097 |
| subject_share | 0.080 |
| courses_done | 0.063 |
| progress | 0.053 |
| offered_next_season | 0.044 |
| in_any_requirement | 0.029 |
| follows_last_term | 0.024 |
| fills_missing_pick | 0.023 |
| has_prereqs | 0.018 |
| units | 0.018 |
