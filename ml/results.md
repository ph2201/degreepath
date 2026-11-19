# Course-ranking random forest: results

Written by `python ml/tune.py`. Leave-one-student-out over 8 histories (70 cuts, 7270 candidate courses, 240 taken). A cut hides everything after one quarter; a candidate counts as a hit if the student took it in the next two quarters. Metrics are at k = 10.

| Ranker | Recall@10 | Precision@10 | NDCG@10 |
| --- | --- | --- | --- |
| Hand-written rules (baseline) | 0.64 | 0.21 | 0.47 |
| Random forest, default settings | 0.71 | 0.23 | 0.68 |
| Random forest, tuned | 0.75 | 0.24 | 0.69 |

The tuned score is the best of 18 settings scored on the same students, so it is a little optimistic; with this few histories, treat differences under about 0.05 as noise.

**Chosen settings:** `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200}`

## Top settings

| NDCG@10 | Recall@10 | Settings |
| --- | --- | --- |
| 0.693 | 0.746 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.691 | 0.767 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 200}` |
| 0.691 | 0.731 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.689 | 0.749 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 1, "n_estimators": 200}` |
| 0.678 | 0.712 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.676 | 0.717 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200}` |
| 0.669 | 0.713 | `{"class_weight": "balanced_subsample", "max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 15, "n_estimators": 200}` |
| 0.666 | 0.705 | `{"class_weight": "balanced_subsample", "max_depth": null, "max_features": 0.5, "min_samples_leaf": 15, "n_estimators": 200}` |

## Per student (tuned forest vs rules)

| Student | Forest recall | Forest precision | Forest NDCG | Rules recall | Rules precision | Rules NDCG |
| --- | --- | --- | --- | --- | --- | --- |
| cs-01 | 0.79 | 0.30 | 0.65 | 0.49 | 0.22 | 0.46 |
| cs-02 | 0.75 | 0.30 | 0.47 | 0.75 | 0.30 | 0.56 |
| cs-03 | 0.62 | 0.32 | 0.65 | 0.54 | 0.27 | 0.54 |
| cs-04 | 0.48 | 0.23 | 0.52 | 0.49 | 0.23 | 0.45 |
| npb-01 | 0.81 | 0.24 | 0.77 | 0.74 | 0.21 | 0.46 |
| npb-02 | 0.88 | 0.26 | 0.81 | 0.71 | 0.21 | 0.43 |
| npb-03 | 0.65 | 0.20 | 0.65 | 1.00 | 0.30 | 0.81 |
| npb-04 | 0.86 | 0.14 | 0.71 | 0.61 | 0.11 | 0.40 |

## Feature importance (forest trained on every history)

| Feature | Importance |
| --- | --- |
| unlocks_missing | 0.169 |
| text_similarity | 0.137 |
| unlocks | 0.116 |
| times_offered | 0.113 |
| fills_missing_fixed | 0.104 |
| course_number | 0.078 |
| subject_share | 0.078 |
| courses_done | 0.062 |
| progress | 0.044 |
| fills_missing_pick | 0.028 |
| offered_next_season | 0.025 |
| units | 0.013 |
| has_prereqs | 0.013 |
| follows_last_term | 0.012 |
| in_any_requirement | 0.008 |
