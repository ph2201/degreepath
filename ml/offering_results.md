# Offering forest evaluation

Written by `python ml/offering.py`. Each course's four most recent quarters up to Winter 2026 predict whether it's on the published Winter 2027 schedule. Stratified 5-fold cross-validation over courses.

- Courses: 2444 with at least 3 recorded quarters; 1027 (42%) are on the Winter 2027 schedule.
- Left out because their Winter 2027 schedule looks unpublished: ECS, FAP, GEL, IMD, MIC, NRS, PAS, WLD.
- Accuracy counts a probability of 0.5 or more as "offered". AUC measures how well the scores order offered courses above the rest (0.5 is chance). Brier is the mean squared error of the probability (lower is better). The interval is a 95% bootstrap over courses for the forest's accuracy gain.

| Method | Accuracy | AUC | Brier | Forest's accuracy gain (95%) |
| --- | --- | --- | --- | --- |
| Offering forest | 0.803 | 0.862 | 0.147 |  |
| Taught in that season recently (the checker's rule) | 0.712 | 0.743 | 0.288 | +0.072 to +0.112 |
| Taught in the latest Winter (Winter 2026) | 0.792 | 0.798 | 0.208 | -0.000 to +0.023 |

Confidence labels on held-out courses (`High` is 0.7 or more, `Low` under 0.3):

| Label | Courses | Share actually on the Winter 2027 schedule |
| --- | --- | --- |
| High | 709 | 83% |
| Medium | 619 | 49% |
| Low | 1116 | 12% |
