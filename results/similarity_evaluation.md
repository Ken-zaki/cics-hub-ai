# Synthetic similarity evaluation

All seed posts, search queries, and duplicate examples in this evaluation are synthetic.

## Search

Queries: 34; TF-IDF results are filtered at cosine similarity >= 0.15.

| Method | Precision@5 | MRR |
|---|---:|---:|
| substring | 0.241 | 0.294 |
| tfidf | 0.788 | 0.971 |

## Duplicate detection

Pairs: 40 (20 reworded duplicates and 20 unrelated posts).

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.50 | 1.000 | 0.600 | 0.750 |
| 0.55 | 1.000 | 0.300 | 0.462 |
| 0.60 | 1.000 | 0.100 | 0.182 |
| 0.65 | 1.000 | 0.050 | 0.095 |
| 0.70 | 0.000 | 0.000 | 0.000 |
| 0.75 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0.000 | 0.000 | 0.000 |
| 0.85 | 0.000 | 0.000 | 0.000 |
| 0.90 | 0.000 | 0.000 | 0.000 |

Best F1 in this synthetic evaluation: threshold **0.50** (precision 1.000, recall 0.600, F1 0.750).

This is a small synthetic benchmark, not a production calibration. The app threshold is 0.50 based on this duplicate-pair F1 result; re-tune it using approved real examples.

Threshold plot: `duplicate_thresholds.png`.

## Different-post pairs within the same organization

All 3120 pairs of distinct seed posts within the same organization are treated as non-duplicates for this risk estimate.

| Threshold | Similarity-positive pairs | Share of same-org pairs |
|---:|---:|---:|
| 0.50 | 0 | 0.00% |
| 0.55 | 0 | 0.00% |
| 0.60 | 0 | 0.00% |

Five highest-scoring different-post pairs:

| Post A | Post B | Similarity |
|---|---|---:|
| Payment verification for annual dues (`seed-110`) | Official receipt claiming for dues (`seed-118`) | 0.437 |
| Membership renewal for returning students (`seed-096`) | New member registration and fee guide (`seed-108`) | 0.433 |
| Payment verification for annual dues (`seed-112`) | Official receipt claiming for dues (`seed-120`) | 0.428 |
| Annual JPCS membership dues collection (`seed-084`) | Membership renewal for returning students (`seed-096`) | 0.421 |
| Payment verification for annual dues (`seed-109`) | Official receipt claiming for dues (`seed-117`) | 0.418 |
