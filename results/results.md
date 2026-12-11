# Model comparison

The holdout test set contains 32 posts (8 Events, 8 Merch, 8 Membership Fee, 8 Educational); model selection
should be interpreted cautiously because the current examples are synthetic.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | 5-fold CV accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 |
| Multinomial Naive Bayes | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 |

## Per-class holdout metrics

### Logistic Regression

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Events | 1.000 | 1.000 | 1.000 | 8 |
| Merch | 1.000 | 1.000 | 1.000 | 8 |
| Membership Fee | 1.000 | 1.000 | 1.000 | 8 |
| Educational | 1.000 | 1.000 | 1.000 | 8 |

### Multinomial Naive Bayes

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Events | 1.000 | 1.000 | 1.000 | 8 |
| Merch | 1.000 | 1.000 | 1.000 | 8 |
| Membership Fee | 1.000 | 1.000 | 1.000 | 8 |
| Educational | 1.000 | 1.000 | 1.000 | 8 |

## Confusion matrices

- Logistic Regression: `confusion_logistic_regression.png`
- Multinomial Naive Bayes: `confusion_naive_bayes.png`

Five-fold stratified cross-validation is run on the training partition;
the holdout partition is kept separate for final test metrics.
