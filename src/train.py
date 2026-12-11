import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

try:
    from preprocess import normalize
except ImportError:
    from src.preprocess import normalize


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Events", "Merch", "Membership Fee", "Educational"]


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=normalize,
        lowercase=False,
        token_pattern=None,
        ngram_range=(1, 1),
        sublinear_tf=False,
        norm="l2",
        smooth_idf=True,
    )


def build_report(
    y_true: pd.Series,
    y_pred: list[str],
    labels: list[str],
) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": {
            label: report[label]
            for label in labels
        },
    }


def cross_validation_metrics(
    classifier,
    texts: pd.Series,
    labels: pd.Series,
) -> dict:
    pipeline = Pipeline(
        [
            ("tfidf", make_vectorizer()),
            ("classifier", classifier),
        ]
    )
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
        "macro_f1": "f1_macro",
    }
    results = cross_validate(
        pipeline,
        texts,
        labels,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring=scoring,
        error_score="raise",
    )
    return {
        f"{metric}_mean": float(results[f"test_{metric}"].mean())
        for metric in scoring
    } | {
        f"{metric}_folds": [
            float(value) for value in results[f"test_{metric}"]
        ]
        for metric in scoring
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: list[str],
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_results_markdown(metrics: dict, output_path: Path) -> None:
    model_names = list(metrics["models"])
    per_class = metrics["models"][model_names[0]]["per_class"]
    support_summary = ", ".join(
        f"{int(per_class[label]['support'])} {label}"
        for label in metrics["labels"]
    )
    lines = [
        "# Model comparison",
        "",
        f"The holdout test set contains {metrics['dataset']['test_rows']} posts "
        f"({support_summary}); model selection",
        "should be interpreted cautiously because the current examples are synthetic.",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | 5-fold CV accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in model_names:
        test = metrics["models"][name]
        cv = metrics["cross_validation"][name]
        lines.append(
            f"| {name} | {test['accuracy']:.3f} | {test['macro_precision']:.3f} "
            f"| {test['macro_recall']:.3f} | {test['macro_f1']:.3f} "
            f"| {cv['accuracy_mean']:.3f} |"
        )
    lines.extend(["", "## Per-class holdout metrics", ""])
    for name in model_names:
        lines.extend(
            [
                f"### {name}",
                "",
                "| Category | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, scores in metrics["models"][name]["per_class"].items():
            lines.append(
                f"| {label} | {scores['precision']:.3f} | {scores['recall']:.3f} "
                f"| {scores['f1-score']:.3f} | {int(scores['support'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Confusion matrices",
            "",
            "- Logistic Regression: `confusion_logistic_regression.png`",
            "- Multinomial Naive Bayes: `confusion_naive_bayes.png`",
            "",
            "Five-fold stratified cross-validation is run on the training partition;",
            "the holdout partition is kept separate for final test metrics.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare CICS Hub post-category classifiers."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=ROOT / "data" / "seed_posts.csv",
        help="Labeled CSV path (default: data/seed_posts.csv).",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.csv_path).fillna("")
    required_columns = {"title", "description", "category"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")
    observed_labels = set(data["category"].astype(str))
    if observed_labels != set(LABELS):
        raise ValueError(
            f"Expected exactly {LABELS}; found {sorted(observed_labels)}"
        )

    texts = (data["title"].astype(str) + " " + data["description"].astype(str))
    targets = data["category"].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )

    vectorizer = make_vectorizer()
    train_features = vectorizer.fit_transform(x_train)
    test_features = vectorizer.transform(x_test)
    classifiers = {
        "Logistic Regression": LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
    }

    metrics = {
        "labels": LABELS,
        "dataset": {
            "rows": int(len(data)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "class_counts": {
                label: int(count)
                for label, count in data["category"].value_counts().items()
            },
            "source_counts": {
                str(source): int(count)
                for source, count in data.get(
                    "source", pd.Series(["unspecified"] * len(data))
                ).value_counts().items()
            },
        },
        "models": {},
        "cross_validation": {},
    }

    results_dir = ROOT / "results"
    model_dir = ROOT / "model"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for name, classifier in classifiers.items():
        classifier.fit(train_features, y_train)
        predictions = classifier.predict(test_features).tolist()
        metrics["models"][name] = build_report(y_test, predictions, LABELS)
        metrics["cross_validation"][name] = cross_validation_metrics(
            classifier, x_train, y_train
        )
        filename = (
            "logistic_regression"
            if name == "Logistic Regression"
            else "naive_bayes"
        )
        save_confusion_matrix(
            y_test,
            predictions,
            LABELS,
            results_dir / f"confusion_{filename}.png",
            f"{name} confusion matrix",
        )

    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(
        classifiers["Logistic Regression"],
        model_dir / "logistic_regression.joblib",
    )
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_results_markdown(metrics, results_dir / "results.md")
    print((results_dir / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
