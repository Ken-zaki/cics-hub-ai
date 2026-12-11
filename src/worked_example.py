"""Run one synthetic seed post through the exported Dart classifier model."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

try:
    from preprocess import normalize
except ImportError:
    from src.preprocess import normalize


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_POST_ID = "seed-001"
TOP_TERM_COUNT = 8
DISPLAY_PRECISION = 12


def load_post(post_id: str) -> dict[str, str]:
    with (ROOT / "data" / "seed_posts.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        for post in csv.DictReader(source):
            if post["id"] == post_id:
                return post
    raise ValueError(f"Seed post not found: {post_id}")


def classify_with_exported_model(text: str, model: dict) -> dict:
    counts = Counter(normalize(text))
    vocabulary = model["vocabulary"]
    idf = model["idf"]
    weighted_terms = {
        term: count * idf[vocabulary[term]]
        for term, count in counts.items()
        if term in vocabulary
    }
    norm = math.sqrt(sum(weight * weight for weight in weighted_terms.values()))
    if norm:
        weighted_terms = {
            term: weight / norm for term, weight in weighted_terms.items()
        }

    scores = []
    for label, coefficients, intercept in zip(
        model["labels"], model["coef"], model["intercept"], strict=True
    ):
        score = intercept + sum(
            coefficients[vocabulary[term]] * weight
            for term, weight in weighted_terms.items()
        )
        scores.append((label, score))

    max_score = max(score for _, score in scores)
    exponentials = [math.exp(score - max_score) for _, score in scores]
    total = sum(exponentials)
    probabilities = [
        (label, exponential / total)
        for (label, _), exponential in zip(scores, exponentials, strict=True)
    ]
    predicted_label = max(probabilities, key=lambda item: item[1])[0]

    return {
        "top_tfidf_terms": [
            {
                "term": term,
                "weight": f"{weight:.{DISPLAY_PRECISION}f}",
            }
            for term, weight in sorted(
                weighted_terms.items(), key=lambda item: -item[1]
            )[:TOP_TERM_COUNT]
        ],
        "class_scores": [
            {"label": label, "score": f"{score:.{DISPLAY_PRECISION}f}"}
            for label, score in scores
        ],
        "softmax_probabilities": [
            {
                "label": label,
                "probability": f"{probability:.{DISPLAY_PRECISION}f}",
            }
            for label, probability in probabilities
        ],
        "prediction": predicted_label,
    }


def main() -> None:
    post = load_post(SAMPLE_POST_ID)
    model_path = ROOT / "model" / "category_model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    text = f"{post['title']} {post['description']}"
    result = {
        "source": "synthetic seed post",
        "post_id": post["id"],
        "title": post["title"],
        "text": text,
        "model": "model/category_model.json",
        **classify_with_exported_model(text, model),
    }
    output_path = ROOT / "results" / "worked_example.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(output_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
