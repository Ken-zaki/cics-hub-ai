"""Evaluate synthetic smart-search and duplicate-detection examples."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from preprocess import normalize
except ImportError:
    from src.preprocess import normalize


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MIN_SEARCH_SCORE = 0.15
DUPLICATE_THRESHOLDS = [round(0.5 + step * 0.05, 2) for step in range(9)]
FALSE_POSITIVE_THRESHOLDS = (0.50, 0.55, 0.60)


def hybrid_features(text: str) -> list[str]:
    """Return word and padded per-word character 3-gram features."""
    features: list[str] = []
    for token in normalize(text):
        features.append(f"w:{token}")
        padded = f" {token} "
        features.extend(
            f"c:{padded[start : start + 3]}"
            for start in range(len(padded) - 2)
        )
    return features


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=hybrid_features,
        lowercase=False,
        norm="l2",
        smooth_idf=True,
        sublinear_tf=False,
        use_idf=True,
    )


def post_text(post: pd.Series) -> str:
    return f"{post['title']} {post['description']}"


def precision_at_five(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    return sum(post_id in relevant_ids for post_id in ranked_ids[:5]) / 5


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, post_id in enumerate(ranked_ids, start=1):
        if post_id in relevant_ids:
            return 1 / rank
    return 0.0


def evaluate_search(posts: pd.DataFrame, queries: pd.DataFrame) -> dict:
    documents = [post_text(post) for _, post in posts.iterrows()]
    vectorizer = make_vectorizer()
    document_vectors = vectorizer.fit_transform(documents)
    post_ids = posts["id"].astype(str).tolist()
    post_texts = [text.lower() for text in documents]
    query_results = []

    for _, query_row in queries.iterrows():
        query = str(query_row["query"])
        relevant_ids = set(str(query_row["expected_post_ids"]).split("|"))
        substring_ids = [
            post_id
            for post_id, text in zip(post_ids, post_texts)
            if query.strip().lower() in text
        ]
        query_vector = vectorizer.transform([query])
        scores = (document_vectors @ query_vector.T).toarray().ravel()
        ranked_indices = sorted(
            range(len(post_ids)),
            key=lambda index: (-scores[index], index),
        )
        tfidf_ids = [
            post_ids[index]
            for index in ranked_indices
            if scores[index] >= MIN_SEARCH_SCORE
        ]

        query_results.append(
            {
                "query": query,
                "expected_post_ids": sorted(relevant_ids),
                "substring": {
                    "precision_at_5": precision_at_five(
                        substring_ids, relevant_ids
                    ),
                    "mrr": reciprocal_rank(substring_ids, relevant_ids),
                    "top_5": substring_ids[:5],
                },
                "tfidf": {
                    "precision_at_5": precision_at_five(
                        tfidf_ids, relevant_ids
                    ),
                    "mrr": reciprocal_rank(tfidf_ids, relevant_ids),
                    "top_5": tfidf_ids[:5],
                },
            }
        )

    summary = {}
    for method in ("substring", "tfidf"):
        summary[method] = {
            "precision_at_5": sum(
                result[method]["precision_at_5"] for result in query_results
            )
            / len(query_results),
            "mrr": sum(result[method]["mrr"] for result in query_results)
            / len(query_results),
        }
    return {
        "query_count": len(query_results),
        "minimum_tfidf_score": MIN_SEARCH_SCORE,
        "summary": summary,
        "queries": query_results,
    }


def evaluate_duplicates(
    posts: pd.DataFrame, pairs: pd.DataFrame
) -> dict:
    posts_by_id = posts.set_index("id", drop=False)
    vectors_by_org = {}

    for org_code, org_posts in posts.groupby("org", sort=False):
        documents = [post_text(post) for _, post in org_posts.iterrows()]
        vectorizer = make_vectorizer()
        vectors_by_org[org_code] = (
            vectorizer,
            vectorizer.fit_transform(documents),
            org_posts["id"].astype(str).tolist(),
            org_posts.to_dict("records"),
        )

    pair_scores = []
    for _, pair in pairs.iterrows():
        existing = posts_by_id.loc[str(pair["existing_post_id"])]
        draft_post_id = str(pair["draft_post_id"]).strip()
        if draft_post_id:
            draft = posts_by_id.loc[draft_post_id]
            draft_text = post_text(draft)
        else:
            draft_text = f"{pair['draft_title']} {pair['draft_description']}"

        vectorizer, org_vectors, org_ids, _ = vectors_by_org[existing["org"]]
        existing_index = org_ids.index(str(existing["id"]))
        draft_vector = vectorizer.transform([draft_text])
        score = float((org_vectors[existing_index] @ draft_vector.T)[0, 0])
        pair_scores.append(
            {
                "existing_post_id": str(existing["id"]),
                "draft_post_id": draft_post_id or None,
                "is_duplicate": str(pair["is_duplicate"]).lower() == "true",
                "score": score,
            }
        )

    same_org_pairs = []
    for _, (vectorizer, org_vectors, org_ids, org_records) in vectors_by_org.items():
        similarities = (org_vectors @ org_vectors.T).toarray()
        for first_index in range(len(org_ids)):
            for second_index in range(first_index + 1, len(org_ids)):
                same_org_pairs.append(
                    {
                        "post_a_id": org_ids[first_index],
                        "title_a": str(org_records[first_index]["title"]),
                        "post_b_id": org_ids[second_index],
                        "title_b": str(org_records[second_index]["title"]),
                        "score": float(similarities[first_index, second_index]),
                    }
                )
    same_org_pairs.sort(
        key=lambda pair: (
            -pair["score"],
            pair["post_a_id"],
            pair["post_b_id"],
        )
    )
    false_positive_analysis = {
        "pair_count": len(same_org_pairs),
        "threshold_counts": [
            {
                "threshold": threshold,
                "false_positive_pairs": sum(
                    pair["score"] >= threshold for pair in same_org_pairs
                ),
                "false_positive_rate": (
                    sum(pair["score"] >= threshold for pair in same_org_pairs)
                    / len(same_org_pairs)
                    if same_org_pairs
                    else 0.0
                ),
            }
            for threshold in FALSE_POSITIVE_THRESHOLDS
        ],
        "top_5_non_duplicate_pairs": same_org_pairs[:5],
    }

    threshold_metrics = []
    for threshold in DUPLICATE_THRESHOLDS:
        true_positive = sum(
            result["is_duplicate"] and result["score"] >= threshold
            for result in pair_scores
        )
        false_positive = sum(
            not result["is_duplicate"] and result["score"] >= threshold
            for result in pair_scores
        )
        false_negative = sum(
            result["is_duplicate"] and result["score"] < threshold
            for result in pair_scores
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        threshold_metrics.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positive": int(true_positive),
                "false_positive": int(false_positive),
                "false_negative": int(false_negative),
            }
        )

    recommended = max(
        threshold_metrics,
        key=lambda result: (
            result["f1"],
            result["precision"],
            result["threshold"],
        ),
    )
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for metric in ("precision", "recall", "f1"):
        axis.plot(
            [result["threshold"] for result in threshold_metrics],
            [result[metric] for result in threshold_metrics],
            marker="o",
            label=metric.capitalize(),
        )
    axis.set(
        xlabel="Cosine similarity threshold",
        ylabel="Score",
        title="Synthetic duplicate-detection threshold evaluation",
        ylim=(0, 1.05),
        xticks=DUPLICATE_THRESHOLDS,
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "duplicate_thresholds.png", dpi=160)
    plt.close(figure)

    return {
        "pair_count": len(pair_scores),
        "positive_pairs": sum(result["is_duplicate"] for result in pair_scores),
        "negative_pairs": sum(not result["is_duplicate"] for result in pair_scores),
        "thresholds": threshold_metrics,
        "recommended_threshold": recommended,
        "pairs": pair_scores,
        "same_org_non_duplicate_analysis": false_positive_analysis,
    }


def write_report(metrics: dict) -> None:
    search = metrics["search"]
    duplicate = metrics["duplicates"]
    threshold = duplicate["recommended_threshold"]
    false_positive_analysis = duplicate["same_org_non_duplicate_analysis"]
    lines = [
        "# Synthetic similarity evaluation",
        "",
        "All seed posts, search queries, and duplicate examples in this evaluation "
        "are synthetic.",
        "",
        "## Search",
        "",
        f"Queries: {search['query_count']}; TF-IDF results are filtered at "
        f"cosine similarity >= {search['minimum_tfidf_score']:.2f}.",
        "",
        "| Method | Precision@5 | MRR |",
        "|---|---:|---:|",
    ]
    for method in ("substring", "tfidf"):
        scores = search["summary"][method]
        lines.append(
            f"| {method} | {scores['precision_at_5']:.3f} "
            f"| {scores['mrr']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Duplicate detection",
            "",
            f"Pairs: {duplicate['pair_count']} "
            f"({duplicate['positive_pairs']} reworded duplicates and "
            f"{duplicate['negative_pairs']} unrelated posts).",
            "",
            "| Threshold | Precision | Recall | F1 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for result in duplicate["thresholds"]:
        lines.append(
            f"| {result['threshold']:.2f} | {result['precision']:.3f} "
            f"| {result['recall']:.3f} | {result['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Best F1 in this synthetic evaluation: threshold "
            f"**{threshold['threshold']:.2f}** "
            f"(precision {threshold['precision']:.3f}, "
            f"recall {threshold['recall']:.3f}, F1 {threshold['f1']:.3f}).",
            "",
            "This is a small synthetic benchmark, not a production calibration. "
            "The app threshold is 0.50 based on this duplicate-pair F1 result; "
            "re-tune it using approved real examples.",
            "",
            "Threshold plot: `duplicate_thresholds.png`.",
            "",
            "## Different-post pairs within the same organization",
            "",
            f"All {false_positive_analysis['pair_count']} pairs of distinct "
            "seed posts within the same organization are treated as "
            "non-duplicates for this risk estimate.",
            "",
            "| Threshold | Similarity-positive pairs | Share of same-org pairs |",
            "|---:|---:|---:|",
        ]
    )
    for result in false_positive_analysis["threshold_counts"]:
        lines.append(
            f"| {result['threshold']:.2f} | "
            f"{result['false_positive_pairs']} | "
            f"{result['false_positive_rate'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "Five highest-scoring different-post pairs:",
            "",
            "| Post A | Post B | Similarity |",
            "|---|---|---:|",
        ]
    )
    for pair in false_positive_analysis["top_5_non_duplicate_pairs"]:
        lines.append(
            f"| {pair['title_a']} (`{pair['post_a_id']}`) | "
            f"{pair['title_b']} (`{pair['post_b_id']}`) | "
            f"{pair['score']:.3f} |"
        )
    lines.append("")
    (RESULTS_DIR / "similarity_evaluation.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    posts = pd.read_csv(ROOT / "data" / "seed_posts.csv").fillna("")
    queries = pd.read_csv(ROOT / "data" / "search_queries.csv").fillna("")
    pairs = pd.read_csv(ROOT / "data" / "duplicate_pairs.csv").fillna("")
    for dataset_name, dataset in (
        ("seed posts", posts),
        ("search queries", queries),
        ("duplicate pairs", pairs),
    ):
        if "source" not in dataset or set(dataset["source"]) != {"synthetic"}:
            raise ValueError(f"{dataset_name} must be marked synthetic")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "source": "synthetic",
        "method": (
            "word TF-IDF plus padded per-word character 3-grams; "
            "raw term frequency; smoothed IDF; L2 normalization"
        ),
        "search": evaluate_search(posts, queries),
    }
    metrics["duplicates"] = evaluate_duplicates(posts, pairs)
    (RESULTS_DIR / "similarity_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics)
    print((RESULTS_DIR / "similarity_evaluation.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
