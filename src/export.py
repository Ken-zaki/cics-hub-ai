import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING_RULES = (
    r"Lowercase; remove URLs matching https?://\S+ or www\.\S+; replace "
    "characters outside ASCII a-z, 0-9, and whitespace with spaces; collapse "
    "whitespace; split on spaces; drop tokens shorter than 2 characters. "
    "No stemming or stop-word removal. Input is title + one space + description."
)

GOLDEN_TEXTS = [
    "CICS Tech Summit registration is open. Join student innovators and industry guests for talks, demos, and networking. Register for the event.",
    "Game Night Pixel Party: tara, join board games, mini tournaments, and snacks at the student lounge.",
    "Register for the Inter-org Sports Fest and cheer for your course in basketball, volleyball, and mobile games.",
    "Order the official CICS department shirt in your size. Pre-order the navy and gold merch and pay before claiming day.",
    "Get your org lanyard and ID holder. Select a color on the order form and pay the treasurer before Thursday.",
    "Reserve the limited edition varsity jacket. Check the size guide and send your down payment to confirm your merch order.",
    "Settle your annual membership fee and dues to activate member benefits. Send payment proof to the treasurer.",
    "Reminder: membership dues are due Friday. Pay the semester fee and send your receipt to update the member roster.",
    "Renew your org membership by completing registration and paying the annual fee before the deadline.",
    "Join a beginner Python workshop to learn variables, loops, and functions. Bring your laptop for hands-on coding exercises.",
    "Learn Git and GitHub with guided practice on commits, branches, and pull requests in this bootcamp.",
    "Attend the cybersecurity awareness seminar to learn about phishing, password safety, and secure browsing.",
    "Pre-order an ACCESS hoodie; check the size chart, submit your order, and keep the receipt for claiming day.",
    "Pay the one-time membership fee to access org activities, voting, and member-only announcements.",
    "Build your first Flutter interface and learn widgets, layouts, and hot reload in this beginner lab.",
]


def rounded_matrix(values) -> list[list[float]]:
    return [[round(float(value), 6) for value in row] for row in values]


def main() -> None:
    model_dir = ROOT / "model"
    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    classifier = joblib.load(model_dir / "logistic_regression.joblib")
    artifact = {
        "version": "1.0.0",
        "labels": [str(label) for label in classifier.classes_],
        "vocabulary": {
            term: int(index)
            for term, index in vectorizer.vocabulary_.items()
        },
        "idf": [round(float(value), 6) for value in vectorizer.idf_],
        "coef": rounded_matrix(classifier.coef_),
        "intercept": [round(float(value), 6) for value in classifier.intercept_],
        "preprocessing_rules": PREPROCESSING_RULES,
    }
    model_path = model_dir / "category_model.json"
    model_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    probabilities = classifier.predict_proba(vectorizer.transform(GOLDEN_TEXTS))
    predicted_labels = classifier.predict(vectorizer.transform(GOLDEN_TEXTS))
    golden = {
        "version": artifact["version"],
        "predictions": [
            {
                "text": text,
                "label": str(label),
                "probabilities": {
                    str(category): round(float(probability), 10)
                    for category, probability in zip(
                        classifier.classes_, row, strict=True
                    )
                },
            }
            for text, label, row in zip(
                GOLDEN_TEXTS, predicted_labels, probabilities, strict=True
            )
        ],
    }
    golden_path = ROOT / "tests" / "golden_predictions.json"
    golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"Exported {model_path}")
    print(f"Wrote {len(golden['predictions'])} golden predictions to {golden_path}")


if __name__ == "__main__":
    main()
