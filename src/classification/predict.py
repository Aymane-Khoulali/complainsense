"""Real ComplainSense classifier inference using trained Logistic Regression."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models/classifier/logreg_tfidf.joblib"

CATEGORIES = (
    "banking",
    "credit_reporting",
    "debt_collection",
)


@lru_cache(maxsize=1)
def load_classifier():
    """Load the trained TF-IDF + Logistic Regression pipeline once."""

    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Classifier artifact not found: {DEFAULT_MODEL_PATH}. "
            "Run python -m src.classification.train first."
        )

    model = joblib.load(DEFAULT_MODEL_PATH)

    if set(model.classes_) != set(CATEGORIES):
        raise ValueError("Classifier classes do not match the integration contract.")

    return model


def predict_complaint(text: str) -> dict:
    """Return actual model predictions and supporting influential features."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint text must be a non-empty string.")

    model = load_classifier()

    probabilities = model.predict_proba([text])[0]
    classes = list(model.classes_)

    best_index = int(np.argmax(probabilities))
    predicted_category = str(classes[best_index])
    confidence = float(probabilities[best_index])

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    class_index = list(classifier.classes_).index(predicted_category)
    weights = classifier.coef_[class_index]

    contributions = vector.multiply(weights).tocoo()

    influential = sorted(
        (
            (str(feature_names[col]), float(value))
            for col, value in zip(contributions.col, contributions.data)
            if value > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "predicted_category": predicted_category,
        "class_probabilities": {
            str(category): float(probability)
            for category, probability in zip(classes, probabilities)
        },
        "confidence": confidence,
        "influential_features": [
            feature for feature, _ in influential[:5]
        ],
    }
