"""Train the ComplainSense TF-IDF + Logistic Regression classifier."""

from pathlib import Path
import json
import hashlib

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.common.evaluation_holdout import (
    exclude_evaluation_cases,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/complaints_clean.csv"
OUTPUT = ROOT / "models/classifier"

SEED = 42
CLASSES = [
    "banking",
    "credit_reporting",
    "debt_collection",
]


def main():
    df = pd.read_csv(
        DATA,
        dtype={"complaint_id": str},
        keep_default_na=False,
    )

    # Mandatory protection of the frozen evaluation set.
    df = exclude_evaluation_cases(df)

    assert len(df) == 9594
    assert df["complaint_id"].is_unique
    assert df["text"].str.strip().ne("").all()
    assert set(df["label"].unique()) == set(CLASSES)

    train_df, val_df = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df["label"],
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                max_features=50000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=SEED,
            ),
        ),
    ])

    print("=== COMPLAINSENSE CLASSIFIER TRAINING ===")
    print("Training records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Frozen evaluation records used: 0")

    model.fit(train_df["text"], train_df["label"])

    predictions = model.predict(val_df["text"])

    accuracy = accuracy_score(val_df["label"], predictions)
    macro_f1 = f1_score(
        val_df["label"],
        predictions,
        average="macro",
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            val_df["label"],
            predictions,
            labels=CLASSES,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            val_df["label"],
            predictions,
            labels=CLASSES,
        )
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    model_path = OUTPUT / "logreg_tfidf.joblib"
    metadata_path = OUTPUT / "metadata.json"

    metadata = {
        "model_version": "logreg-tfidf-v1",
        "random_seed": SEED,
        "split_strategy": "stratified_random_80_20",
        "training_records": len(train_df),
        "validation_records": len(val_df),
        "eligible_records": len(df),
        "classes": CLASSES,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": confusion_matrix(
            val_df["label"],
            predictions,
            labels=CLASSES,
        ).tolist(),
        "exclusion_manifest_sha256": (
            hashlib.sha256(
                (
                    ROOT / "data/evaluation/exclusion_manifest.csv"
                ).read_bytes()
            ).hexdigest()
        ),
        "evaluation_holdout_used": False,
        "probabilities_calibrated": False,
    }

    joblib.dump(model, model_path)

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nSaved model:", model_path)
    print("Saved metadata:", metadata_path)
    print("\nPASS: Development training completed.")


if __name__ == "__main__":
    main()
