"""Automated tests for the real ComplainSense classifier."""

import importlib.util
import sys

import pytest

from src.classification.predict import (
    CATEGORIES,
    load_classifier,
    predict_complaint,
)
from src.classification.agent_adapter import classify_complaint


EXAMPLES = [
    (
        "My checking account was charged an unauthorized overdraft fee.",
        "banking",
    ),
    (
        "Equifax refuses to correct inaccurate information on my credit report.",
        "credit_reporting",
    ),
    (
        "A debt collection agency keeps calling me about a paid debt.",
        "debt_collection",
    ),
]


def test_saved_classifier_loads():
    model = load_classifier()

    assert set(model.classes_) == set(CATEGORIES)
    assert callable(model.predict)
    assert callable(model.predict_proba)


@pytest.mark.parametrize("complaint,expected", EXAMPLES)
def test_real_classifier_predictions(complaint, expected):
    result = predict_complaint(complaint)

    assert result["predicted_category"] == expected

    probabilities = result["class_probabilities"]

    assert set(probabilities) == set(CATEGORIES)
    assert all(0 <= value <= 1 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0)

    assert result["confidence"] == pytest.approx(
        probabilities[expected]
    )

    assert result["confidence"] == pytest.approx(
        max(probabilities.values())
    )

    assert isinstance(result["influential_features"], list)
    assert all(
        isinstance(feature, str)
        for feature in result["influential_features"]
    )


@pytest.mark.parametrize("invalid_text", ["", "   ", None, 123])
def test_invalid_complaint_text_rejected(invalid_text):
    with pytest.raises(ValueError):
        predict_complaint(invalid_text)


def test_classifier_adapter_matches_shared_schema():
    """Verify the real adapter when Ghizlane's schema is available."""

    if importlib.util.find_spec(
        "src.pipeline.agent_schemas"
    ) is None:
        pytest.skip(
            "Shared agent schemas not present on this branch."
        )

    from src.pipeline.agent_schemas import (
        ComplaintInput,
        ClassificationResult,
    )

    complaint = ComplaintInput(
        complaint_id="TEST-BANK-001",
        complaint_text=EXAMPLES[0][0],
    )

    result = classify_complaint(complaint)

    assert isinstance(result, ClassificationResult)
    assert result.predicted_category == "banking"
    assert set(result.class_probabilities) == set(CATEGORIES)
    assert sum(result.class_probabilities.values()) == pytest.approx(1.0)
    assert result.confidence == pytest.approx(
        result.class_probabilities[result.predicted_category]
    )
