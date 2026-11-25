"""Contract checks for future real ML adapters.

Uses synthetic data only.
Does not load trained models, invoke Gemini,
or access the frozen evaluation dataset.
"""

import math

import pytest
from pydantic import ValidationError

from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
    RetrievalResult,
)


CATEGORIES = {
    "banking",
    "credit_reporting",
    "debt_collection",
}


@pytest.fixture
def fictional_complaint():
    return ComplaintInput(
        complaint_id="SYNTHETIC-CONTRACT-001",
        complaint_text=(
            "I noticed an unfamiliar debit card payment "
            "in my fictional checking account."
        ),
    )


def assert_classification_contract(payload):
    """Verify expected output from a trained classifier."""

    result = ClassificationResult.model_validate(payload)

    assert set(result.class_probabilities) == CATEGORIES

    probabilities = result.class_probabilities

    assert all(
        math.isfinite(value) and 0 <= value <= 1
        for value in probabilities.values()
    )

    assert math.isclose(
        sum(probabilities.values()),
        1.0,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert result.predicted_category in CATEGORIES

    predicted_probability = probabilities[
        result.predicted_category
    ]

    assert math.isclose(
        result.confidence,
        predicted_probability,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert predicted_probability == max(
        probabilities.values()
    )

    assert all(
        isinstance(feature, str) and feature.strip()
        for feature in result.influential_features
    )

    return result


def assert_retrieval_contract(payload):
    """Verify expected output from the semantic retriever."""

    result = RetrievalResult.model_validate(payload)

    identifiers = []

    for case in result.retrieved_cases:
        assert case.complaint_id.strip()
        assert case.supporting_excerpt.strip()
        assert math.isfinite(case.similarity_score)

        identifiers.append(case.complaint_id)

    assert len(identifiers) == len(set(identifiers))

    return result


def test_fictional_complaint_input(fictional_complaint):
    assert fictional_complaint.complaint_id.startswith(
        "SYNTHETIC-"
    )


def test_valid_classifier_output():
    payload = {
        "predicted_category": "banking",
        "class_probabilities": {
            "banking": 0.90,
            "credit_reporting": 0.06,
            "debt_collection": 0.04,
        },
        "confidence": 0.90,
        "influential_features": [
            "debit card",
            "checking account",
        ],
    }

    result = assert_classification_contract(payload)

    assert result.predicted_category == "banking"


@pytest.mark.parametrize(
    "probabilities, confidence",
    [
        (
            {"banking": 0.90, "debt_collection": 0.10},
            0.90,
        ),
        (
            {
                "banking": 0.90,
                "credit_reporting": 0.20,
                "debt_collection": 0.10,
            },
            0.90,
        ),
        (
            {
                "banking": float("nan"),
                "credit_reporting": 0.06,
                "debt_collection": 0.04,
            },
            0.90,
        ),
        (
            {
                "banking": 0.70,
                "credit_reporting": 0.20,
                "debt_collection": 0.10,
            },
            0.95,
        ),
    ],
)
def test_invalid_probability_distributions(
    probabilities,
    confidence,
):
    payload = {
        "predicted_category": "banking",
        "class_probabilities": probabilities,
        "confidence": confidence,
        "influential_features": [],
    }

    with pytest.raises((AssertionError, ValidationError)):
        assert_classification_contract(payload)


def test_valid_retrieval_output():
    payload = {
        "retrieved_cases": [
            {
                "complaint_id": "SYNTHETIC-HISTORY-001",
                "similarity_score": 0.88,
                "supporting_excerpt": (
                    "A fictional consumer disputed "
                    "an unfamiliar card payment."
                ),
            }
        ]
    }

    result = assert_retrieval_contract(payload)

    assert len(result.retrieved_cases) == 1


def test_empty_retrieval_is_valid():
    result = assert_retrieval_contract(
        {"retrieved_cases": []}
    )

    assert result.retrieved_cases == []


def test_invalid_retrieval_score_rejected():
    payload = {
        "retrieved_cases": [
            {
                "complaint_id": "SYNTHETIC-HISTORY-002",
                "similarity_score": 1.50,
                "supporting_excerpt": "Fictional example.",
            }
        ]
    }

    with pytest.raises(ValidationError):
        assert_retrieval_contract(payload)


def test_duplicate_retrieved_cases_rejected():
    payload = {
        "retrieved_cases": [
            {
                "complaint_id": "SYNTHETIC-HISTORY-003",
                "similarity_score": 0.90,
                "supporting_excerpt": "Example A.",
            },
            {
                "complaint_id": "SYNTHETIC-HISTORY-003",
                "similarity_score": 0.80,
                "supporting_excerpt": "Example B.",
            },
        ]
    }

    with pytest.raises(AssertionError):
        assert_retrieval_contract(payload)
