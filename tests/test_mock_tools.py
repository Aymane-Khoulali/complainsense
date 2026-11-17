"""Tests for ComplainSense mock agent tools.

All tests use fictional inputs.
No Gemini API requests or trained models are required.
"""

import pytest

from src.pipeline.mock_tools import (
    MOCK_COMPLAINTS,
    classify_complaint,
    retrieve_similar_cases,
    verify_evidence,
)


def test_banking_classification():
    result = classify_complaint(
        "MOCK-BANK-001",
        MOCK_COMPLAINTS["MOCK-BANK-001"],
    )

    assert result.predicted_category == "banking"
    assert result.confidence == pytest.approx(0.90)
    assert sum(result.class_probabilities.values()) == pytest.approx(1.0)


def test_debt_collection_classification():
    result = classify_complaint(
        "MOCK-DEBT-001",
        MOCK_COMPLAINTS["MOCK-DEBT-001"],
    )

    assert result.predicted_category == "debt_collection"
    assert result.confidence == pytest.approx(0.91)


def test_credit_reporting_classification():
    result = classify_complaint(
        "MOCK-CREDIT-001",
        MOCK_COMPLAINTS["MOCK-CREDIT-001"],
    )

    assert result.predicted_category == "credit_reporting"
    assert result.confidence == pytest.approx(0.90)


def test_unknown_complaint_has_low_confidence():
    result = classify_complaint(
        "MOCK-UNKNOWN-001",
        "This fictional complaint does not fit a known category.",
    )

    assert result.confidence < 0.50
    assert sum(result.class_probabilities.values()) == pytest.approx(1.0)


def test_retrieval_returns_requested_number():
    result = retrieve_similar_cases(
        complaint_text=MOCK_COMPLAINTS["MOCK-BANK-001"],
        top_k=2,
    )

    assert len(result.retrieved_cases) == 2

    for case in result.retrieved_cases:
        assert case.complaint_id.startswith("MOCK-REFERENCE-")
        assert 0 <= case.similarity_score <= 1
        assert case.supporting_excerpt


def test_retrieval_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        retrieve_similar_cases(
            complaint_text="Test complaint",
            top_k=0,
        )


def test_valid_evidence():
    complaint = (
        "I noticed an unauthorized withdrawal "
        "from my checking account."
    )

    result = verify_evidence(
        original_complaint=complaint,
        generated_explanation=(
            "The consumer reports an unauthorized withdrawal."
        ),
        cited_evidence=[
            "unauthorized withdrawal",
            "checking account",
        ],
    )

    assert result.verification_status == "SUPPORTED"
    assert len(result.supported_claims) == 2
    assert len(result.unsupported_claims) == 0


def test_fabricated_evidence():
    complaint = (
        "A debt collector keeps calling me."
    )

    result = verify_evidence(
        original_complaint=complaint,
        generated_explanation=(
            "The consumer reports an unauthorized bank transfer."
        ),
        cited_evidence=[
            "unauthorized bank transfer",
        ],
    )

    assert result.verification_status == "UNSUPPORTED"
    assert len(result.unsupported_claims) == 1


def test_partial_and_missing_evidence():
    complaint = (
        "My credit report incorrectly shows a late payment."
    )

    partial = verify_evidence(
        original_complaint=complaint,
        generated_explanation="The credit record is disputed.",
        cited_evidence=[
            "credit report",
            "fraudulent wire transfer",
        ],
    )

    assert partial.verification_status == "PARTIALLY_SUPPORTED"
    assert len(partial.supported_claims) == 1
    assert len(partial.unsupported_claims) == 1

    missing = verify_evidence(
        original_complaint=complaint,
        generated_explanation="The credit record is disputed.",
        cited_evidence=[],
    )

    assert missing.verification_status == "UNSUPPORTED"
    assert missing.supported_claims == []
