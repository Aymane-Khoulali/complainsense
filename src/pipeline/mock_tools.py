"""Deterministic mock tools for ComplainSense agent development.

All examples are fictional. These mocks must not be used
as real classification or retrieval results in evaluation.
"""

from src.pipeline.agent_schemas import (
    ClassificationResult,
    RetrievalResult,
    RetrievedCase,
    VerificationResult,
)


MOCK_COMPLAINTS = {
    "MOCK-BANK-001": (
        "I noticed an unauthorized withdrawal from my checking "
        "account, and my bank refused to reverse it."
    ),
    "MOCK-DEBT-001": (
        "A debt collector keeps calling me about a debt "
        "I do not recognize."
    ),
    "MOCK-CREDIT-001": (
        "My credit report incorrectly shows a late payment "
        "even though I paid on time."
    ),
}


def classify_complaint(
    complaint_id: str,
    complaint_text: str,
) -> ClassificationResult:
    """Return predefined classifier outputs for fictional test cases."""

    if complaint_id == "MOCK-BANK-001":
        probabilities = {
            "banking": 0.90,
            "debt_collection": 0.06,
            "credit_reporting": 0.04,
        }

    elif complaint_id == "MOCK-DEBT-001":
        probabilities = {
            "banking": 0.05,
            "debt_collection": 0.91,
            "credit_reporting": 0.04,
        }

    elif complaint_id == "MOCK-CREDIT-001":
        probabilities = {
            "banking": 0.04,
            "debt_collection": 0.06,
            "credit_reporting": 0.90,
        }

    else:
        probabilities = {
            "banking": 0.34,
            "debt_collection": 0.33,
            "credit_reporting": 0.33,
        }

    predicted_category = max(
        probabilities,
        key=probabilities.get,
    )

    return ClassificationResult(
        predicted_category=predicted_category,
        class_probabilities=probabilities,
        confidence=probabilities[predicted_category],
        influential_features=[],
    )


def retrieve_similar_cases(
    complaint_text: str,
    top_k: int = 3,
) -> RetrievalResult:
    """Return fictional reference cases for integration tests."""

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    cases = [
        RetrievedCase(
            complaint_id="MOCK-REFERENCE-001",
            similarity_score=0.87,
            supporting_excerpt=(
                "The bank refused to reverse an unauthorized "
                "checking account transaction."
            ),
        ),
        RetrievedCase(
            complaint_id="MOCK-REFERENCE-002",
            similarity_score=0.81,
            supporting_excerpt=(
                "The consumer disputed an account withdrawal."
            ),
        ),
        RetrievedCase(
            complaint_id="MOCK-REFERENCE-003",
            similarity_score=0.75,
            supporting_excerpt=(
                "The consumer requested a review of a bank dispute."
            ),
        ),
    ]

    return RetrievalResult(
        retrieved_cases=cases[:top_k]
    )


def verify_evidence(
    original_complaint: str,
    generated_explanation: str,
    cited_evidence: list[str],
) -> VerificationResult:
    """Check whether citations occur in the original complaint.

    This is a preliminary exact-span check, not a semantic
    verification of every claim in the explanation.
    """

    supported = []
    unsupported = []

    for excerpt in cited_evidence:
        if excerpt.strip() and excerpt in original_complaint:
            supported.append(excerpt)
        else:
            unsupported.append(excerpt)

    if not cited_evidence:
        status = "UNSUPPORTED"

    elif unsupported and supported:
        status = "PARTIALLY_SUPPORTED"

    elif unsupported:
        status = "UNSUPPORTED"

    else:
        status = "SUPPORTED"

    return VerificationResult(
        verification_status=status,
        supported_claims=supported,
        unsupported_claims=unsupported,
    )
