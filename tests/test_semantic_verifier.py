"""Unit tests for ComplainSense semantic evidence verification.

All Gemini responses are mocked; no live API requests.
"""

from unittest.mock import MagicMock

import pytest

from src.llm.explanation_generator import (
    ExplanationGenerator,
    GeminiExplanationResponse,
)
from src.pipeline.agent_schemas import ComplaintInput
from src.verification.semantic_verifier import (
    GeminiSemanticAssessment,
    SemanticVerifier,
)


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal "
            "from my checking account. "
            "My bank refused to reverse the transaction."
        ),
    )


def make_explanation(
    complaint,
    explanation_text=(
        "The consumer reports an unauthorized "
        "checking-account withdrawal."
    ),
    evidence=None,
):
    if evidence is None:
        evidence = ["unauthorized withdrawal"]

    client = MagicMock()
    client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=explanation_text,
            supporting_evidence=evidence,
        )
    )

    return ExplanationGenerator(client).generate(
        complaint,
        "banking",
    )


def make_verifier(verdict, unsupported_claims=None):
    client = MagicMock()
    client.generate_structured.return_value = (
        GeminiSemanticAssessment(
            verdict=verdict,
            rationale="Mock semantic assessment.",
            unsupported_claims=unsupported_claims or [],
        )
    )
    return SemanticVerifier(client), client


def test_supported_explanation(complaint):
    explanation = make_explanation(complaint)
    verifier, client = make_verifier("SUPPORTED")

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "SUPPORTED"
    assert result.source_spans_valid is True
    assert result.assessed_by_gemini is True
    assert result.explanation_semantically_verified is False
    client.generate_structured.assert_called_once()


def test_contradictory_explanation(complaint):
    explanation = make_explanation(
        complaint,
        explanation_text=(
            "The consumer confirms the withdrawal "
            "was authorized."
        ),
    )
    verifier, _ = make_verifier(
        "CONTRADICTED",
        ["The withdrawal was authorized."],
    )

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "CONTRADICTED"
    assert len(result.unsupported_claims) == 1
    assert result.explanation_semantically_verified is False


def test_insufficient_evidence(complaint):
    explanation = make_explanation(
        complaint,
        explanation_text=(
            "The bank reimbursed the consumer "
            "for the disputed withdrawal."
        ),
    )
    verifier, _ = make_verifier(
        "INSUFFICIENT",
        ["The bank reimbursed the consumer."],
    )

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "INSUFFICIENT"
    assert result.assessed_by_gemini is True


def test_inconsistent_supported_verdict_downgraded(complaint):
    explanation = make_explanation(complaint)
    verifier, _ = make_verifier(
        "SUPPORTED",
        ["An unsupported material claim."],
    )

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "INSUFFICIENT"


def test_fabricated_source_evidence_blocks_gemini(complaint):
    explanation = make_explanation(
        complaint,
        evidence=["The bank stole one million dollars."],
    )
    verifier, client = make_verifier("SUPPORTED")

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "NOT_EVALUATED"
    assert result.source_spans_valid is False
    assert result.assessed_by_gemini is False
    client.generate_structured.assert_not_called()


def test_partial_source_evidence_blocks_gemini(complaint):
    explanation = make_explanation(
        complaint,
        evidence=[
            "unauthorized withdrawal",
            "The bank admitted wrongdoing",
        ],
    )
    verifier, client = make_verifier("SUPPORTED")

    result = verifier.verify(complaint, explanation)

    assert result.verdict == "NOT_EVALUATED"
    assert result.source_spans_valid is False
    client.generate_structured.assert_not_called()


def test_mismatched_complaint_id_rejected(complaint):
    explanation = make_explanation(complaint)
    different_complaint = ComplaintInput(
        complaint_id="MOCK-OTHER-001",
        complaint_text=complaint.complaint_text,
    )
    verifier, client = make_verifier("SUPPORTED")

    with pytest.raises(ValueError, match="Complaint ID"):
        verifier.verify(different_complaint, explanation)

    client.generate_structured.assert_not_called()


def test_gemini_failure_propagates(complaint):
    explanation = make_explanation(complaint)
    verifier, client = make_verifier("SUPPORTED")
    client.generate_structured.side_effect = RuntimeError(
        "Simulated semantic verification failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated semantic verification failure",
    ):
        verifier.verify(complaint, explanation)


def test_semantic_assessment_requires_rationale():
    with pytest.raises(ValueError, match="rationale"):
        GeminiSemanticAssessment(
            verdict="SUPPORTED",
            rationale="",
            unsupported_claims=[],
        )
