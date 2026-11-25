"""Tests for ComplainSense evidence-grounded explanation generation.

Gemini responses are mocked. No API calls are made.
"""

from unittest.mock import MagicMock

import pytest

from src.llm.explanation_generator import (
    ExplanationGenerator,
    GeminiExplanationResponse,
)
from src.pipeline.agent_schemas import ComplaintInput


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


@pytest.fixture
def fake_client():
    return MagicMock()


def test_valid_explanation_and_evidence(complaint, fake_client):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized withdrawal "
                "from a checking account."
            ),
            supporting_evidence=[
                "unauthorized withdrawal",
                "checking account",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    assert result.complaint_id == "MOCK-BANK-001"
    assert result.recommended_category == "banking"
    assert result.evidence_spans_valid is True
    assert result.span_validation.status == "SUPPORTED"
    assert len(result.supporting_evidence) == 2
    assert result.explanation_semantically_verified is False


def test_fabricated_evidence_is_rejected(complaint, fake_client):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation="The bank stole one million dollars.",
            supporting_evidence=[
                "The bank stole one million dollars",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    assert result.evidence_spans_valid is False
    assert result.span_validation.status == "UNSUPPORTED"
    assert result.supporting_evidence == []
    assert len(result.span_validation.unsupported_excerpts) == 1


def test_partial_evidence_is_not_fully_valid(complaint, fake_client):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer disputes an unauthorized withdrawal."
            ),
            supporting_evidence=[
                "unauthorized withdrawal",
                "fraudulent mortgage",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    assert result.evidence_spans_valid is False
    assert result.span_validation.status == "PARTIALLY_SUPPORTED"
    assert len(result.supporting_evidence) == 1
    assert len(result.span_validation.unsupported_excerpts) == 1


def test_whitespace_normalization(complaint, fake_client):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports a disputed checking "
                "account withdrawal."
            ),
            supporting_evidence=[
                "unauthorized   withdrawal",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    assert result.evidence_spans_valid is True
    assert result.supporting_evidence == [
        "unauthorized withdrawal"
    ]


def test_contradictory_explanation_is_not_semantically_verified(
    complaint,
    fake_client,
):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer confirms the withdrawal was authorized."
            ),
            supporting_evidence=[
                "unauthorized withdrawal",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    assert result.evidence_spans_valid is True
    assert result.explanation_semantically_verified is False


def test_source_offsets_are_preserved(complaint, fake_client):
    fake_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer disputes a checking-account transaction."
            ),
            supporting_evidence=[
                "checking account",
            ],
        )
    )

    result = ExplanationGenerator(fake_client).generate(
        complaint,
        "banking",
    )

    span = result.span_validation.verified_spans[0]

    assert (
        complaint.complaint_text[span.start:span.end]
        == span.excerpt
    )


def test_gemini_failure_propagates(complaint, fake_client):
    fake_client.generate_structured.side_effect = RuntimeError(
        "Simulated Gemini failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated Gemini failure",
    ):
        ExplanationGenerator(fake_client).generate(
            complaint,
            "banking",
        )


def test_empty_evidence_rejected_by_schema():
    with pytest.raises(
        ValueError,
        match="supporting_evidence",
    ):
        GeminiExplanationResponse(
            explanation="A sufficiently long explanation.",
            supporting_evidence=[],
        )
