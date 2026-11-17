"""Tests for ComplainSense source-span verification."""

import pytest

from src.verification.span_validator import validate_evidence_spans


COMPLAINT = (
    "I noticed an unauthorized withdrawal from my checking account. "
    "My bank refused to reverse the transaction."
)


def test_exact_evidence():
    result = validate_evidence_spans(
        COMPLAINT,
        ["unauthorized withdrawal"],
    )

    assert result.status == "SUPPORTED"
    assert len(result.verified_spans) == 1
    assert result.unsupported_excerpts == []
    assert result.explanation_semantically_verified is False


def test_source_offsets():
    result = validate_evidence_spans(
        COMPLAINT,
        ["checking account"],
    )

    span = result.verified_spans[0]

    assert COMPLAINT[span.start:span.end] == span.excerpt
    assert span.excerpt == "checking account"


def test_whitespace_normalization():
    complaint = (
        "The consumer reported an unauthorized\n"
        "   withdrawal from the account."
    )

    result = validate_evidence_spans(
        complaint,
        ["unauthorized withdrawal"],
    )

    assert result.status == "SUPPORTED"
    assert len(result.verified_spans) == 1
    assert "withdrawal" in result.verified_spans[0].excerpt


def test_fabricated_evidence():
    result = validate_evidence_spans(
        COMPLAINT,
        ["The bank stole one million dollars"],
    )

    assert result.status == "UNSUPPORTED"
    assert len(result.verified_spans) == 0
    assert len(result.unsupported_excerpts) == 1


def test_partially_supported_evidence():
    result = validate_evidence_spans(
        COMPLAINT,
        [
            "checking account",
            "fraudulent mortgage application",
        ],
    )

    assert result.status == "PARTIALLY_SUPPORTED"
    assert len(result.verified_spans) == 1
    assert len(result.unsupported_excerpts) == 1


def test_missing_evidence():
    result = validate_evidence_spans(
        COMPLAINT,
        [],
    )

    assert result.status == "UNSUPPORTED"
    assert result.verified_spans == []


def test_duplicate_evidence():
    result = validate_evidence_spans(
        COMPLAINT,
        [
            "checking account",
            "checking account",
        ],
    )

    assert result.status == "SUPPORTED"
    assert len(result.verified_spans) == 1


def test_blank_complaint_rejected():
    with pytest.raises(
        ValueError,
        match="Original complaint cannot be empty",
    ):
        validate_evidence_spans(
            "   ",
            ["some evidence"],
        )


def test_blank_evidence_unsupported():
    result = validate_evidence_spans(
        COMPLAINT,
        ["   "],
    )

    assert result.status == "UNSUPPORTED"
    assert len(result.unsupported_excerpts) == 1
