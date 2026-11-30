"""Synthetic regression tests for blind explanation review packets."""

from copy import deepcopy

import pytest

from src.evaluation.independent_explanation_review import (
    build_blind_review_packet,
)
from src.pipeline.agent_schemas import ComplaintInput


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="FICTIONAL-REVIEW-001",
        complaint_text=(
            "My fictional bank charged an unauthorized fee."
        ),
    )


@pytest.fixture
def evidence(complaint):
    return {
        "complaint_id": complaint.complaint_id,
        "variant": "full_agent",
        "generated_explanation": (
            "The consumer reports an unauthorized bank fee."
        ),
        "supporting_evidence": [
            {
                "text": "unauthorized fee",
                "start": 29,
                "end": 45,
                "internal_score": 0.99,
            }
        ],
        "semantic_verification": {
            "verdict": "SUPPORTED",
            "rationale": "Gemini approved this explanation.",
            "unsupported_claims": [],
        },
        "span_validation": {
            "status": "VALID",
        },
        "routing_policy_checks": {
            "automatic_routing_enabled": False,
        },
        "final_decision": "HUMAN_REVIEW",
        "expected_decision": "banking",
        "reference_label": "banking",
        "independent_human_review": {
            "status": "NOT_REVIEWED",
            "assessment": None,
        },
    }


def test_packet_contains_required_review_material(
    complaint,
    evidence,
):
    packet = build_blind_review_packet(complaint, evidence)

    assert packet["complaint_id"] == complaint.complaint_id
    assert packet["variant"] == "full_agent"
    assert packet["complaint_text"] == complaint.complaint_text
    assert packet["generated_explanation"] == (
        "The consumer reports an unauthorized bank fee."
    )
    assert packet["supporting_excerpts"] == [
        {
            "text": "unauthorized fee",
            "start": 29,
            "end": 45,
        }
    ]


def test_model_judgments_and_labels_are_hidden(
    complaint,
    evidence,
):
    packet = build_blind_review_packet(complaint, evidence)

    assert set(packet) == {
        "complaint_id",
        "variant",
        "complaint_text",
        "generated_explanation",
        "supporting_excerpts",
    }

    forbidden = {
        "semantic_verification",
        "span_validation",
        "routing_policy_checks",
        "final_decision",
        "expected_decision",
        "reference_label",
        "independent_human_review",
    }

    assert forbidden.isdisjoint(packet.keys())
    assert "internal_score" not in packet["supporting_excerpts"][0]


def test_string_excerpts_are_supported(complaint, evidence):
    evidence["supporting_evidence"] = [
        "unauthorized fee",
    ]

    packet = build_blind_review_packet(complaint, evidence)

    assert packet["supporting_excerpts"] == [
        {"text": "unauthorized fee"}
    ]


def test_missing_excerpts_are_allowed(complaint, evidence):
    evidence["supporting_evidence"] = None

    packet = build_blind_review_packet(complaint, evidence)

    assert packet["supporting_excerpts"] == []


@pytest.mark.parametrize(
    "field",
    ["excerpt", "quote"],
)
def test_alternative_excerpt_keys(
    complaint,
    evidence,
    field,
):
    evidence["supporting_evidence"] = [
        {field: "unauthorized fee"},
    ]

    packet = build_blind_review_packet(complaint, evidence)

    assert packet["supporting_excerpts"] == [
        {"text": "unauthorized fee"}
    ]


def test_mismatched_complaint_id_rejected(
    complaint,
    evidence,
):
    evidence["complaint_id"] = "ANOTHER-COMPLAINT"

    with pytest.raises(ValueError, match="ID mismatch"):
        build_blind_review_packet(complaint, evidence)


@pytest.mark.parametrize(
    "explanation",
    [None, "", "   ", 123],
)
def test_missing_or_invalid_explanation_rejected(
    complaint,
    evidence,
    explanation,
):
    evidence["generated_explanation"] = explanation

    with pytest.raises(ValueError, match="missing explanation"):
        build_blind_review_packet(complaint, evidence)


def test_invalid_complaint_type_rejected(evidence):
    with pytest.raises(TypeError, match="ComplaintInput"):
        build_blind_review_packet(
            "not-a-complaint",
            evidence,
        )


def test_invalid_evidence_container_rejected(complaint):
    with pytest.raises(TypeError, match="mapping"):
        build_blind_review_packet(complaint, [])


def test_invalid_excerpt_container_rejected(
    complaint,
    evidence,
):
    evidence["supporting_evidence"] = "invalid-container"

    with pytest.raises(TypeError, match="sequence"):
        build_blind_review_packet(complaint, evidence)


def test_missing_excerpt_text_rejected(
    complaint,
    evidence,
):
    evidence["supporting_evidence"] = [
        {"start": 0, "end": 10},
    ]

    with pytest.raises(ValueError, match="quotation text"):
        build_blind_review_packet(complaint, evidence)


def test_missing_variant_rejected(complaint, evidence):
    evidence["variant"] = ""

    with pytest.raises(ValueError, match="architecture variant"):
        build_blind_review_packet(complaint, evidence)


def test_packet_is_independent_of_input_mutation(
    complaint,
    evidence,
):
    original_evidence = deepcopy(evidence)

    packet = build_blind_review_packet(complaint, evidence)

    evidence["supporting_evidence"][0]["text"] = (
        "MODIFIED AFTER PACKET CREATION"
    )

    assert packet["supporting_excerpts"][0]["text"] == (
        "unauthorized fee"
    )
    assert packet["generated_explanation"] == (
        original_evidence["generated_explanation"]
    )


def test_original_evidence_remains_unchanged(
    complaint,
    evidence,
):
    before = deepcopy(evidence)

    build_blind_review_packet(complaint, evidence)

    assert evidence == before
