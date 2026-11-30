"""Synthetic tests for independent human explanation assessments."""

from copy import deepcopy

import pytest

from src.evaluation.human_explanation_assessment import (
    CONSISTENCY,
    JUDGMENTS,
    record_independent_assessment,
)


@pytest.fixture
def packet():
    return {
        "complaint_id": "FICTIONAL-REVIEW-001",
        "variant": "full_agent",
        "complaint_text": (
            "My fictional bank charged an unauthorized fee."
        ),
        "generated_explanation": (
            "The consumer reports an unauthorized bank fee."
        ),
        "supporting_excerpts": [
            {
                "text": "unauthorized fee",
                "start": 29,
                "end": 45,
            }
        ],
    }


@pytest.fixture
def answers():
    return {
        "reviewer_id": "SYNTHETIC-REVIEWER-A",
        "excerpts_present": "YES",
        "offsets_valid": "YES",
        "unsupported_quotations": "NO",
        "factual_consistency": "CONSISTENT",
        "unsupported_material_claims": "NO",
        "contradictions": "NO",
        "reviewer_notes": "Fictional test assessment.",
    }


def test_valid_assessment(packet, answers):
    result = record_independent_assessment(
        packet, **answers
    )

    assert result["complaint_id"] == packet["complaint_id"]
    assert result["variant"] == "full_agent"
    assert result["reviewer_id"] == "SYNTHETIC-REVIEWER-A"
    assert result["review_status"] == (
        "HUMAN_ASSESSMENT_RECORDED"
    )

    assert result["judgments"] == {
        "excerpts_present": "YES",
        "offsets_valid": "YES",
        "unsupported_quotations": "NO",
        "factual_consistency": "CONSISTENT",
        "unsupported_material_claims": "NO",
        "contradictions": "NO",
    }


def test_uncertainty_is_preserved(packet, answers):
    answers.update({
        "excerpts_present": "UNCERTAIN",
        "offsets_valid": "UNCERTAIN",
        "unsupported_quotations": "UNCERTAIN",
        "factual_consistency": "UNCERTAIN",
        "unsupported_material_claims": "UNCERTAIN",
        "contradictions": "UNCERTAIN",
    })

    result = record_independent_assessment(
        packet, **answers
    )

    assert all(
        value == "UNCERTAIN"
        for value in result["judgments"].values()
    )


def test_inconsistent_explanation_is_recordable(
    packet, answers
):
    answers["factual_consistency"] = "INCONSISTENT"
    answers["unsupported_material_claims"] = "YES"
    answers["contradictions"] = "YES"

    result = record_independent_assessment(
        packet, **answers
    )

    assert result["judgments"]["factual_consistency"] == (
        "INCONSISTENT"
    )
    assert result["judgments"]["contradictions"] == "YES"


def test_supported_choice_sets():
    assert JUDGMENTS == {"YES", "NO", "UNCERTAIN"}
    assert CONSISTENCY == {
        "CONSISTENT",
        "INCONSISTENT",
        "UNCERTAIN",
    }


@pytest.mark.parametrize(
    "field",
    [
        "excerpts_present",
        "offsets_valid",
        "unsupported_quotations",
        "unsupported_material_claims",
        "contradictions",
    ],
)
def test_invalid_yes_no_uncertain_choice_rejected(
    packet, answers, field
):
    answers[field] = "SUPPORTED"

    with pytest.raises(ValueError, match="Invalid"):
        record_independent_assessment(
            packet, **answers
        )


@pytest.mark.parametrize(
    "value",
    ["SUPPORTED", "YES", "APPROVED", ""],
)
def test_invalid_consistency_rejected(
    packet, answers, value
):
    answers["factual_consistency"] = value

    with pytest.raises(
        ValueError,
        match="Invalid factual_consistency",
    ):
        record_independent_assessment(
            packet, **answers
        )


@pytest.mark.parametrize(
    "field",
    ["complaint_id", "variant", "complaint_text",
     "generated_explanation"],
)
def test_blank_packet_fields_rejected(
    packet, answers, field
):
    packet[field] = "   "

    with pytest.raises(ValueError):
        record_independent_assessment(
            packet, **answers
        )


def test_missing_packet_field_rejected(
    packet, answers
):
    del packet["generated_explanation"]

    with pytest.raises(ValueError, match="blind review"):
        record_independent_assessment(
            packet, **answers
        )


@pytest.mark.parametrize(
    "field",
    [
        "semantic_verification",
        "final_decision",
        "reference_label",
        "expected_decision",
        "routing_policy_checks",
        "independent_human_review",
    ],
)
def test_forbidden_extra_packet_fields_rejected(
    packet, answers, field
):
    packet[field] = {"verdict": "SUPPORTED"}

    with pytest.raises(ValueError, match="blind review"):
        record_independent_assessment(
            packet, **answers
        )


def test_invalid_packet_container_rejected(answers):
    with pytest.raises(TypeError, match="mapping"):
        record_independent_assessment(
            [], **answers
        )


def test_invalid_excerpts_container_rejected(
    packet, answers
):
    packet["supporting_excerpts"] = "not-a-list"

    with pytest.raises(TypeError, match="list"):
        record_independent_assessment(
            packet, **answers
        )


@pytest.mark.parametrize(
    "reviewer_id",
    ["", "   ", None],
)
def test_invalid_reviewer_id_rejected(
    packet, answers, reviewer_id
):
    answers["reviewer_id"] = reviewer_id

    with pytest.raises(ValueError, match="reviewer_id"):
        record_independent_assessment(
            packet, **answers
        )


def test_invalid_notes_type_rejected(
    packet, answers
):
    answers["reviewer_notes"] = None

    with pytest.raises(TypeError, match="reviewer_notes"):
        record_independent_assessment(
            packet, **answers
        )


def test_empty_notes_are_allowed(packet, answers):
    answers["reviewer_notes"] = ""

    result = record_independent_assessment(
        packet, **answers
    )

    assert result["reviewer_notes"] == ""


def test_no_complaint_text_in_assessment(
    packet, answers
):
    result = record_independent_assessment(
        packet, **answers
    )

    assert "complaint_text" not in result
    assert "generated_explanation" not in result
    assert "supporting_excerpts" not in result
    assert "semantic_verification" not in result


def test_original_inputs_are_not_modified(
    packet, answers
):
    original_packet = deepcopy(packet)
    original_answers = deepcopy(answers)

    record_independent_assessment(
        packet, **answers
    )

    assert packet == original_packet
    assert answers == original_answers


def test_two_reviewers_can_disagree(
    packet, answers
):
    first = record_independent_assessment(
        packet, **answers
    )

    second_answers = {
        **answers,
        "reviewer_id": "SYNTHETIC-REVIEWER-B",
        "factual_consistency": "INCONSISTENT",
        "contradictions": "YES",
    }

    second = record_independent_assessment(
        packet, **second_answers
    )

    assert first["reviewer_id"] != second["reviewer_id"]
    assert first["judgments"] != second["judgments"]
    assert first["complaint_id"] == second["complaint_id"]


def test_no_automatic_verdict_is_inferred(
    packet, answers
):
    answers.update({
        "excerpts_present": "UNCERTAIN",
        "offsets_valid": "UNCERTAIN",
        "unsupported_quotations": "UNCERTAIN",
        "factual_consistency": "UNCERTAIN",
        "unsupported_material_claims": "UNCERTAIN",
        "contradictions": "UNCERTAIN",
    })

    result = record_independent_assessment(
        packet, **answers
    )

    assert "approved" not in result
    assert "model_verdict" not in result
    assert "automatic_routing" not in result
    assert all(
        value == "UNCERTAIN"
        for value in result["judgments"].values()
    )
