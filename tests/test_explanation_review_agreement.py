"""Synthetic regression tests for independent reviewer comparison."""

from copy import deepcopy

import pytest

from src.evaluation.explanation_review_agreement import (
    REVIEW_FIELDS,
    compare_independent_assessments,
)


@pytest.fixture
def first():
    return {
        "complaint_id": "FICTIONAL-REVIEW-001",
        "variant": "full_agent",
        "reviewer_id": "SYNTHETIC-REVIEWER-A",
        "review_status": "HUMAN_ASSESSMENT_RECORDED",
        "judgments": {
            "excerpts_present": "YES",
            "offsets_valid": "YES",
            "unsupported_quotations": "NO",
            "factual_consistency": "CONSISTENT",
            "unsupported_material_claims": "NO",
            "contradictions": "NO",
        },
        "reviewer_notes": "Synthetic review A.",
    }


@pytest.fixture
def second(first):
    result = deepcopy(first)
    result["reviewer_id"] = "SYNTHETIC-REVIEWER-B"
    result["reviewer_notes"] = "Synthetic review B."
    return result


def test_perfect_agreement(first, second):
    result = compare_independent_assessments(first, second)

    assert result["agreement_count"] == 6
    assert result["disagreement_count"] == 0
    assert result["total_fields"] == 6
    assert result["requires_adjudication"] is False
    assert result["adjudication_status"] == "NOT_REQUIRED"
    assert set(result["agreements"]) == set(REVIEW_FIELDS)
    assert result["disagreements"] == {}


def test_one_disagreement_requires_adjudication(first, second):
    second["judgments"]["factual_consistency"] = "INCONSISTENT"

    result = compare_independent_assessments(first, second)

    assert result["agreement_count"] == 5
    assert result["disagreement_count"] == 1
    assert result["requires_adjudication"] is True
    assert result["adjudication_status"] == "PENDING"
    assert result["disagreements"]["factual_consistency"] == {
        "first": "CONSISTENT",
        "second": "INCONSISTENT",
    }


def test_multiple_disagreements(first, second):
    second["judgments"]["offsets_valid"] = "NO"
    second["judgments"]["contradictions"] = "YES"
    second["judgments"]["unsupported_quotations"] = "UNCERTAIN"

    result = compare_independent_assessments(first, second)

    assert result["agreement_count"] == 3
    assert result["disagreement_count"] == 3
    assert set(result["disagreements"]) == {
        "offsets_valid",
        "contradictions",
        "unsupported_quotations",
    }


def test_uncertain_agreement_is_not_automatic_approval(first, second):
    first["judgments"]["factual_consistency"] = "UNCERTAIN"
    second["judgments"]["factual_consistency"] = "UNCERTAIN"

    result = compare_independent_assessments(first, second)

    assert result["agreements"]["factual_consistency"] == {
        "first": "UNCERTAIN",
        "second": "UNCERTAIN",
    }
    assert "approved" not in result
    assert result["requires_adjudication"] is False


def test_comparison_does_not_modify_assessments(first, second):
    first_before = deepcopy(first)
    second_before = deepcopy(second)

    compare_independent_assessments(first, second)

    assert first == first_before
    assert second == second_before


def test_result_is_independent_of_input_mutation(first, second):
    result = compare_independent_assessments(first, second)

    first["judgments"]["factual_consistency"] = "INCONSISTENT"
    second["reviewer_id"] = "ALTERED"

    assert result["agreement_count"] == 6
    assert result["reviewer_ids"] == [
        "SYNTHETIC-REVIEWER-A",
        "SYNTHETIC-REVIEWER-B",
    ]


def test_reviewer_order_is_preserved(first, second):
    result = compare_independent_assessments(second, first)

    assert result["reviewer_ids"] == [
        "SYNTHETIC-REVIEWER-B",
        "SYNTHETIC-REVIEWER-A",
    ]


@pytest.mark.parametrize(
    "field",
    ["complaint_id", "variant"],
)
def test_different_review_targets_rejected(first, second, field):
    second[field] = "OTHER-TARGET"

    with pytest.raises(ValueError, match="mismatch"):
        compare_independent_assessments(first, second)


def test_same_reviewer_rejected(first, second):
    second["reviewer_id"] = first["reviewer_id"]

    with pytest.raises(ValueError, match="distinct reviewers"):
        compare_independent_assessments(first, second)


@pytest.mark.parametrize(
    "field",
    ["complaint_id", "variant", "reviewer_id"],
)
def test_blank_identity_rejected(first, second, field):
    first[field] = ""

    with pytest.raises(ValueError, match="Invalid"):
        compare_independent_assessments(first, second)


def test_unrecorded_assessment_rejected(first, second):
    first["review_status"] = "NOT_REVIEWED"

    with pytest.raises(ValueError, match="not been recorded"):
        compare_independent_assessments(first, second)


@pytest.mark.parametrize(
    "value",
    ["SUPPORTED", "APPROVED", "", None],
)
def test_invalid_consistency_rejected(first, second, value):
    second["judgments"]["factual_consistency"] = value

    with pytest.raises(ValueError, match="Invalid judgment"):
        compare_independent_assessments(first, second)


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
def test_invalid_binary_judgment_rejected(first, second, field):
    second["judgments"][field] = "SUPPORTED"

    with pytest.raises(ValueError, match="Invalid judgment"):
        compare_independent_assessments(first, second)


def test_missing_judgment_rejected(first, second):
    del second["judgments"]["contradictions"]

    with pytest.raises(ValueError, match="judgment fields"):
        compare_independent_assessments(first, second)


def test_unexpected_judgment_rejected(first, second):
    second["judgments"]["model_verdict"] = "SUPPORTED"

    with pytest.raises(ValueError, match="judgment fields"):
        compare_independent_assessments(first, second)


def test_automated_verdict_field_rejected(first, second):
    first["semantic_verification"] = {"verdict": "SUPPORTED"}

    with pytest.raises(ValueError, match="expected fields"):
        compare_independent_assessments(first, second)


def test_invalid_assessment_container_rejected(second):
    with pytest.raises(TypeError, match="mapping"):
        compare_independent_assessments([], second)


def test_invalid_judgments_container_rejected(first, second):
    first["judgments"] = []

    with pytest.raises(TypeError, match="mapping"):
        compare_independent_assessments(first, second)


def test_invalid_notes_rejected(first, second):
    second["reviewer_notes"] = None

    with pytest.raises(TypeError, match="notes"):
        compare_independent_assessments(first, second)


def test_comparison_does_not_include_sensitive_notes(first, second):
    first["reviewer_notes"] = "Sensitive fictional note."

    result = compare_independent_assessments(first, second)

    assert "reviewer_notes" not in result
    assert "complaint_text" not in result
    assert "generated_explanation" not in result
