"""Synthetic regression tests for explicit human adjudication."""

from copy import deepcopy

import pytest

from src.evaluation.explanation_review_agreement import (
    compare_independent_assessments,
)
from src.evaluation.explanation_review_adjudication import (
    record_explanation_adjudication,
)


@pytest.fixture
def reviews():
    first = {
        "complaint_id": "FICTIONAL-ADJ-001",
        "variant": "full_agent",
        "reviewer_id": "SYNTHETIC-A",
        "review_status": "HUMAN_ASSESSMENT_RECORDED",
        "judgments": {
            "excerpts_present": "YES",
            "offsets_valid": "YES",
            "unsupported_quotations": "NO",
            "factual_consistency": "CONSISTENT",
            "unsupported_material_claims": "NO",
            "contradictions": "NO",
        },
        "reviewer_notes": "Fictional assessment A.",
    }

    second = deepcopy(first)
    second["reviewer_id"] = "SYNTHETIC-B"
    second["reviewer_notes"] = "Fictional assessment B."

    return first, second


@pytest.fixture
def agreement(reviews):
    return compare_independent_assessments(*reviews)


@pytest.fixture
def disagreement(reviews):
    first, second = reviews

    second["judgments"]["factual_consistency"] = "INCONSISTENT"
    second["judgments"]["contradictions"] = "YES"

    return compare_independent_assessments(first, second)


@pytest.fixture
def resolutions():
    return {
        "factual_consistency": "INCONSISTENT",
        "contradictions": "YES",
    }


@pytest.fixture
def rationales():
    return {
        "factual_consistency": (
            "Independent review of the fictional evidence."
        ),
        "contradictions": (
            "The generated claim contradicts the fictional input."
        ),
    }


def adjudicate(comparison, resolutions, rationales):
    return record_explanation_adjudication(
        comparison,
        adjudicator_id="SYNTHETIC-ADJUDICATOR",
        resolutions=resolutions,
        rationales=rationales,
    )


def test_agreement_requires_no_resolution(agreement):
    result = adjudicate(agreement, {}, {})

    assert result["status"] == "NO_DISAGREEMENTS"
    assert result["original_disagreement_count"] == 0
    assert result["resolutions"] == {}
    assert result["final_judgments"]["factual_consistency"] == (
        "CONSISTENT"
    )


def test_disagreements_explicitly_resolved(
    disagreement, resolutions, rationales
):
    result = adjudicate(
        disagreement, resolutions, rationales
    )

    assert result["status"] == "ADJUDICATED"
    assert result["original_disagreement_count"] == 2
    assert result["final_judgments"]["factual_consistency"] == (
        "INCONSISTENT"
    )
    assert result["final_judgments"]["contradictions"] == "YES"
    assert result["final_judgments"]["excerpts_present"] == "YES"

    assert set(result["resolutions"]) == {
        "factual_consistency",
        "contradictions",
    }


def test_uncertain_resolution_is_allowed(
    disagreement, resolutions, rationales
):
    resolutions["factual_consistency"] = "UNCERTAIN"

    result = adjudicate(
        disagreement, resolutions, rationales
    )

    assert result["final_judgments"]["factual_consistency"] == (
        "UNCERTAIN"
    )


def test_agreed_uncertainty_is_preserved(reviews):
    first, second = reviews

    first["judgments"]["offsets_valid"] = "UNCERTAIN"
    second["judgments"]["offsets_valid"] = "UNCERTAIN"

    comparison = compare_independent_assessments(
        first, second
    )

    result = adjudicate(comparison, {}, {})

    assert result["final_judgments"]["offsets_valid"] == (
        "UNCERTAIN"
    )
    assert result["status"] == "NO_DISAGREEMENTS"


def test_adjudicator_can_choose_third_allowed_option(
    disagreement, resolutions, rationales
):
    resolutions["factual_consistency"] = "UNCERTAIN"

    result = adjudicate(
        disagreement, resolutions, rationales
    )

    assert result["resolutions"]["factual_consistency"][
        "adjudicated_judgment"
    ] == "UNCERTAIN"


def test_missing_resolution_rejected(
    disagreement, resolutions, rationales
):
    del resolutions["contradictions"]

    with pytest.raises(ValueError, match="one resolution"):
        adjudicate(disagreement, resolutions, rationales)


def test_extra_resolution_rejected(
    disagreement, resolutions, rationales
):
    resolutions["offsets_valid"] = "YES"

    with pytest.raises(ValueError, match="one resolution"):
        adjudicate(disagreement, resolutions, rationales)


def test_missing_rationale_rejected(
    disagreement, resolutions, rationales
):
    del rationales["contradictions"]

    with pytest.raises(ValueError, match="one rationale"):
        adjudicate(disagreement, resolutions, rationales)


def test_blank_rationale_rejected(
    disagreement, resolutions, rationales
):
    rationales["contradictions"] = "   "

    with pytest.raises(ValueError, match="rationale"):
        adjudicate(disagreement, resolutions, rationales)


def test_invalid_resolution_rejected(
    disagreement, resolutions, rationales
):
    resolutions["factual_consistency"] = "SUPPORTED"

    with pytest.raises(ValueError, match="Invalid resolution"):
        adjudicate(disagreement, resolutions, rationales)


def test_invalid_adjudicator_rejected(agreement):
    with pytest.raises(ValueError, match="adjudicator_id"):
        record_explanation_adjudication(
            agreement,
            adjudicator_id="",
            resolutions={},
            rationales={},
        )


def test_comparison_not_modified(
    disagreement, resolutions, rationales
):
    before = deepcopy(disagreement)

    adjudicate(disagreement, resolutions, rationales)

    assert disagreement == before


def test_original_reviews_not_modified(
    reviews, resolutions, rationales
):
    first, second = reviews

    second["judgments"]["factual_consistency"] = "INCONSISTENT"
    second["judgments"]["contradictions"] = "YES"

    first_before = deepcopy(first)
    second_before = deepcopy(second)

    comparison = compare_independent_assessments(
        first, second
    )

    adjudicate(comparison, resolutions, rationales)

    assert first == first_before
    assert second == second_before


def test_result_is_independent_of_source_mutation(
    disagreement, resolutions, rationales
):
    result = adjudicate(
        disagreement, resolutions, rationales
    )

    resolutions["factual_consistency"] = "UNCERTAIN"
    rationales["contradictions"] = "CHANGED"
    disagreement["reviewer_ids"][0] = "CHANGED"

    assert result["final_judgments"]["factual_consistency"] == (
        "INCONSISTENT"
    )
    assert result["reviewer_ids"][0] == "SYNTHETIC-A"
    assert result["resolutions"]["contradictions"][
        "rationale"
    ] != "CHANGED"


@pytest.mark.parametrize(
    "field",
    [
        "agreement_count",
        "disagreement_count",
        "total_fields",
    ],
)
def test_inconsistent_counts_rejected(
    disagreement, resolutions, rationales, field
):
    disagreement[field] += 1

    with pytest.raises(ValueError, match="counts"):
        adjudicate(disagreement, resolutions, rationales)


def test_forged_agreement_rejected(agreement):
    agreement["agreements"]["offsets_valid"]["second"] = "NO"

    with pytest.raises(
        ValueError,
        match="Agreement contains disagreement",
    ):
        adjudicate(agreement, {}, {})


def test_forged_disagreement_rejected(
    disagreement, resolutions, rationales
):
    disagreement["disagreements"]["contradictions"][
        "second"
    ] = "NO"

    with pytest.raises(
        ValueError,
        match="Disagreement contains agreement",
    ):
        adjudicate(disagreement, resolutions, rationales)


def test_inconsistent_adjudication_status_rejected(
    disagreement, resolutions, rationales
):
    disagreement["adjudication_status"] = "NOT_REQUIRED"

    with pytest.raises(
        ValueError,
        match="adjudication status",
    ):
        adjudicate(disagreement, resolutions, rationales)


def test_invalid_comparison_container_rejected():
    with pytest.raises(TypeError, match="mapping"):
        adjudicate([], {}, {})


def test_invalid_resolutions_container_rejected(agreement):
    with pytest.raises(TypeError, match="Resolutions"):
        adjudicate(agreement, [], {})


def test_invalid_rationales_container_rejected(agreement):
    with pytest.raises(TypeError, match="Rationales"):
        adjudicate(agreement, {}, [])


def test_no_automated_or_sensitive_data_in_result(
    disagreement, resolutions, rationales
):
    result = adjudicate(
        disagreement, resolutions, rationales
    )

    forbidden = {
        "semantic_verification",
        "generated_explanation",
        "complaint_text",
        "reference_label",
        "model_verdict",
        "automatic_approval",
    }

    assert forbidden.isdisjoint(result.keys())
    assert set(result["final_judgments"]) == {
        "excerpts_present",
        "offsets_valid",
        "unsupported_quotations",
        "factual_consistency",
        "unsupported_material_claims",
        "contradictions",
    }
