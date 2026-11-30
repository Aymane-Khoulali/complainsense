"""Independent explanation-review comparison.

Compare two reviewer-supplied assessments without altering them,
inferring adjudication outcomes, or using automated model verdicts.

No network calls, model inference, or file operations.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


REVIEW_FIELDS = (
    "excerpts_present",
    "offsets_valid",
    "unsupported_quotations",
    "factual_consistency",
    "unsupported_material_claims",
    "contradictions",
)

YES_NO_UNCERTAIN = frozenset({
    "YES",
    "NO",
    "UNCERTAIN",
})

CONSISTENCY_CHOICES = frozenset({
    "CONSISTENT",
    "INCONSISTENT",
    "UNCERTAIN",
})

ALLOWED_FIELDS = {
    field: (
        CONSISTENCY_CHOICES
        if field == "factual_consistency"
        else YES_NO_UNCERTAIN
    )
    for field in REVIEW_FIELDS
}


def _validate_assessment(
    assessment: Mapping[str, Any],
) -> None:
    """Validate an independently recorded assessment."""

    if not isinstance(assessment, Mapping):
        raise TypeError("Assessment must be a mapping.")

    required = {
        "complaint_id",
        "variant",
        "reviewer_id",
        "review_status",
        "judgments",
        "reviewer_notes",
    }

    if set(assessment) != required:
        raise ValueError(
            "Assessment must contain exactly the expected fields."
        )

    for field in ("complaint_id", "variant", "reviewer_id"):
        value = assessment[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid {field}.")

    if assessment["review_status"] != "HUMAN_ASSESSMENT_RECORDED":
        raise ValueError("Assessment has not been recorded.")

    if not isinstance(assessment["reviewer_notes"], str):
        raise TypeError("Reviewer notes must be text.")

    judgments = assessment["judgments"]

    if not isinstance(judgments, Mapping):
        raise TypeError("Judgments must be a mapping.")

    if set(judgments) != set(REVIEW_FIELDS):
        raise ValueError("Incorrect assessment judgment fields.")

    for field in REVIEW_FIELDS:
        value = judgments[field]

        if not isinstance(value, str):
            raise ValueError(f"Invalid judgment for {field}.")

        if value not in ALLOWED_FIELDS[field]:
            raise ValueError(f"Invalid judgment for {field}.")


def compare_independent_assessments(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two human assessments of the same explanation.

    This identifies field-level agreement only.

    It does not prove the reviews were independently performed,
    calculate statistical inter-rater reliability, or adjudicate
    disagreements.
    """

    _validate_assessment(first)
    _validate_assessment(second)

    if first["complaint_id"] != second["complaint_id"]:
        raise ValueError("Complaint ID mismatch.")

    if first["variant"] != second["variant"]:
        raise ValueError("Architecture variant mismatch.")

    if first["reviewer_id"] == second["reviewer_id"]:
        raise ValueError("Two distinct reviewers are required.")

    agreements = {}
    disagreements = {}

    for field in REVIEW_FIELDS:
        first_value = first["judgments"][field]
        second_value = second["judgments"][field]

        comparison = {
            "first": first_value,
            "second": second_value,
        }

        if first_value == second_value:
            agreements[field] = comparison
        else:
            disagreements[field] = comparison

    return deepcopy({
        "complaint_id": first["complaint_id"],
        "variant": first["variant"],
        "reviewer_ids": [
            first["reviewer_id"],
            second["reviewer_id"],
        ],
        "agreement_count": len(agreements),
        "disagreement_count": len(disagreements),
        "total_fields": len(REVIEW_FIELDS),
        "agreements": agreements,
        "disagreements": disagreements,
        "requires_adjudication": bool(disagreements),
        "adjudication_status": (
            "PENDING"
            if disagreements
            else "NOT_REQUIRED"
        ),
    })
