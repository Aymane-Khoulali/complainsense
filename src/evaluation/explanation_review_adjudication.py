"""Explicit human adjudication of explanation-review disagreements.

Requires a human decision and rationale for every disagreement.

Does not:
- choose between reviewers automatically;
- change the original independent assessments;
- infer correctness from Gemini;
- access complaint narratives or reference annotations;
- perform model inference or file operations.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from src.evaluation.explanation_review_agreement import (
    ALLOWED_FIELDS,
    REVIEW_FIELDS,
)


def _nonblank(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text.")
    return value


def record_explanation_adjudication(
    comparison: Mapping[str, Any],
    *,
    adjudicator_id: str,
    resolutions: Mapping[str, str],
    rationales: Mapping[str, str],
) -> dict[str, Any]:
    """Record explicitly supplied resolutions of all disagreements.

    Review agreements remain as originally recorded, including
    agreements on UNCERTAIN. Disagreements require a human-entered
    resolution and a nonempty rationale.

    The caller is responsible for ensuring that an actual human
    adjudication took place.
    """

    if not isinstance(comparison, Mapping):
        raise TypeError("Comparison must be a mapping.")

    required = {
        "complaint_id",
        "variant",
        "reviewer_ids",
        "agreement_count",
        "disagreement_count",
        "total_fields",
        "agreements",
        "disagreements",
        "requires_adjudication",
        "adjudication_status",
    }

    if set(comparison) != required:
        raise ValueError("Invalid comparison structure.")

    complaint_id = _nonblank(
        "complaint_id",
        comparison["complaint_id"],
    )
    variant = _nonblank(
        "variant",
        comparison["variant"],
    )
    adjudicator_id = _nonblank(
        "adjudicator_id",
        adjudicator_id,
    )

    reviewer_ids = comparison["reviewer_ids"]

    if (
        not isinstance(reviewer_ids, list)
        or len(reviewer_ids) != 2
        or not all(
            isinstance(item, str) and item.strip()
            for item in reviewer_ids
        )
        or reviewer_ids[0] == reviewer_ids[1]
    ):
        raise ValueError("Expected two distinct reviewer IDs.")

    agreements = comparison["agreements"]
    disagreements = comparison["disagreements"]

    if not isinstance(agreements, Mapping):
        raise TypeError("Agreements must be a mapping.")

    if not isinstance(disagreements, Mapping):
        raise TypeError("Disagreements must be a mapping.")

    if (
        set(agreements) & set(disagreements)
        or set(agreements) | set(disagreements)
        != set(REVIEW_FIELDS)
    ):
        raise ValueError("Invalid comparison field coverage.")

    for field, entries in (
        ("agreements", agreements),
        ("disagreements", disagreements),
    ):
        for name, pair in entries.items():
            if (
                not isinstance(pair, Mapping)
                or set(pair) != {"first", "second"}
            ):
                raise ValueError(f"Invalid {field} entry: {name}")

            first = pair["first"]
            second = pair["second"]

            if (
                first not in ALLOWED_FIELDS[name]
                or second not in ALLOWED_FIELDS[name]
            ):
                raise ValueError(f"Invalid judgment: {name}")

            if field == "agreements" and first != second:
                raise ValueError("Agreement contains disagreement.")

            if field == "disagreements" and first == second:
                raise ValueError("Disagreement contains agreement.")

    if (
        type(comparison["agreement_count"]) is not int
        or type(comparison["disagreement_count"]) is not int
        or type(comparison["total_fields"]) is not int
        or comparison["agreement_count"] != len(agreements)
        or comparison["disagreement_count"] != len(disagreements)
        or comparison["total_fields"] != len(REVIEW_FIELDS)
    ):
        raise ValueError("Inconsistent comparison counts.")

    expected_pending = bool(disagreements)

    if (
        comparison["requires_adjudication"] is not expected_pending
        or comparison["adjudication_status"]
        != ("PENDING" if expected_pending else "NOT_REQUIRED")
    ):
        raise ValueError("Inconsistent adjudication status.")

    if not isinstance(resolutions, Mapping):
        raise TypeError("Resolutions must be a mapping.")

    if not isinstance(rationales, Mapping):
        raise TypeError("Rationales must be a mapping.")

    if set(resolutions) != set(disagreements):
        raise ValueError(
            "Exactly one resolution per disagreement is required."
        )

    if set(rationales) != set(disagreements):
        raise ValueError(
            "Exactly one rationale per disagreement is required."
        )

    resolved = {}

    for field in REVIEW_FIELDS:
        if field not in disagreements:
            continue

        decision = resolutions[field]

        if (
            not isinstance(decision, str)
            or decision not in ALLOWED_FIELDS[field]
        ):
            raise ValueError(f"Invalid resolution for {field}.")

        rationale = _nonblank(
            f"rationale for {field}",
            rationales[field],
        )

        resolved[field] = {
            "first_reviewer_judgment": (
                disagreements[field]["first"]
            ),
            "second_reviewer_judgment": (
                disagreements[field]["second"]
            ),
            "adjudicated_judgment": decision,
            "rationale": rationale,
        }

    final_judgments = {}

    for field in REVIEW_FIELDS:
        if field in resolved:
            final_judgments[field] = (
                resolved[field]["adjudicated_judgment"]
            )
        else:
            final_judgments[field] = agreements[field]["first"]

    return deepcopy({
        "complaint_id": complaint_id,
        "variant": variant,
        "reviewer_ids": reviewer_ids,
        "adjudicator_id": adjudicator_id,
        "status": (
            "ADJUDICATED"
            if disagreements
            else "NO_DISAGREEMENTS"
        ),
        "original_disagreement_count": len(disagreements),
        "resolutions": resolved,
        "final_judgments": final_judgments,
    })
