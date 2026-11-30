"""Structured independent assessment of generated explanations.

Human judgments must be supplied explicitly by a reviewer.

This module does not:
- call Gemini or another model;
- infer review outcomes from automated verdicts;
- compare reviewers;
- read or write files;
- access evaluation reference labels.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


JUDGMENTS = frozenset({
    "YES",
    "NO",
    "UNCERTAIN",
})

CONSISTENCY = frozenset({
    "CONSISTENT",
    "INCONSISTENT",
    "UNCERTAIN",
})

REQUIRED_PACKET_FIELDS = frozenset({
    "complaint_id",
    "variant",
    "complaint_text",
    "generated_explanation",
    "supporting_excerpts",
})


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text.")
    return value


def _require_choice(
    name: str,
    value: Any,
    allowed: frozenset[str],
) -> str:
    if value not in allowed:
        raise ValueError(
            f"Invalid {name}: expected one of {sorted(allowed)}."
        )
    return value


def record_independent_assessment(
    packet: Mapping[str, Any],
    *,
    reviewer_id: str,
    excerpts_present: str,
    offsets_valid: str,
    unsupported_quotations: str,
    factual_consistency: str,
    unsupported_material_claims: str,
    contradictions: str,
    reviewer_notes: str,
) -> dict[str, Any]:
    """Record reviewer-supplied judgments for one blind packet.

    An assessment is a record of human input, not proof that
    independent review actually occurred. Reviewer identity and
    blinding must be managed by the surrounding review process.
    """

    if not isinstance(packet, Mapping):
        raise TypeError("Expected a blind review packet mapping.")

    if set(packet) != REQUIRED_PACKET_FIELDS:
        raise ValueError(
            "Packet must contain exactly the blind review fields."
        )

    complaint_id = _require_text(
        "complaint_id",
        packet["complaint_id"],
    )

    variant = _require_text(
        "variant",
        packet["variant"],
    )

    _require_text(
        "complaint_text",
        packet["complaint_text"],
    )

    _require_text(
        "generated_explanation",
        packet["generated_explanation"],
    )

    if not isinstance(packet["supporting_excerpts"], list):
        raise TypeError("supporting_excerpts must be a list.")

    reviewer_id = _require_text("reviewer_id", reviewer_id)

    if not isinstance(reviewer_notes, str):
        raise TypeError("reviewer_notes must be text.")

    decisions = {
        "excerpts_present": _require_choice(
            "excerpts_present",
            excerpts_present,
            JUDGMENTS,
        ),
        "offsets_valid": _require_choice(
            "offsets_valid",
            offsets_valid,
            JUDGMENTS,
        ),
        "unsupported_quotations": _require_choice(
            "unsupported_quotations",
            unsupported_quotations,
            JUDGMENTS,
        ),
        "factual_consistency": _require_choice(
            "factual_consistency",
            factual_consistency,
            CONSISTENCY,
        ),
        "unsupported_material_claims": _require_choice(
            "unsupported_material_claims",
            unsupported_material_claims,
            JUDGMENTS,
        ),
        "contradictions": _require_choice(
            "contradictions",
            contradictions,
            JUDGMENTS,
        ),
    }

    return deepcopy({
        "complaint_id": complaint_id,
        "variant": variant,
        "reviewer_id": reviewer_id,
        "review_status": "HUMAN_ASSESSMENT_RECORDED",
        "judgments": decisions,
        "reviewer_notes": reviewer_notes,
    })
