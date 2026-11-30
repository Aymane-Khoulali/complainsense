"""Blind human explanation-review packet preparation.

Separates reviewer-visible evidence from automated model judgments.
No API calls, inference, persistence, or automatic human assessments.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from src.pipeline.agent_schemas import ComplaintInput


def _review_excerpt(item: Any) -> dict[str, Any]:
    """Keep only reviewer-visible quotation text and offsets."""

    if isinstance(item, str):
        return {"text": item}

    if not isinstance(item, Mapping):
        raise TypeError("Unsupported supporting evidence item.")

    text = next(
        (
            item[key]
            for key in ("text", "excerpt", "quote")
            if isinstance(item.get(key), str)
        ),
        None,
    )

    if text is None:
        raise ValueError("Evidence item has no quotation text.")

    excerpt = {"text": text}

    for key in ("start", "end"):
        value = item.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            excerpt[key] = value

    return excerpt


def build_blind_review_packet(
    complaint: ComplaintInput,
    evidence_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a reviewer-facing packet without model verdicts.

    The original complaint is supplied in memory by the caller.
    The returned packet must be handled as sensitive information.
    """

    if not isinstance(complaint, ComplaintInput):
        raise TypeError("Expected ComplaintInput.")

    if not isinstance(evidence_record, Mapping):
        raise TypeError("Expected evidence record mapping.")

    if evidence_record.get("complaint_id") != complaint.complaint_id:
        raise ValueError("Complaint ID mismatch.")

    explanation = evidence_record.get("generated_explanation")

    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError(
            "Cannot independently review a missing explanation."
        )

    raw_excerpts = evidence_record.get("supporting_evidence")

    if raw_excerpts is None:
        raw_excerpts = []

    if not isinstance(raw_excerpts, (list, tuple)):
        raise TypeError("Supporting evidence must be a sequence.")

    variant = evidence_record.get("variant")

    if not isinstance(variant, str) or not variant.strip():
        raise ValueError("Missing architecture variant.")

    packet = {
        "complaint_id": complaint.complaint_id,
        "variant": variant,
        "complaint_text": complaint.complaint_text,
        "generated_explanation": explanation,
        "supporting_excerpts": [
            _review_excerpt(item)
            for item in raw_excerpts
        ],
    }

    return deepcopy(packet)
