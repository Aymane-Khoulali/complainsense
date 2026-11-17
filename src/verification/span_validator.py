"""Source-span validation for ComplainSense explanations.

Checks whether evidence excerpts are traceable to the
original consumer complaint.

Source-span validation alone does not establish the
semantic correctness of a generated explanation.
"""

import re

from pydantic import BaseModel, ConfigDict, Field


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excerpt: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class SpanValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    verified_spans: list[EvidenceSpan]
    unsupported_excerpts: list[str]
    explanation_semantically_verified: bool = False


def _normalize_with_positions(
    text: str,
) -> tuple[str, list[int]]:
    """Normalize whitespace while retaining source positions."""

    result = []
    positions = []

    for match in re.finditer(r"\S+", text):
        if result:
            result.append(" ")
            positions.append(match.start())

        for offset, character in enumerate(match.group()):
            result.append(character)
            positions.append(match.start() + offset)

    return "".join(result), positions


def validate_evidence_spans(
    original_complaint: str,
    cited_evidence: list[str],
) -> SpanValidationResult:
    """Validate citations against the original complaint text."""

    if not original_complaint.strip():
        raise ValueError("Original complaint cannot be empty.")

    normalized_source, positions = _normalize_with_positions(
        original_complaint
    )

    verified = []
    unsupported = []
    seen = set()

    for excerpt in cited_evidence:
        if not isinstance(excerpt, str):
            raise ValueError("Evidence excerpts must be strings.")

        normalized_excerpt, _ = _normalize_with_positions(
            excerpt
        )

        if not normalized_excerpt:
            unsupported.append(excerpt)
            continue

        if normalized_excerpt in seen:
            continue

        seen.add(normalized_excerpt)

        match = re.search(
            re.escape(normalized_excerpt),
            normalized_source,
        )

        if match is None:
            unsupported.append(excerpt)
            continue

        start = positions[match.start()]
        end = positions[match.end() - 1] + 1

        verified.append(
            EvidenceSpan(
                excerpt=original_complaint[start:end],
                start=start,
                end=end,
            )
        )

    if not verified:
        status = "UNSUPPORTED"
    elif unsupported:
        status = "PARTIALLY_SUPPORTED"
    else:
        status = "SUPPORTED"

    return SpanValidationResult(
        status=status,
        verified_spans=verified,
        unsupported_excerpts=unsupported,
        explanation_semantically_verified=False,
    )
