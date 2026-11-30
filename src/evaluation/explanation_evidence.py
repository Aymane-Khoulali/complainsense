"""Opt-in explanation evidence capture for ComplainSense evaluations.

Capture model outputs separately from human reference annotations.
No inference, API requests, automatic file writes, or human judgments.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from src.pipeline.agent_schemas import ComplaintInput


SUPPORTED_VARIANTS = frozenset({
    "gemini_only",
    "non_agent_baseline",
    "full_agent",
    "no_retrieval",
})


def _plain(value: Any) -> Any:
    """Convert existing Pydantic output fields to JSON-compatible data."""
    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if isinstance(value, tuple):
        return [_plain(item) for item in value]

    if isinstance(value, list):
        return [_plain(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): _plain(item)
            for key, item in value.items()
        }

    if isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError(
        "Unsupported evidence field type: "
        f"{type(value).__name__}"
    )


class ExplanationEvidenceRecorder:
    """Capture existing processor outputs without changing their behavior."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._seen: set[tuple[str, str]] = set()

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        """Return snapshot copies of captured records."""
        return tuple(_plain(item) for item in self._records)

    def capture(
        self,
        variant: str,
        complaint: ComplaintInput,
        result: Any,
    ) -> None:
        """Capture one finished processor result for later human review."""

        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant}")

        if not isinstance(complaint, ComplaintInput):
            raise TypeError("Expected ComplaintInput.")

        key = (variant, complaint.complaint_id)

        if key in self._seen:
            raise ValueError(
                "Duplicate evidence capture for "
                f"{variant}/{complaint.complaint_id}"
            )

        result_id = getattr(result, "complaint_id", None)

        # Some baseline results may not expose the complaint ID.
        if result_id is not None and result_id != complaint.complaint_id:
            raise ValueError("Processor result complaint ID mismatch.")

        pipeline = getattr(result, "pipeline_result", None)

        if pipeline is None and variant == "non_agent_baseline":
            pipeline = result

        explanation = (
            getattr(pipeline, "explanation", None)
            if pipeline is not None
            else None
        )

        verification = (
            getattr(pipeline, "verification", None)
            if pipeline is not None
            else None
        )

        routing = (
            getattr(pipeline, "routing", None)
            if pipeline is not None
            else None
        )

        record = {
            "variant": variant,
            "complaint_id": complaint.complaint_id,
            "final_decision": getattr(
                result,
                "final_decision",
                None,
            ),
            "recommended_category": getattr(
                pipeline if pipeline is not None else result,
                "recommended_category",
                None,
            ),
            "pipeline_stage": (
                getattr(pipeline, "stage", None)
                if pipeline is not None
                else None
            ),
            "generated_explanation": (
                explanation.generated_explanation
                if explanation is not None
                else None
            ),
            "supporting_evidence": (
                _plain(explanation.supporting_evidence)
                if explanation is not None
                else None
            ),
            "span_validation": (
                _plain(explanation.span_validation)
                if explanation is not None
                else None
            ),
            "evidence_spans_valid": (
                explanation.evidence_spans_valid
                if explanation is not None
                else None
            ),
            "semantic_verification": (
                {
                    "verdict": verification.verdict,
                    "rationale": verification.rationale,
                    "unsupported_claims": _plain(
                        verification.unsupported_claims
                    ),
                    "source_spans_valid": (
                        verification.source_spans_valid
                    ),
                    "assessed_by_gemini": (
                        verification.assessed_by_gemini
                    ),
                }
                if verification is not None
                else None
            ),
            "routing_policy_checks": (
                _plain(routing.policy_checks)
                if routing is not None
                else None
            ),
            "independent_human_review": {
                "status": "NOT_REVIEWED",
                "assessment": None,
            },
        }

        # Validate serializability before accepting the capture.
        import json
        json.dumps(record, allow_nan=False)

        self._records.append(record)
        self._seen.add(key)

    def wrap_processors(
        self,
        processors: Mapping[str, Callable[[ComplaintInput], Any]],
    ) -> dict[str, Callable[[ComplaintInput], Any]]:
        """Wrap processors for capture after their original execution."""

        if set(processors) != SUPPORTED_VARIANTS:
            raise ValueError(
                "Exactly the four supported variants are required."
            )

        wrapped = {}

        for variant, processor in processors.items():

            if not callable(processor):
                raise TypeError(
                    f"Processor is not callable: {variant}"
                )

            def run_and_capture(
                complaint: ComplaintInput,
                *,
                _variant: str = variant,
                _processor: Callable = processor,
            ) -> Any:
                result = _processor(complaint)

                self.capture(
                    variant=_variant,
                    complaint=complaint,
                    result=result,
                )

                return result

            wrapped[variant] = run_and_capture

        return wrapped
