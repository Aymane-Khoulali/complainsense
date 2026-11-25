"""Deterministic, fail-closed routing policy for ComplainSense.

No Gemini response can directly authorize automatic routing.

Automatic routing remains disabled until independent validation
and development-set threshold selection are completed.
"""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.llm.explanation_generator import ExplanationResult
from src.pipeline.agent_schemas import (
    Category,
    ClassificationResult,
)
from src.verification.semantic_verifier import (
    SemanticVerificationResult,
)


Decision = Literal["ROUTE", "HUMAN_REVIEW"]


class RoutingPolicyConfig(BaseModel):
    """Configuration for a conservative routing decision."""

    model_config = ConfigDict(extra="forbid")

    confidence_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
    )

    enable_automatic_routing: bool = False

    independent_verification_approved: bool = False


class RoutingDecision(BaseModel):
    """Auditable deterministic routing result."""

    model_config = ConfigDict(extra="forbid")

    complaint_id: str
    final_decision: Decision
    recommended_category: Category
    classifier_confidence: float
    escalation_reason: str | None = None
    policy_checks: dict[str, bool]


def decide_route(
    complaint_id: str,
    classification: ClassificationResult,
    explanation: ExplanationResult,
    verification: SemanticVerificationResult,
    config: RoutingPolicyConfig | None = None,
) -> RoutingDecision:
    """Apply explicit safety gates to a proposed category."""

    policy = config or RoutingPolicyConfig()

    confidence = classification.confidence

    confidence_valid = (
        isinstance(confidence, (int, float))
        and math.isfinite(confidence)
        and 0.0 <= confidence <= 1.0
    )

    category_consistent = (
        classification.predicted_category
        == explanation.recommended_category
    )

    complaint_consistent = (
        complaint_id == explanation.complaint_id
        == verification.complaint_id
    )

    source_spans_valid = (
        explanation.evidence_spans_valid
        and explanation.span_validation.status == "SUPPORTED"
        and bool(explanation.supporting_evidence)
        and verification.source_spans_valid
    )

    semantic_assessment_supported = (
        verification.verdict == "SUPPORTED"
        and verification.assessed_by_gemini
        and not verification.unsupported_claims
    )

    confidence_sufficient = (
        confidence_valid
        and confidence >= policy.confidence_threshold
    )

    checks = {
        "valid_confidence": confidence_valid,
        "category_consistent": category_consistent,
        "complaint_consistent": complaint_consistent,
        "source_spans_valid": source_spans_valid,
        "semantic_assessment_supported": (
            semantic_assessment_supported
        ),
        "confidence_sufficient": confidence_sufficient,
        "independent_verification_approved": (
            policy.independent_verification_approved
        ),
        "automatic_routing_enabled": (
            policy.enable_automatic_routing
        ),
    }

    if all(checks.values()):
        decision = "ROUTE"
        escalation_reason = None
    else:
        decision = "HUMAN_REVIEW"

        failed_checks = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        escalation_reason = (
            "Routing policy gates not satisfied: "
            + ", ".join(failed_checks)
        )

    return RoutingDecision(
        complaint_id=complaint_id,
        final_decision=decision,
        recommended_category=classification.predicted_category,
        classifier_confidence=confidence,
        escalation_reason=escalation_reason,
        policy_checks=checks,
    )
