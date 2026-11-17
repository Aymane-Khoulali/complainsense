"""Tests for ComplainSense deterministic routing policy."""

from unittest.mock import MagicMock

import pytest

from src.llm.explanation_generator import (
    ExplanationGenerator,
    GeminiExplanationResponse,
)
from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
)
from src.pipeline.routing_policy import (
    RoutingPolicyConfig,
    decide_route,
)
from src.verification.semantic_verifier import (
    GeminiSemanticAssessment,
    SemanticVerifier,
)


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal "
            "from my checking account. "
            "My bank refused to reverse the transaction."
        ),
    )


def make_inputs(
    complaint,
    confidence=0.92,
    category="banking",
    evidence=None,
    semantic_verdict="SUPPORTED",
):
    if evidence is None:
        evidence = ["unauthorized withdrawal"]

    classification = ClassificationResult(
        predicted_category=category,
        class_probabilities={
            "banking": confidence if category == "banking" else 0.04,
            "debt_collection": (
                confidence if category == "debt_collection" else 0.04
            ),
            "credit_reporting": (
                confidence if category == "credit_reporting" else 0.04
            ),
        },
        confidence=confidence,
        influential_features=[],
    )

    explanation_client = MagicMock()
    explanation_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized "
                "withdrawal from a checking account."
            ),
            supporting_evidence=evidence,
        )
    )

    explanation = ExplanationGenerator(
        explanation_client
    ).generate(complaint, category)

    semantic_client = MagicMock()
    semantic_client.generate_structured.return_value = (
        GeminiSemanticAssessment(
            verdict=semantic_verdict,
            rationale="Mocked semantic assessment.",
            unsupported_claims=[],
        )
    )

    verification = SemanticVerifier(
        semantic_client
    ).verify(complaint, explanation)

    return classification, explanation, verification


def decide(
    complaint,
    confidence=0.92,
    category="banking",
    evidence=None,
    semantic_verdict="SUPPORTED",
    auto=False,
    independent=False,
    threshold=0.85,
):
    classification, explanation, verification = make_inputs(
        complaint=complaint,
        confidence=confidence,
        category=category,
        evidence=evidence,
        semantic_verdict=semantic_verdict,
    )

    config = RoutingPolicyConfig(
        confidence_threshold=threshold,
        enable_automatic_routing=auto,
        independent_verification_approved=independent,
    )

    return decide_route(
        complaint_id=complaint.complaint_id,
        classification=classification,
        explanation=explanation,
        verification=verification,
        config=config,
    )


def test_automatic_routing_disabled_by_default(complaint):
    result = decide(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks["automatic_routing_enabled"]


def test_independent_approval_required(complaint):
    result = decide(complaint, auto=True)

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks[
        "independent_verification_approved"
    ]


def test_routing_when_all_gates_approved(complaint):
    result = decide(
        complaint,
        auto=True,
        independent=True,
    )

    assert result.final_decision == "ROUTE"
    assert result.escalation_reason is None
    assert all(result.policy_checks.values())


def test_low_confidence_escalates(complaint):
    result = decide(
        complaint,
        confidence=0.60,
        auto=True,
        independent=True,
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks["confidence_sufficient"]


def test_confidence_at_threshold(complaint):
    result = decide(
        complaint,
        confidence=0.85,
        auto=True,
        independent=True,
    )

    assert result.final_decision == "ROUTE"


def test_contradicted_explanation_escalates(complaint):
    result = decide(
        complaint,
        semantic_verdict="CONTRADICTED",
        auto=True,
        independent=True,
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks[
        "semantic_assessment_supported"
    ]


def test_insufficient_explanation_escalates(complaint):
    result = decide(
        complaint,
        semantic_verdict="INSUFFICIENT",
        auto=True,
        independent=True,
    )

    assert result.final_decision == "HUMAN_REVIEW"


def test_fabricated_evidence_escalates(complaint):
    result = decide(
        complaint,
        evidence=["The bank stole millions of dollars."],
        auto=True,
        independent=True,
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks["source_spans_valid"]


def test_wrong_complaint_id_escalates(complaint):
    classification, explanation, verification = make_inputs(
        complaint
    )

    result = decide_route(
        complaint_id="WRONG-ID",
        classification=classification,
        explanation=explanation,
        verification=verification,
        config=RoutingPolicyConfig(
            enable_automatic_routing=True,
            independent_verification_approved=True,
        ),
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks["complaint_consistent"]


def test_category_mismatch_escalates(complaint):
    classification, explanation, verification = make_inputs(
        complaint
    )

    classification = classification.model_copy(
        update={"predicted_category": "debt_collection"}
    )

    result = decide_route(
        complaint_id=complaint.complaint_id,
        classification=classification,
        explanation=explanation,
        verification=verification,
        config=RoutingPolicyConfig(
            enable_automatic_routing=True,
            independent_verification_approved=True,
        ),
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.policy_checks["category_consistent"]


def test_config_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        RoutingPolicyConfig(confidence_threshold=1.5)


def test_escalation_reason_lists_failed_gates(complaint):
    result = decide(
        complaint,
        confidence=0.40,
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert "confidence_sufficient" in result.escalation_reason
    assert "automatic_routing_enabled" in result.escalation_reason
