"""End-to-end integration tests for ComplainSense.

Uses mocked dependencies and fictional complaint data.
No live Gemini calls or real customer records.
"""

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
from src.pipeline.end_to_end import ComplainSensePipeline
from src.pipeline.routing_policy import RoutingPolicyConfig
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


def make_pipeline(
    confidence=0.92,
    evidence=None,
    semantic_verdict="SUPPORTED",
    auto=False,
    independent=False,
):
    if evidence is None:
        evidence = ["unauthorized withdrawal"]

    classification = ClassificationResult(
        predicted_category="banking",
        class_probabilities={
            "banking": confidence,
            "debt_collection": 0.04,
            "credit_reporting": 0.04,
        },
        confidence=confidence,
        influential_features=[],
    )

    classifier = MagicMock(return_value=classification)

    explanation_client = MagicMock()
    explanation_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized "
                "checking-account withdrawal."
            ),
            supporting_evidence=evidence,
        )
    )

    semantic_client = MagicMock()
    semantic_client.generate_structured.return_value = (
        GeminiSemanticAssessment(
            verdict=semantic_verdict,
            rationale="Mocked semantic assessment.",
            unsupported_claims=[],
        )
    )

    generator = ExplanationGenerator(explanation_client)
    verifier = SemanticVerifier(semantic_client)

    config = RoutingPolicyConfig(
        confidence_threshold=0.85,
        enable_automatic_routing=auto,
        independent_verification_approved=independent,
    )

    pipeline = ComplainSensePipeline(
        classifier=classifier,
        explanation_generator=generator,
        semantic_verifier=verifier,
        routing_config=config,
    )

    return pipeline, classifier, explanation_client, semantic_client


def test_complete_pipeline_defaults_to_human_review(complaint):
    pipeline, classifier, explanation_client, semantic_client = (
        make_pipeline()
    )

    result = pipeline.run(complaint)

    assert result.stage == "completed"
    assert result.final_decision == "HUMAN_REVIEW"
    assert result.recommended_category == "banking"
    assert result.classifier_confidence == 0.92
    assert result.classification is not None
    assert result.explanation is not None
    assert result.verification is not None
    assert result.routing is not None
    assert len(result.execution_trace) == 8

    classifier.assert_called_once_with(complaint)
    explanation_client.generate_structured.assert_called_once()
    semantic_client.generate_structured.assert_called_once()


def test_simulated_approved_routing(complaint):
    pipeline, _, _, _ = make_pipeline(
        auto=True,
        independent=True,
    )

    result = pipeline.run(complaint)

    assert result.stage == "completed"
    assert result.final_decision == "ROUTE"
    assert result.escalation_reason is None
    assert all(result.routing.policy_checks.values())


def test_low_confidence_escalates(complaint):
    pipeline, _, _, _ = make_pipeline(
        confidence=0.60,
        auto=True,
        independent=True,
    )

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert not result.routing.policy_checks[
        "confidence_sufficient"
    ]


def test_fabricated_evidence_escalates(complaint):
    pipeline, _, _, semantic_client = make_pipeline(
        evidence=["The bank returned every dollar."],
        auto=True,
        independent=True,
    )

    result = pipeline.run(complaint)

    assert result.stage == "completed"
    assert result.final_decision == "HUMAN_REVIEW"
    assert result.verification.verdict == "NOT_EVALUATED"
    semantic_client.generate_structured.assert_not_called()


def test_contradictory_assessment_escalates(complaint):
    pipeline, _, _, _ = make_pipeline(
        semantic_verdict="CONTRADICTED",
        auto=True,
        independent=True,
    )

    result = pipeline.run(complaint)

    assert result.stage == "completed"
    assert result.final_decision == "HUMAN_REVIEW"


def test_classification_failure_escalates(complaint):
    pipeline, classifier, explanation_client, _ = make_pipeline()
    classifier.side_effect = RuntimeError("Simulated failure")

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.stage == "classification"
    assert "RuntimeError" in result.escalation_reason
    explanation_client.generate_structured.assert_not_called()


def test_invalid_classifier_result_escalates(complaint):
    pipeline, classifier, _, _ = make_pipeline()
    classifier.return_value = {"predicted_category": "banking"}

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.stage == "classification"
    assert "TypeError" in result.escalation_reason


def test_explanation_failure_escalates(complaint):
    pipeline, _, explanation_client, semantic_client = (
        make_pipeline()
    )
    explanation_client.generate_structured.side_effect = (
        RuntimeError("Simulated Gemini failure")
    )

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.stage == "explanation"
    assert result.classification is not None
    semantic_client.generate_structured.assert_not_called()


def test_verification_failure_escalates(complaint):
    pipeline, _, _, semantic_client = make_pipeline()
    semantic_client.generate_structured.side_effect = RuntimeError(
        "Simulated verifier failure"
    )

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.stage == "verification"
    assert result.explanation is not None
    assert "RuntimeError" in result.escalation_reason


def test_pipeline_does_not_expose_raw_exception(complaint):
    pipeline, classifier, _, _ = make_pipeline()
    classifier.side_effect = RuntimeError(
        "Sensitive internal error details"
    )

    result = pipeline.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert "Sensitive internal error details" not in (
        result.escalation_reason
    )
    assert "Sensitive internal error details" not in (
        " ".join(result.execution_trace)
    )
