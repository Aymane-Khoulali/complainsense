"""Tests for the ComplainSense agent-to-pipeline integration.

All planner, classifier, and Gemini outputs are simulated.
No external API calls are made.
"""

from unittest.mock import MagicMock

import pytest

from src.llm.explanation_generator import (
    ExplanationGenerator,
    GeminiExplanationResponse,
)
from src.pipeline.agent_controller import ControllerResult
from src.pipeline.agent_integration import AgentPipelineIntegration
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


def classification_result(confidence=0.92):
    return ClassificationResult(
        predicted_category="banking",
        class_probabilities={
            "banking": confidence,
            "debt_collection": 0.04,
            "credit_reporting": 0.04,
        },
        confidence=confidence,
        influential_features=[],
    )


def agent_result(
    status="FINISHED",
    observations=None,
):
    if observations is None:
        observations = [
            {
                "tool": "classify_complaint",
                "result": classification_result().model_dump(),
            }
        ]

    return ControllerResult(
        status=status,
        tool_calls=len(observations),
        retrieval_attempts=sum(
            item.get("tool") == "retrieve_similar_cases"
            for item in observations
        ),
        observations=observations,
        agent_trace=[],
        stop_reason="Mock controller execution.",
    )


def make_integration(
    controller_result=None,
    *,
    auto=False,
    independent=False,
):
    controller = MagicMock()
    controller.run.return_value = (
        controller_result
        if controller_result is not None
        else agent_result()
    )

    original_classifier = MagicMock(
        side_effect=AssertionError(
            "The original classifier must not run twice."
        )
    )

    explanation_client = MagicMock()
    explanation_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized "
                "checking-account withdrawal."
            ),
            supporting_evidence=[
                "unauthorized withdrawal",
            ],
        )
    )

    semantic_client = MagicMock()
    semantic_client.generate_structured.return_value = (
        GeminiSemanticAssessment(
            verdict="SUPPORTED",
            rationale="The explanation matches the complaint.",
            unsupported_claims=[],
        )
    )

    pipeline = ComplainSensePipeline(
        classifier=original_classifier,
        explanation_generator=ExplanationGenerator(
            explanation_client
        ),
        semantic_verifier=SemanticVerifier(semantic_client),
        routing_config=RoutingPolicyConfig(
            enable_automatic_routing=auto,
            independent_verification_approved=independent,
        ),
    )

    integration = AgentPipelineIntegration(
        controller=controller,
        pipeline=pipeline,
    )

    return (
        integration,
        controller,
        original_classifier,
        explanation_client,
        semantic_client,
    )


def test_completed_agent_reuses_classification(complaint):
    integration, controller, classifier, _, _ = (
        make_integration()
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.pipeline_result is not None
    assert result.pipeline_result.stage == "completed"
    assert result.pipeline_result.recommended_category == "banking"
    assert result.pipeline_result.classifier_confidence == 0.92

    controller.run.assert_called_once_with(complaint)
    classifier.assert_not_called()


def test_original_classifier_is_restored(complaint):
    integration, _, original_classifier, _, _ = (
        make_integration()
    )

    result = integration.run(complaint)

    assert result.pipeline_result is not None
    assert integration.pipeline.classifier is original_classifier


def test_simulated_approved_route(complaint):
    integration, _, classifier, _, _ = (
        make_integration(
            auto=True,
            independent=True,
        )
    )

    result = integration.run(complaint)

    assert result.final_decision == "ROUTE"
    assert result.pipeline_result.routing is not None
    assert all(
        result.pipeline_result.routing.policy_checks.values()
    )
    classifier.assert_not_called()


def test_agent_human_review_stops_pipeline(complaint):
    integration, _, classifier, explanation_client, _ = (
        make_integration(
            agent_result(status="HUMAN_REVIEW")
        )
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.pipeline_result is None
    classifier.assert_not_called()
    explanation_client.generate_structured.assert_not_called()


def test_missing_classification_escalates(complaint):
    integration, _, _, explanation_client, _ = (
        make_integration(
            agent_result(
                observations=[
                    {
                        "tool": "retrieve_similar_cases",
                        "result": {"retrieved_cases": []},
                    }
                ]
            )
        )
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.pipeline_result is None
    assert "exactly one classification" in (
        result.escalation_reason
    )
    explanation_client.generate_structured.assert_not_called()


def test_duplicate_classification_escalates(complaint):
    classification = classification_result().model_dump()

    integration, _, _, explanation_client, _ = (
        make_integration(
            agent_result(
                observations=[
                    {
                        "tool": "classify_complaint",
                        "result": classification,
                    },
                    {
                        "tool": "classify_complaint",
                        "result": classification,
                    },
                ]
            )
        )
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.pipeline_result is None
    explanation_client.generate_structured.assert_not_called()


def test_invalid_classification_escalates(complaint):
    integration, _, _, explanation_client, _ = (
        make_integration(
            agent_result(
                observations=[
                    {
                        "tool": "classify_complaint",
                        "result": {
                            "predicted_category": "invented_category",
                            "confidence": "invalid",
                        },
                    }
                ]
            )
        )
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert "invalid" in result.escalation_reason.lower()
    explanation_client.generate_structured.assert_not_called()


def test_agent_exception_escalates_without_details(complaint):
    integration, controller, _, _, _ = make_integration()

    controller.run.side_effect = RuntimeError(
        "Sensitive internal agent details"
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.agent_result is None
    assert result.pipeline_result is None
    assert "RuntimeError" in result.escalation_reason
    assert "Sensitive internal agent details" not in (
        result.escalation_reason
    )


def test_downstream_failure_escalates_and_restores_classifier(
    complaint,
):
    integration, _, classifier, explanation_client, _ = (
        make_integration()
    )

    explanation_client.generate_structured.side_effect = (
        RuntimeError("Simulated Gemini failure")
    )

    result = integration.run(complaint)

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.pipeline_result is not None
    assert result.pipeline_result.stage == "explanation"
    assert integration.pipeline.classifier is classifier


def test_retrieval_observation_preserved(complaint):
    observations = [
        {
            "tool": "classify_complaint",
            "result": classification_result().model_dump(),
        },
        {
            "tool": "retrieve_similar_cases",
            "result": {"retrieved_cases": []},
        },
    ]

    integration, _, classifier, _, _ = make_integration(
        agent_result(observations=observations)
    )

    result = integration.run(complaint)

    assert result.pipeline_result is not None
    assert result.agent_result.retrieval_attempts == 1
    assert len(result.agent_result.observations) == 2
    classifier.assert_not_called()
