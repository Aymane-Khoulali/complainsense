"""End-to-end integration test with real ComplainSense ML tools.

Uses:
- Real Logistic Regression classifier
- Real Sentence-Transformer retrieval
- Real agent controller and orchestration
- Simulated Gemini explanation and assessment responses
- Real deterministic routing policy

No Gemini API calls or frozen evaluation inputs.
"""

from unittest.mock import MagicMock

from src.classification.agent_adapter import (
    classify_complaint,
)
from src.common.evaluation_holdout import load_excluded_ids
from src.llm.explanation_generator import (
    ExplanationGenerator,
    GeminiExplanationResponse,
)
from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_integration import (
    AgentPipelineIntegration,
)
from src.pipeline.agent_schemas import (
    ComplaintInput,
    ToolRequest,
)
from src.pipeline.end_to_end import ComplainSensePipeline
from src.pipeline.routing_policy import RoutingPolicyConfig
from src.retrieval.agent_adapter import (
    retrieve_similar_cases,
)
from src.verification.semantic_verifier import (
    GeminiSemanticAssessment,
    SemanticVerifier,
)


def test_real_ml_end_to_end_with_simulated_gemini():
    complaint = ComplaintInput(
        complaint_id="FICTIONAL-INTEGRATION-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal from "
            "my checking account. My bank refused to "
            "reverse the transaction."
        ),
    )

    classifier = MagicMock(
        wraps=classify_complaint,
    )

    retriever = MagicMock(
        wraps=retrieve_similar_cases,
    )

    def planner(item, observations):
        completed = [
            entry["tool"]
            for entry in observations
        ]

        if "classify_complaint" not in completed:
            return ToolRequest(
                action="CALL_TOOL",
                tool_name="classify_complaint",
                explanation="Run the real ML classifier.",
            )

        if "retrieve_similar_cases" not in completed:
            return ToolRequest(
                action="CALL_TOOL",
                tool_name="retrieve_similar_cases",
                explanation="Run real semantic retrieval.",
            )

        return ToolRequest(
            action="FINISH",
            explanation="Investigation completed.",
        )

    controller = AgentController(
        planner=planner,
        tools={
            "classify_complaint": classifier,
            "retrieve_similar_cases": retriever,
        },
        max_tool_calls=3,
        max_retrieval_attempts=1,
    )

    explanation_client = MagicMock()

    explanation_client.generate_structured.return_value = (
        GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized "
                "checking-account withdrawal and says "
                "the bank refused to reverse it."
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
            rationale=(
                "Simulated assessment for integration testing."
            ),
            unsupported_claims=[],
        )
    )

    original_pipeline_classifier = MagicMock(
        side_effect=AssertionError(
            "Classification must not execute twice."
        )
    )

    pipeline = ComplainSensePipeline(
        classifier=original_pipeline_classifier,
        explanation_generator=ExplanationGenerator(
            explanation_client
        ),
        semantic_verifier=SemanticVerifier(
            semantic_client
        ),
        routing_config=RoutingPolicyConfig(
            enable_automatic_routing=False,
            independent_verification_approved=False,
        ),
    )

    integration = AgentPipelineIntegration(
        controller=controller,
        pipeline=pipeline,
    )

    result = integration.run(complaint)

    print("\n=== REAL ML END-TO-END INTEGRATION ===")
    print("Final decision:", result.final_decision)
    print("Escalation reason:", result.escalation_reason)

    assert result.agent_result is not None
    assert result.agent_result.status == "FINISHED"
    assert result.agent_result.tool_calls == 2
    assert result.agent_result.retrieval_attempts == 1

    classifier.assert_called_once_with(complaint)
    retriever.assert_called_once_with(complaint)

    original_pipeline_classifier.assert_not_called()

    observations = result.agent_result.observations

    classifications = [
        item["result"]
        for item in observations
        if item["tool"] == "classify_complaint"
    ]

    retrievals = [
        item["result"]
        for item in observations
        if item["tool"] == "retrieve_similar_cases"
    ]

    assert len(classifications) == 1
    assert len(retrievals) == 1

    classification = classifications[0]

    assert classification["predicted_category"] == "banking"

    assert abs(
        sum(
            classification["class_probabilities"].values()
        ) - 1.0
    ) < 1e-6

    retrieved_cases = retrievals[0]["retrieved_cases"]

    assert len(retrieved_cases) == 5

    protected_ids = load_excluded_ids()

    assert all(
        case["complaint_id"] not in protected_ids
        for case in retrieved_cases
    )

    assert result.pipeline_result is not None

    downstream = result.pipeline_result

    assert downstream.stage == "completed"
    assert downstream.recommended_category == "banking"
    assert downstream.explanation is not None
    assert downstream.verification is not None
    assert downstream.routing is not None

    assert downstream.explanation.evidence_spans_valid
    assert downstream.verification.verdict == "SUPPORTED"

    explanation_client.generate_structured.assert_called_once()
    semantic_client.generate_structured.assert_called_once()

    assert result.final_decision == "HUMAN_REVIEW"
    assert downstream.final_decision == "HUMAN_REVIEW"

    assert (
        downstream.routing.policy_checks[
            "automatic_routing_enabled"
        ]
        is False
    )

    print("Agent status:", result.agent_result.status)
    print("Classifier category:",
          classification["predicted_category"])
    print("Classifier confidence:",
          round(classification["confidence"], 4))
    print("Real classifier calls:", classifier.call_count)
    print("Real retriever calls:", retriever.call_count)
    print("Retrieved cases:", len(retrieved_cases))
    print("Protected IDs returned:", 0)
    print("Pipeline stage:", downstream.stage)
    print("Evidence spans valid:",
          downstream.explanation.evidence_spans_valid)
    print("Simulated semantic verdict:",
          downstream.verification.verdict)
    print("Final decision:", result.final_decision)

    print(
        "\nPASS: Real ML executed through the "
        "complete ComplainSense pipeline."
    )
    print("Gemini API used: NO")
    print("Automatic routing: DISABLED")
    print("Frozen evaluation inputs used: NO")
