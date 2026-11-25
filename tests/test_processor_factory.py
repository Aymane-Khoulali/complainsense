"""Tests for the real ComplainSense experiment processor factory.

Uses real ML models and simulated Gemini responses.
No live API calls or frozen evaluation inputs.
"""

import json
from unittest.mock import MagicMock, patch

from src.evaluation import processor_factory as factory
from src.llm.explanation_generator import GeminiExplanationResponse
from src.llm.gemini_planner import GeminiPlannerResponse
from src.pipeline.agent_schemas import ComplaintInput
from src.verification.semantic_verifier import GeminiSemanticAssessment


def fictional_complaint():
    return ComplaintInput(
        complaint_id="FICTIONAL-FACTORY-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal from "
            "my checking account. My bank refused to "
            "reverse the transaction."
        ),
    )


def simulated_gemini(prompt, response_schema):
    """Simulate Gemini while exercising real application code."""

    if response_schema is GeminiExplanationResponse:
        return GeminiExplanationResponse(
            explanation=(
                "The consumer reports an unauthorized "
                "checking-account withdrawal."
            ),
            supporting_evidence=[
                "unauthorized withdrawal",
            ],
        )

    if response_schema is GeminiSemanticAssessment:
        return GeminiSemanticAssessment(
            verdict="SUPPORTED",
            rationale="Simulated assessment.",
            unsupported_claims=[],
        )

    if response_schema is GeminiPlannerResponse:
        context = json.loads(
            prompt.split(
                "CURRENT COMPLAINT AND OBSERVATIONS:\n",
                1,
            )[1].split(
                "\n\nChoose the next action.",
                1,
            )[0]
        )

        completed = [
            item["tool"]
            for item in context["previous_observations"]
        ]

        no_retrieval = (
            "semantic retrieval is disabled"
            in prompt.lower()
        )

        if "classify_complaint" not in completed:
            return GeminiPlannerResponse(
                action="CALL_TOOL",
                tool_name="classify_complaint",
                explanation="Classify the complaint.",
            )

        if (
            not no_retrieval
            and "retrieve_similar_cases" not in completed
        ):
            return GeminiPlannerResponse(
                action="CALL_TOOL",
                tool_name="retrieve_similar_cases",
                explanation="Retrieve historical context.",
            )

        return GeminiPlannerResponse(
            action="FINISH",
            tool_name=None,
            explanation="Investigation complete.",
        )

    raise AssertionError(
        f"Unexpected Gemini schema: {response_schema}"
    )


def test_three_real_processors():
    client = MagicMock()
    client.generate_structured.side_effect = simulated_gemini

    real_classifier = factory.classify_complaint
    real_retriever = factory.retrieve_similar_cases

    with (
        patch.object(
            factory,
            "classify_complaint",
            wraps=real_classifier,
        ) as classifier,
        patch.object(
            factory,
            "retrieve_similar_cases",
            wraps=real_retriever,
        ) as retriever,
    ):
        processors = factory.build_experiment_processors(
            client
        )

        assert set(processors) == {
            "non_agent_baseline",
            "full_agent",
            "no_retrieval",
        }

        complaint = fictional_complaint()

        expected = {
            "non_agent_baseline": (1, 0),
            "full_agent": (1, 1),
            "no_retrieval": (1, 0),
        }

        for name, (class_calls, retrieval_calls) in expected.items():
            classifier.reset_mock()
            retriever.reset_mock()

            result = processors[name](complaint)

            assert result.final_decision == "HUMAN_REVIEW"
            assert classifier.call_count == class_calls
            assert retriever.call_count == retrieval_calls

            downstream = getattr(
                result,
                "pipeline_result",
                result,
            )

            assert downstream is not None
            assert downstream.stage == "completed"
            assert downstream.recommended_category == "banking"
            assert downstream.explanation.evidence_spans_valid
            assert downstream.verification.verdict == "SUPPORTED"
            assert downstream.routing.final_decision == "HUMAN_REVIEW"

            if name == "non_agent_baseline":
                assert not hasattr(result, "agent_result")
            else:
                assert result.agent_result.status == "FINISHED"
                assert (
                    result.agent_result.retrieval_attempts
                    == retrieval_calls
                )

            print(
                f"{name}: "
                f"classifier={classifier.call_count}, "
                f"retrieval={retriever.call_count}, "
                f"decision={result.final_decision}"
            )


def test_no_retrieval_rejects_forbidden_tool():
    client = MagicMock()

    client.generate_structured.return_value = (
        GeminiPlannerResponse(
            action="CALL_TOOL",
            tool_name="retrieve_similar_cases",
            explanation="Attempt forbidden retrieval.",
        )
    )

    processors = factory.build_experiment_processors(client)

    result = processors["no_retrieval"](
        fictional_complaint()
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.agent_result is not None
    assert result.agent_result.status == "HUMAN_REVIEW"
    assert result.agent_result.retrieval_attempts == 0

    print(
        "PASS: Forbidden retrieval safely escalated."
    )
