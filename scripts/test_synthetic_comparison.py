"""Synthetic three-variant ComplainSense experiment validation.

Real classification and retrieval.
Simulated Gemini planning, explanation, and verification.
No frozen evaluation cases or live API calls.
"""

import json
from unittest.mock import MagicMock

from src.evaluation.comparison_runner import run_comparison
from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.processor_factory import (
    build_experiment_processors,
)

from src.llm.explanation_generator import GeminiExplanationResponse
from src.llm.gemini_planner import GeminiPlannerResponse
from src.pipeline.agent_schemas import ComplaintInput
from src.verification.semantic_verifier import GeminiSemanticAssessment


def build_synthetic_dataset():
    examples = [
        (
            "SYNTH-COMP-001",
            "I noticed an unauthorized withdrawal from my checking "
            "account. My bank refused to reverse the transaction.",
            "banking",
            "unauthorized withdrawal",
        ),
        (
            "SYNTH-COMP-002",
            "A debt collection agency keeps contacting me about a "
            "debt that I already paid. I have provided proof of "
            "payment but the collector continues demanding money.",
            "debt_collection",
            "debt collection agency",
        ),
        (
            "SYNTH-COMP-003",
            "My credit report contains an incorrect late payment "
            "that I have disputed several times. The credit bureau "
            "has not corrected the inaccurate information.",
            "credit_reporting",
            "credit report",
        ),
    ]

    complaints = []
    annotations = []

    for complaint_id, text, category, evidence in examples:
        complaints.append(
            ComplaintInput(
                complaint_id=complaint_id,
                complaint_text=text,
            )
        )

        annotations.append(
            EvaluationAnnotation(
                complaint_id=complaint_id,
                source_label=category,
                expected_decision=category,
                supporting_evidence=evidence,
                annotation_reason=(
                    "Synthetic development-only reference."
                ),
            )
        )

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )


def simulated_gemini(prompt, response_schema):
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
                explanation="Run classification.",
            )

        if (
            not no_retrieval
            and "retrieve_similar_cases" not in completed
        ):
            return GeminiPlannerResponse(
                action="CALL_TOOL",
                tool_name="retrieve_similar_cases",
                explanation="Retrieve similar cases.",
            )

        return GeminiPlannerResponse(
            action="FINISH",
            tool_name=None,
            explanation="Investigation complete.",
        )

    if response_schema is GeminiExplanationResponse:
        if "unauthorized withdrawal" in prompt:
            evidence = "unauthorized withdrawal"
        elif "debt collection agency" in prompt:
            evidence = "debt collection agency"
        else:
            evidence = "credit report"

        return GeminiExplanationResponse(
            explanation=(
                "The complaint contains directly relevant "
                "evidence for the predicted category."
            ),
            supporting_evidence=[evidence],
        )

    if response_schema is GeminiSemanticAssessment:
        return GeminiSemanticAssessment(
            verdict="SUPPORTED",
            rationale="Simulated development assessment.",
            unsupported_claims=[],
        )

    raise AssertionError(
        f"Unexpected response schema: {response_schema}"
    )


def main():
    dataset = build_synthetic_dataset()

    client = MagicMock()
    client.generate_structured.side_effect = simulated_gemini

    processors = build_experiment_processors(client)

    report = run_comparison(dataset, processors)

    print("\n=== SYNTHETIC THREE-VARIANT COMPARISON ===")
    print("Cases:", len(report.complaint_ids))

    for variant in report.variants:
        summary = variant.evaluation.routing_summary
        metrics = variant.evaluation.detailed_metrics

        print(f"\nVariant: {variant.config.name}")
        print("Routing accuracy:", summary.accuracy)
        print("Human-review rate:", summary.human_review_rate)
        print("Detailed metrics:", metrics)

        assert summary.total_cases == 3
        assert summary.human_review_count == 3

        if not variant.config.use_retrieval:
            assert all(
                record.retrieval_attempts in (None, 0)
                for record in summary.records
            )

    assert len(report.variants) == 3

    print(
        "\nPASS: All three real experiment processors "
        "completed the synthetic comparison."
    )
    print("Frozen evaluation cases used: NO")
    print("Gemini API calls made: NO")


if __name__ == "__main__":
    main()
