"""Combined ComplainSense routing and detailed evaluation.

Runs each complaint through the processor exactly once.
Collects classifier and evidence information independently
of the final ROUTE or HUMAN_REVIEW decision.

Held-out annotations are never passed to the processor.
"""

from dataclasses import dataclass
from typing import Any, Callable

from src.evaluation.dataset_loader import EvaluationDataset
from src.evaluation.evaluation_runner import (
    EvaluationSummary,
    evaluate_dataset,
)
from src.evaluation.metrics import (
    CATEGORIES,
    DetailedEvaluationCase,
    DetailedMetrics,
    calculate_detailed_metrics,
)
from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
)


@dataclass(frozen=True)
class DetailedEvaluationReport:
    routing_summary: EvaluationSummary
    detailed_metrics: DetailedMetrics
    detailed_cases: tuple[DetailedEvaluationCase, ...]


def _extract_pipeline_result(result: Any) -> Any:
    """Get the downstream result when agent integration is used."""

    if hasattr(result, "pipeline_result"):
        return result.pipeline_result

    return result


def _extract_classification_category(result: Any) -> str | None:
    """Recover a classifier prediction even for HUMAN_REVIEW."""

    if result is None:
        return None

    pipeline = _extract_pipeline_result(result)

    if pipeline is not None:
        classification = getattr(
            pipeline,
            "classification",
            None,
        )

        if isinstance(classification, ClassificationResult):
            return classification.predicted_category

        category = getattr(
            pipeline,
            "recommended_category",
            None,
        )

        if category in CATEGORIES:
            return category

    agent = getattr(result, "agent_result", None)

    if agent is None:
        return None

    observations = getattr(agent, "observations", [])

    classification_results = [
        observation.get("result")
        for observation in observations
        if isinstance(observation, dict)
        and observation.get("tool") == "classify_complaint"
    ]

    if len(classification_results) != 1:
        return None

    try:
        classification = ClassificationResult.model_validate(
            classification_results[0]
        )
        return classification.predicted_category
    except (ValueError, TypeError):
        return None


def run_detailed_evaluation(
    dataset: EvaluationDataset,
    processor: Callable[[ComplaintInput], Any],
) -> DetailedEvaluationReport:
    """Evaluate routing and quality from one processing pass."""

    captured_results: dict[str, Any] = {}

    def capture_processor(complaint: ComplaintInput) -> Any:
        try:
            result = processor(complaint)
        except Exception:
            captured_results[complaint.complaint_id] = None
            raise

        captured_results[complaint.complaint_id] = result
        return result

    routing_summary = evaluate_dataset(
        dataset,
        capture_processor,
    )

    detailed_cases = []

    for complaint, annotation, routing_record in zip(
        dataset.complaints,
        dataset.annotations,
        routing_summary.records,
    ):
        result = captured_results.get(complaint.complaint_id)

        category = _extract_classification_category(result)

        pipeline = _extract_pipeline_result(result)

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

        source_spans_valid = (
            explanation.evidence_spans_valid
            if explanation is not None
            else None
        )

        semantic_verdict = (
            verification.verdict
            if verification is not None
            else None
        )

        expected_category = (
            annotation.expected_decision
            if annotation.expected_decision in CATEGORIES
            else None
        )

        detailed_cases.append(
            DetailedEvaluationCase(
                complaint_id=complaint.complaint_id,
                expected_category=expected_category,
                predicted_category=category,
                final_decision=(
                    "ROUTE"
                    if routing_record.predicted_decision != "human_review"
                    else "HUMAN_REVIEW"
                ),
                source_spans_valid=source_spans_valid,
                semantic_verdict=semantic_verdict,
                explanation_independently_supported=None,
            )
        )

    metrics = calculate_detailed_metrics(detailed_cases)

    return DetailedEvaluationReport(
        routing_summary=routing_summary,
        detailed_metrics=metrics,
        detailed_cases=tuple(detailed_cases),
    )
