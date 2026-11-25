"""Evaluation runner for the ComplainSense complaint-routing system.

Expected decisions are never passed to the processing pipeline.
Scoring occurs only after each complaint has been processed.

Do not use held-out results for model, prompt, or threshold tuning.
"""

from dataclasses import dataclass
from typing import Any, Callable

from src.evaluation.dataset_loader import EvaluationDataset
from src.pipeline.agent_schemas import ComplaintInput


@dataclass(frozen=True)
class EvaluationRecord:
    complaint_id: str
    expected_decision: str
    predicted_decision: str
    predicted_category: str | None
    correct: bool
    escalation_reason: str | None
    agent_tool_calls: int | None
    retrieval_attempts: int | None


@dataclass(frozen=True)
class EvaluationSummary:
    total_cases: int
    correct_cases: int
    incorrect_cases: int
    accuracy: float
    human_review_count: int
    human_review_rate: float
    records: tuple[EvaluationRecord, ...]


def evaluate_dataset(
    dataset: EvaluationDataset,
    processor: Callable[[ComplaintInput], Any],
) -> EvaluationSummary:
    """Run the frozen pipeline and score its final decisions."""

    records = []

    for complaint, annotation in zip(
        dataset.complaints,
        dataset.annotations,
    ):
        predicted_decision = "human_review"
        predicted_category = None
        escalation_reason = None
        agent_tool_calls = None
        retrieval_attempts = None

        try:
            result = processor(complaint)

            final_decision = result.final_decision

            if final_decision == "HUMAN_REVIEW":
                predicted_decision = "human_review"

            elif final_decision == "ROUTE":
                pipeline_result = getattr(
                    result,
                    "pipeline_result",
                    result,
                )

                predicted_category = getattr(
                    pipeline_result,
                    "recommended_category",
                    None,
                )

                if predicted_category not in {
                    "banking",
                    "debt_collection",
                    "credit_reporting",
                }:
                    raise ValueError(
                        "ROUTE result has no valid category."
                    )

                predicted_decision = predicted_category

            else:
                raise ValueError(
                    "Processor returned an invalid decision."
                )

            escalation_reason = getattr(
                result,
                "escalation_reason",
                None,
            )

            agent_result = getattr(
                result,
                "agent_result",
                None,
            )

            if agent_result is not None:
                agent_tool_calls = agent_result.tool_calls
                retrieval_attempts = (
                    agent_result.retrieval_attempts
                )

        except Exception as exc:
            predicted_decision = "human_review"
            predicted_category = None
            escalation_reason = (
                "Evaluation processing failed: "
                f"{type(exc).__name__}"
            )

        correct = (
            predicted_decision == annotation.expected_decision
        )

        records.append(
            EvaluationRecord(
                complaint_id=complaint.complaint_id,
                expected_decision=annotation.expected_decision,
                predicted_decision=predicted_decision,
                predicted_category=predicted_category,
                correct=correct,
                escalation_reason=escalation_reason,
                agent_tool_calls=agent_tool_calls,
                retrieval_attempts=retrieval_attempts,
            )
        )

    total = len(records)
    correct_count = sum(record.correct for record in records)
    review_count = sum(
        record.predicted_decision == "human_review"
        for record in records
    )

    return EvaluationSummary(
        total_cases=total,
        correct_cases=correct_count,
        incorrect_cases=total - correct_count,
        accuracy=correct_count / total if total else 0.0,
        human_review_count=review_count,
        human_review_rate=review_count / total if total else 0.0,
        records=tuple(records),
    )
