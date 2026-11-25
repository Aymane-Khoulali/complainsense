"""Failure-aware reporting for ComplainSense evaluations.

Adds diagnostic outcomes to existing evaluation metrics.
Does not execute models, call Gemini, or modify labels.

Failure detection uses known error prefixes. Unrecognized
failure formats require separate inspection.
"""

from dataclasses import dataclass

from src.evaluation.detailed_runner import DetailedEvaluationReport


FAILURE_PREFIXES = (
    "evaluation processing failed:",
    "pipeline failure at ",
    "agent execution failed:",
    "downstream pipeline failed:",
    "agent did not complete successfully:",
    "agent classification result was invalid",
    "expected exactly one classification result",
)


@dataclass(frozen=True)
class CaseAnalysis:
    complaint_id: str
    expected_decision: str
    predicted_decision: str
    predicted_category: str | None
    outcome: str
    processing_failure: bool
    invalid_citation: bool
    escalation_reason: str | None


@dataclass(frozen=True)
class ErrorAnalysisReport:
    total_cases: int
    raw_correct_cases: int
    nonfailure_correct_cases: int
    raw_routing_accuracy: float | None
    failure_adjusted_accuracy: float | None
    processing_failures: int
    human_review_count: int
    unnecessary_human_reviews: int
    matched_human_reviews: int
    incorrect_routes: int
    incorrect_category_predictions: int
    invalid_citation_cases: int
    outcome_counts: dict[str, int]
    cases: tuple[CaseAnalysis, ...]


def is_processing_failure(reason: str | None) -> bool:
    """Recognize explicit technical failures, not policy reviews."""

    if not reason:
        return False

    normalized = reason.strip().lower()

    return normalized.startswith(FAILURE_PREFIXES)


def analyze_evaluation(
    report: DetailedEvaluationReport,
) -> ErrorAnalysisReport:
    """Summarize failures and errors from an existing report."""

    records = report.routing_summary.records
    detailed = report.detailed_cases

    if len(records) != len(detailed):
        raise ValueError("Evaluation record counts differ.")

    analyzed = []
    outcomes: dict[str, int] = {}

    for record, detail in zip(records, detailed):
        if record.complaint_id != detail.complaint_id:
            raise ValueError("Evaluation record IDs differ.")

        failure = is_processing_failure(
            record.escalation_reason
        )
        invalid_citation = (
            detail.source_spans_valid is False
        )

        if failure:
            outcome = "processing_failure"
        elif record.predicted_decision == "human_review":
            if record.expected_decision == "human_review":
                outcome = "matched_human_review"
            else:
                outcome = "unnecessary_human_review"
        elif record.correct:
            outcome = "correct_route"
        else:
            outcome = "incorrect_route"

        outcomes[outcome] = outcomes.get(outcome, 0) + 1

        analyzed.append(
            CaseAnalysis(
                complaint_id=record.complaint_id,
                expected_decision=record.expected_decision,
                predicted_decision=record.predicted_decision,
                predicted_category=detail.predicted_category,
                outcome=outcome,
                processing_failure=failure,
                invalid_citation=invalid_citation,
                escalation_reason=record.escalation_reason,
            )
        )

    total = len(analyzed)

    nonfailure_correct = sum(
        record.correct
        and not is_processing_failure(record.escalation_reason)
        for record in records
    )

    incorrect_category_predictions = sum(
        detail.expected_category is not None
        and detail.predicted_category != detail.expected_category
        for detail in detailed
    )

    return ErrorAnalysisReport(
        total_cases=total,
        raw_correct_cases=report.routing_summary.correct_cases,
        nonfailure_correct_cases=nonfailure_correct,
        raw_routing_accuracy=(
            report.routing_summary.accuracy
            if total
            else None
        ),
        failure_adjusted_accuracy=(
            nonfailure_correct / total
            if total
            else None
        ),
        processing_failures=outcomes.get(
            "processing_failure", 0
        ),
        human_review_count=report.routing_summary.human_review_count,
        unnecessary_human_reviews=outcomes.get(
            "unnecessary_human_review", 0
        ),
        matched_human_reviews=outcomes.get(
            "matched_human_review", 0
        ),
        incorrect_routes=outcomes.get(
            "incorrect_route", 0
        ),
        incorrect_category_predictions=incorrect_category_predictions,
        invalid_citation_cases=sum(
            case.invalid_citation for case in analyzed
        ),
        outcome_counts=outcomes,
        cases=tuple(analyzed),
    )
