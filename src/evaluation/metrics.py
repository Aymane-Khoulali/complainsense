"""Detailed evaluation metrics for ComplainSense.

Classification metrics are calculated independently of final
routing decisions, including for HUMAN_REVIEW cases.

Missing classifier outputs are not counted as correct.
Gemini semantic verdicts are descriptive, not independent
ground-truth verification.
"""

from dataclasses import dataclass
from typing import Literal


CATEGORIES = (
    "banking",
    "credit_reporting",
    "debt_collection",
)

Category = Literal[
    "banking",
    "credit_reporting",
    "debt_collection",
]


@dataclass(frozen=True)
class DetailedEvaluationCase:
    complaint_id: str
    expected_category: str | None
    predicted_category: str | None
    final_decision: Literal["ROUTE", "HUMAN_REVIEW"]
    source_spans_valid: bool | None = None
    semantic_verdict: str | None = None
    explanation_independently_supported: bool | None = None


@dataclass(frozen=True)
class DetailedMetrics:
    total_cases: int
    labeled_category_cases: int
    available_category_predictions: int
    category_prediction_coverage: float | None
    category_accuracy: float | None
    macro_f1: float | None
    confusion_matrix: dict[str, dict[str, int]]
    human_review_count: int
    human_review_rate: float | None
    citation_evaluated_cases: int
    citation_valid_cases: int
    citation_valid_rate: float | None
    semantic_verdict_counts: dict[str, int]
    independent_explanation_reviewed: int
    independent_explanation_supported: int
    independent_explanation_support_rate: float | None


def _safe_rate(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def calculate_detailed_metrics(
    cases: list[DetailedEvaluationCase],
) -> DetailedMetrics:
    """Calculate descriptive metrics from finalized per-case outputs."""

    if len({case.complaint_id for case in cases}) != len(cases):
        raise ValueError("Duplicate complaint IDs in evaluation cases.")

    for case in cases:
        if (
            case.expected_category is not None
            and case.expected_category not in CATEGORIES
        ):
            raise ValueError("Invalid expected category.")

        if (
            case.predicted_category is not None
            and case.predicted_category not in CATEGORIES
        ):
            raise ValueError("Invalid predicted category.")

        if case.final_decision == "ROUTE":
            if case.predicted_category is None:
                raise ValueError(
                    "ROUTE requires a predicted category."
                )

    labeled = [
        case
        for case in cases
        if case.expected_category is not None
    ]

    available = [
        case
        for case in labeled
        if case.predicted_category is not None
    ]

    correct = sum(
        case.expected_category == case.predicted_category
        for case in labeled
    )

    matrix = {
        expected: {
            predicted: 0
            for predicted in CATEGORIES
        }
        for expected in CATEGORIES
    }

    for case in available:
        matrix[case.expected_category][
            case.predicted_category
        ] += 1

    f1_scores = []

    for category in CATEGORIES:
        tp = matrix[category][category]

        fp = sum(
            matrix[other][category]
            for other in CATEGORIES
            if other != category
        )

        fn = sum(
            matrix[category][other]
            for other in CATEGORIES
            if other != category
        )

        fn += sum(
            case.expected_category == category
            and case.predicted_category is None
            for case in labeled
        )

        denominator = 2 * tp + fp + fn

        f1_scores.append(
            (2 * tp / denominator)
            if denominator
            else 0.0
        )

    reviewed_citations = [
        case
        for case in cases
        if case.source_spans_valid is not None
    ]

    citation_valid = sum(
        case.source_spans_valid is True
        for case in reviewed_citations
    )

    independent_reviews = [
        case
        for case in cases
        if case.explanation_independently_supported is not None
    ]

    independent_supported = sum(
        case.explanation_independently_supported is True
        for case in independent_reviews
    )

    semantic_counts = {}

    for case in cases:
        if case.semantic_verdict is not None:
            semantic_counts[case.semantic_verdict] = (
                semantic_counts.get(
                    case.semantic_verdict,
                    0,
                ) + 1
            )

    human_review_count = sum(
        case.final_decision == "HUMAN_REVIEW"
        for case in cases
    )

    return DetailedMetrics(
        total_cases=len(cases),
        labeled_category_cases=len(labeled),
        available_category_predictions=len(available),
        category_prediction_coverage=_safe_rate(
            len(available),
            len(labeled),
        ),
        category_accuracy=_safe_rate(
            correct,
            len(labeled),
        ),
        macro_f1=(
            sum(f1_scores) / len(f1_scores)
            if labeled
            else None
        ),
        confusion_matrix=matrix,
        human_review_count=human_review_count,
        human_review_rate=_safe_rate(
            human_review_count,
            len(cases),
        ),
        citation_evaluated_cases=len(reviewed_citations),
        citation_valid_cases=citation_valid,
        citation_valid_rate=_safe_rate(
            citation_valid,
            len(reviewed_citations),
        ),
        semantic_verdict_counts=semantic_counts,
        independent_explanation_reviewed=len(
            independent_reviews
        ),
        independent_explanation_supported=independent_supported,
        independent_explanation_support_rate=_safe_rate(
            independent_supported,
            len(independent_reviews),
        ),
    )
