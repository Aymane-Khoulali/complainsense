"""Failure-aware reporting for ComplainSense four-way comparisons.

Consumes existing evaluation results without rerunning inference,
changing model predictions, or accessing evaluation datasets.
"""

from typing import Any

from src.evaluation.error_analysis import analyze_evaluation
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    FourWayComparisonReport,
)


def build_failure_aware_four_way_summary(
    report: FourWayComparisonReport,
) -> dict[str, Any]:
    """Summarize raw and failure-adjusted results for all variants."""

    variants = {
        variant.name: variant
        for variant in report.variants
    }

    if len(report.variants) != len(FOUR_WAY_ORDER):
        raise ValueError("Expected exactly four variant reports.")

    if set(variants) != set(FOUR_WAY_ORDER):
        raise ValueError("Four-way report has missing or extra variants.")

    expected_total = len(report.complaint_ids)

    summary = {
        "report_type": "failure_aware_four_way_comparison",
        "total_complaints": expected_total,
        "variant_order": list(FOUR_WAY_ORDER),
        "variants": {},
    }

    for name in FOUR_WAY_ORDER:
        evaluation = variants[name].evaluation

        audit = analyze_evaluation(evaluation)

        if audit.total_cases != expected_total:
            raise ValueError(
                f"Inconsistent case count for {name}."
            )

        summary["variants"][name] = {
            "total_cases": audit.total_cases,
            "raw_correct_cases": audit.raw_correct_cases,
            "nonfailure_correct_cases": (
                audit.nonfailure_correct_cases
            ),
            "raw_routing_accuracy": (
                audit.raw_routing_accuracy
            ),
            "failure_adjusted_accuracy": (
                audit.failure_adjusted_accuracy
            ),
            "processing_failures": audit.processing_failures,
            "human_review_count": audit.human_review_count,
            "matched_human_reviews": (
                audit.matched_human_reviews
            ),
            "unnecessary_human_reviews": (
                audit.unnecessary_human_reviews
            ),
            "incorrect_routes": audit.incorrect_routes,
            "outcome_counts": dict(audit.outcome_counts),
        }

    return summary
