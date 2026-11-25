"""Four-way ComplainSense experimental comparison.

Reuses the verified three-variant comparison and the same
detailed evaluation implementation for Gemini-only.

No data loading, model training, or API calls occur here.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.evaluation.comparison_runner import run_comparison
from src.evaluation.dataset_loader import EvaluationDataset
from src.evaluation.detailed_runner import (
    DetailedEvaluationReport,
    run_detailed_evaluation,
)
from src.pipeline.agent_schemas import ComplaintInput


Processor = Callable[[ComplaintInput], Any]

HYBRID_VARIANTS = (
    "non_agent_baseline",
    "full_agent",
    "no_retrieval",
)

FOUR_WAY_ORDER = (
    "gemini_only",
    *HYBRID_VARIANTS,
)


@dataclass(frozen=True)
class FourWayVariantReport:
    name: str
    evaluation: DetailedEvaluationReport


@dataclass(frozen=True)
class FourWayComparisonReport:
    variants: tuple[FourWayVariantReport, ...]
    complaint_ids: tuple[str, ...]


def run_four_way_comparison(
    dataset: EvaluationDataset,
    processors: Mapping[str, Processor],
) -> FourWayComparisonReport:
    """Run all four variants against identical complaint inputs."""

    if set(processors) != set(FOUR_WAY_ORDER):
        raise ValueError(
            "Exactly four processors are required: "
            + ", ".join(FOUR_WAY_ORDER)
        )

    # Reuse the already-tested three-way runner unchanged.
    hybrid_report = run_comparison(
        dataset,
        {
            name: processors[name]
            for name in HYBRID_VARIANTS
        },
    )

    expected_ids = hybrid_report.complaint_ids
    processed_ids: list[str] = []

    def recorded_gemini_processor(
        complaint: ComplaintInput,
    ) -> Any:
        if type(complaint) is not ComplaintInput:
            raise TypeError(
                "Processor input must be ComplaintInput."
            )

        processed_ids.append(complaint.complaint_id)

        return processors["gemini_only"](complaint)

    gemini_report = run_detailed_evaluation(
        dataset,
        recorded_gemini_processor,
    )

    if tuple(processed_ids) != expected_ids:
        raise RuntimeError(
            "Gemini-only input order differs from hybrid variants."
        )

    gemini_result_ids = tuple(
        record.complaint_id
        for record in gemini_report.routing_summary.records
    )

    if gemini_result_ids != expected_ids:
        raise RuntimeError(
            "Gemini-only output IDs differ from hybrid variants."
        )

    for record in gemini_report.routing_summary.records:
        if record.retrieval_attempts not in (None, 0):
            raise RuntimeError(
                "Gemini-only must not perform retrieval."
            )

    reports = [
        FourWayVariantReport(
            name="gemini_only",
            evaluation=gemini_report,
        )
    ]

    reports.extend(
        FourWayVariantReport(
            name=variant.config.name,
            evaluation=variant.evaluation,
        )
        for variant in hybrid_report.variants
    )

    assert tuple(
        report.name for report in reports
    ) == FOUR_WAY_ORDER

    return FourWayComparisonReport(
        variants=tuple(reports),
        complaint_ids=expected_ids,
    )
