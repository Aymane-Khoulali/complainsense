"""Comparative evaluation of predefined ComplainSense variants.

All variants receive the same complaint inputs and annotations.

Processors are supplied by the caller. This module does not
load models, call Gemini, or access evaluation files.

Use synthetic development data until the final evaluation
protocol and integrated models are approved.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.evaluation.dataset_loader import EvaluationDataset
from src.evaluation.detailed_runner import (
    DetailedEvaluationReport,
    run_detailed_evaluation,
)
from src.evaluation.experiment_config import (
    ExperimentConfig,
    VariantName,
    standard_experiment_configs,
)
from src.pipeline.agent_schemas import ComplaintInput


Processor = Callable[[ComplaintInput], Any]


@dataclass(frozen=True)
class VariantReport:
    config: ExperimentConfig
    evaluation: DetailedEvaluationReport


@dataclass(frozen=True)
class ComparisonReport:
    variants: tuple[VariantReport, ...]
    complaint_ids: tuple[str, ...]


def run_comparison(
    dataset: EvaluationDataset,
    processors: Mapping[VariantName, Processor],
) -> ComparisonReport:
    """Evaluate all standard variants under common scoring."""

    configs = standard_experiment_configs()
    expected_names = {config.name for config in configs}

    if set(processors) != expected_names:
        raise ValueError(
            "Processors must be supplied for exactly "
            "the three standard experiment variants."
        )

    complaint_ids = tuple(
        complaint.complaint_id
        for complaint in dataset.complaints
    )

    if len(complaint_ids) != len(set(complaint_ids)):
        raise ValueError(
            "Comparison dataset contains duplicate complaint IDs."
        )

    variant_reports = []

    for config in configs:
        processor = processors[config.name]

        processed_ids = []

        def recorded_processor(
            complaint: ComplaintInput,
        ) -> Any:
            processed_ids.append(complaint.complaint_id)

            if type(complaint) is not ComplaintInput:
                raise TypeError(
                    "Processor input must be ComplaintInput."
                )

            return processor(complaint)

        report = run_detailed_evaluation(
            dataset,
            recorded_processor,
        )

        if tuple(processed_ids) != complaint_ids:
            raise RuntimeError(
                f"Input mismatch for variant {config.name}."
            )

        result_ids = tuple(
            record.complaint_id
            for record in report.routing_summary.records
        )

        if result_ids != complaint_ids:
            raise RuntimeError(
                f"Output mismatch for variant {config.name}."
            )

        if not config.use_retrieval:
            for record in report.routing_summary.records:
                if record.retrieval_attempts not in (None, 0):
                    raise RuntimeError(
                        "Retrieval occurred in a variant "
                        f"that forbids retrieval: {config.name}."
                    )

        variant_reports.append(
            VariantReport(
                config=config,
                evaluation=report,
            )
        )

    return ComparisonReport(
        variants=tuple(variant_reports),
        complaint_ids=complaint_ids,
    )
