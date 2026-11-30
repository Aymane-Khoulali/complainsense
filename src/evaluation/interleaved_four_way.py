"""Interleaved, fail-closed four-way ComplainSense evaluation.

Executes each real processor exactly once per complaint while
rotating variant order. Reuses the existing detailed evaluator
to calculate metrics from captured results without additional
model or API inference.
"""

from collections.abc import Mapping
from typing import Any

from src.evaluation.controlled_four_way import (
    ControlledExperimentAborted,
)
from src.evaluation.dataset_loader import EvaluationDataset
from src.evaluation.detailed_runner import run_detailed_evaluation
from src.evaluation.execution_journal import JournalIntegrityError
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    FourWayComparisonReport,
    FourWayVariantReport,
)
from src.llm.request_budget import RequestBudget
from src.pipeline.agent_schemas import ComplaintInput


def run_interleaved_four_way_comparison(
    dataset: EvaluationDataset,
    processors: Mapping[str, Any],
    request_budget: RequestBudget,
) -> FourWayComparisonReport:
    """Execute in rotated order, then score cached results.

    API request budgeting must be configured separately on the
    shared GeminiClient using this same request_budget object.
    """

    if set(processors) != set(FOUR_WAY_ORDER):
        raise ValueError(
            "Exactly four experimental processors are required."
        )

    for name in FOUR_WAY_ORDER:
        if not callable(processors[name]):
            raise TypeError(
                f"Processor {name} must be callable."
            )

    complaint_ids = tuple(
        complaint.complaint_id
        for complaint in dataset.complaints
    )

    if len(complaint_ids) != len(set(complaint_ids)):
        raise ValueError(
            "Comparison dataset contains duplicate complaint IDs."
        )

    if request_budget.aborted:
        raise ControlledExperimentAborted(
            "Experiment rejected: request budget already aborted."
        )

    # Store results and ordinary processing exceptions separately.
    # Ground-truth annotations are never passed to processors.
    results: dict[tuple[str, str], Any] = {}
    failures: dict[tuple[str, str], Exception] = {}
    execution_order: list[tuple[str, str]] = []

    def ensure_active() -> None:
        if request_budget.aborted:
            raise ControlledExperimentAborted(
                "Experiment rejected because the shared "
                "request budget was aborted."
            )

    # Phase 1: execute each real processor exactly once.
    for case_index, complaint in enumerate(dataset.complaints):
        rotated = (
            FOUR_WAY_ORDER[case_index % len(FOUR_WAY_ORDER):]
            + FOUR_WAY_ORDER[:case_index % len(FOUR_WAY_ORDER)]
        )

        for name in rotated:
            ensure_active()

            if type(complaint) is not ComplaintInput:
                raise TypeError(
                    "Processor input must be ComplaintInput."
                )

            key = (name, complaint.complaint_id)

            if key in results or key in failures:
                raise RuntimeError(
                    "Duplicate processor execution detected."
                )

            execution_order.append(key)

            try:
                results[key] = processors[name](complaint)
            except JournalIntegrityError as exc:
                raise ControlledExperimentAborted(
                    "Experiment rejected: journal integrity failure."
                ) from exc
            except Exception as exc:
                # Preserve normal evaluator exception behavior,
                # but never accept an API-budget-aborted run.
                ensure_active()
                failures[key] = exc

            ensure_active()

    expected_executions = (
        len(dataset.complaints) * len(FOUR_WAY_ORDER)
    )

    if len(execution_order) != expected_executions:
        raise ControlledExperimentAborted(
            "Incomplete interleaved processor execution."
        )

    ensure_active()

    # Phase 2: reuse original evaluation and metric calculations.
    # Replay never calls the original inference processors.
    reports = []

    for name in FOUR_WAY_ORDER:
        replayed_ids = []

        def replay(complaint: ComplaintInput):
            ensure_active()

            replayed_ids.append(complaint.complaint_id)

            key = (name, complaint.complaint_id)

            if key in failures:
                raise failures[key]

            return results[key]

        evaluation = run_detailed_evaluation(
            dataset,
            replay,
        )

        ensure_active()

        if tuple(replayed_ids) != complaint_ids:
            raise RuntimeError(
                f"Input mismatch for variant {name}."
            )

        result_ids = tuple(
            record.complaint_id
            for record in evaluation.routing_summary.records
        )

        if result_ids != complaint_ids:
            raise RuntimeError(
                f"Output mismatch for variant {name}."
            )

        if name in (
            "gemini_only",
            "non_agent_baseline",
            "no_retrieval",
        ):
            for record in evaluation.routing_summary.records:
                if record.retrieval_attempts not in (None, 0):
                    raise RuntimeError(
                        f"Retrieval occurred in forbidden variant: {name}."
                    )

        reports.append(
            FourWayVariantReport(
                name=name,
                evaluation=evaluation,
            )
        )

    ensure_active()

    return FourWayComparisonReport(
        variants=tuple(reports),
        complaint_ids=complaint_ids,
    )
