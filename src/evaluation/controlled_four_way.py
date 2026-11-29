"""Fail-closed wrapper for controlled four-way experiments.

Ordinary evaluation retains its HUMAN_REVIEW fallback behavior.
This module rejects comparisons interrupted by a shared API
request-budget abort.
"""

from collections.abc import Mapping
from typing import Any

from src.evaluation.dataset_loader import EvaluationDataset
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    FourWayComparisonReport,
    run_four_way_comparison,
)
from src.llm.request_budget import RequestBudget
from src.pipeline.agent_schemas import ComplaintInput


class ControlledExperimentAborted(RuntimeError):
    """Experiment cannot be accepted as a valid comparison."""


def run_controlled_four_way_comparison(
    dataset: EvaluationDataset,
    processors: Mapping[str, Any],
    request_budget: RequestBudget,
) -> FourWayComparisonReport:
    """Run a comparison only if its shared budget stays active.

    Every processor is monitored before and after execution.
    The underlying evaluator may swallow individual errors,
    so a final budget check is mandatory.
    """

    if set(processors) != set(FOUR_WAY_ORDER):
        raise ValueError(
            "Exactly four experimental processors are required."
        )

    if request_budget.aborted:
        raise ControlledExperimentAborted(
            "Experiment rejected: request budget already aborted."
        )

    expected_cases = len(dataset.complaints)

    invocation_counts = {
        name: 0
        for name in FOUR_WAY_ORDER
    }

    completion_counts = {
        name: 0
        for name in FOUR_WAY_ORDER
    }

    def wrap_processor(name, original):
        if not callable(original):
            raise TypeError(
                f"Processor {name} must be callable."
            )

        def monitored(complaint: ComplaintInput):
            if request_budget.aborted:
                raise ControlledExperimentAborted(
                    "Experiment interrupted by API request-budget abort."
                )

            invocation_counts[name] += 1

            try:
                result = original(complaint)
            except Exception:
                if request_budget.aborted:
                    raise ControlledExperimentAborted(
                        "Experiment interrupted by API request-budget abort."
                    ) from None
                raise

            if request_budget.aborted:
                raise ControlledExperimentAborted(
                    "Experiment interrupted by API request-budget abort."
                )

            completion_counts[name] += 1
            return result

        return monitored

    monitored_processors = {
        name: wrap_processor(name, processors[name])
        for name in FOUR_WAY_ORDER
    }

    # Existing evaluation intentionally handles some exceptions
    # as HUMAN_REVIEW. Therefore, we must inspect the budget
    # after the comparison, regardless of the produced report.
    try:
        report = run_four_way_comparison(
            dataset,
            monitored_processors,
        )
    except Exception as exc:
        if request_budget.aborted:
            raise ControlledExperimentAborted(
                "Experiment rejected because the shared "
                "request budget was aborted."
            ) from exc
        raise

    if request_budget.aborted:
        raise ControlledExperimentAborted(
            "Experiment rejected because the shared "
            "request budget was aborted."
        )

    for name in FOUR_WAY_ORDER:
        if (
            invocation_counts[name] != expected_cases
            or completion_counts[name] != expected_cases
        ):
            raise ControlledExperimentAborted(
                f"Incomplete processor execution for {name}: "
                f"{completion_counts[name]}/{expected_cases} completed."
            )

    return report
