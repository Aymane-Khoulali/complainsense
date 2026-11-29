"""Offline equivalence and safety tests for interleaved evaluation."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.evaluation.controlled_four_way import (
    ControlledExperimentAborted,
)
from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    run_four_way_comparison,
)
from src.evaluation.interleaved_four_way import (
    run_interleaved_four_way_comparison,
)
from src.llm.request_budget import RequestBudget
from src.pipeline.agent_schemas import ComplaintInput


CASES = (
    ("SYNTH-INT-001", "banking"),
    ("SYNTH-INT-002", "debt_collection"),
    ("SYNTH-INT-003", "credit_reporting"),
)


def synthetic_dataset():
    complaints = tuple(
        ComplaintInput(
            complaint_id=complaint_id,
            complaint_text=f"Fictional {category} complaint.",
        )
        for complaint_id, category in CASES
    )

    annotations = tuple(
        EvaluationAnnotation(
            complaint_id=complaint_id,
            source_label=category,
            expected_decision=category,
            supporting_evidence="Synthetic evidence.",
            annotation_reason="Offline integration test.",
        )
        for complaint_id, category in CASES
    )

    return EvaluationDataset(
        complaints=complaints,
        annotations=annotations,
    )


def result_for(complaint, *, retrieval_attempts=0):
    category = dict(CASES)[complaint.complaint_id]

    return SimpleNamespace(
        final_decision="ROUTE",
        recommended_category=category,
        escalation_reason=None,
        agent_result=SimpleNamespace(
            tool_calls=1 + retrieval_attempts,
            retrieval_attempts=retrieval_attempts,
            observations=[],
        ),
    )


def make_processors(execution_log):
    def make_processor(name):
        def process(complaint):
            execution_log.append(
                (complaint.complaint_id, name)
            )

            return result_for(
                complaint,
                retrieval_attempts=(
                    1 if name == "full_agent" else 0
                ),
            )

        return process

    return {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }


def test_interleaved_report_matches_fixed_order_report():
    dataset = synthetic_dataset()

    fixed_log = []
    interleaved_log = []

    fixed_report = run_four_way_comparison(
        dataset,
        make_processors(fixed_log),
    )

    interleaved_report = run_interleaved_four_way_comparison(
        dataset,
        make_processors(interleaved_log),
        RequestBudget(),
    )

    assert asdict(interleaved_report) == asdict(fixed_report)

    assert len(fixed_log) == 12
    assert len(interleaved_log) == 12

    assert fixed_log != interleaved_log


def test_interleaving_rotates_variant_order():
    log = []

    run_interleaved_four_way_comparison(
        synthetic_dataset(),
        make_processors(log),
        RequestBudget(),
    )

    for index, (complaint_id, _) in enumerate(CASES):
        actual = [
            name
            for observed_id, name in log
            if observed_id == complaint_id
        ]

        expected = (
            FOUR_WAY_ORDER[index:]
            + FOUR_WAY_ORDER[:index]
        )

        assert tuple(actual) == expected

    assert len(log) == 12
    assert len(set(log)) == 12


def test_budget_abort_rejects_and_skips_later_processors():
    budget = RequestBudget()
    log = []

    def make_processor(name):
        def process(complaint):
            log.append(
                (complaint.complaint_id, name)
            )

            if name == "gemini_only":
                budget.abort()

            return result_for(complaint)

        return process

    processors = {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }

    with pytest.raises(
        ControlledExperimentAborted,
        match="budget was aborted",
    ):
        run_interleaved_four_way_comparison(
            synthetic_dataset(),
            processors,
            budget,
        )

    assert budget.aborted is True
    assert log == [
        ("SYNTH-INT-001", "gemini_only")
    ]


def test_ordinary_exception_preserves_evaluation_fallback():
    dataset = synthetic_dataset()

    def make_processor(name):
        def process(complaint):
            if (
                name == "gemini_only"
                and complaint.complaint_id == "SYNTH-INT-002"
            ):
                raise ValueError("Synthetic processing failure")

            return result_for(
                complaint,
                retrieval_attempts=(
                    1 if name == "full_agent" else 0
                ),
            )

        return process

    processors = {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }

    fixed_report = run_four_way_comparison(
        dataset,
        processors,
    )

    interleaved_report = run_interleaved_four_way_comparison(
        dataset,
        processors,
        RequestBudget(),
    )

    assert asdict(interleaved_report) == asdict(fixed_report)

    gemini = interleaved_report.variants[0]

    assert gemini.name == "gemini_only"
    assert gemini.evaluation.routing_summary.human_review_count == 1

    failed_case = gemini.evaluation.detailed_cases[1]

    assert failed_case.predicted_category is None
    assert failed_case.final_decision == "HUMAN_REVIEW"


def test_preaborted_budget_rejected_before_processing():
    budget = RequestBudget()
    budget.abort()

    log = []

    with pytest.raises(
        ControlledExperimentAborted,
        match="already aborted",
    ):
        run_interleaved_four_way_comparison(
            synthetic_dataset(),
            make_processors(log),
            budget,
        )

    assert log == []


def test_duplicate_complaint_ids_rejected():
    original = synthetic_dataset()

    duplicate = EvaluationDataset(
        complaints=(
            original.complaints[0],
            original.complaints[0],
        ),
        annotations=(
            original.annotations[0],
            original.annotations[0],
        ),
    )

    with pytest.raises(ValueError, match="duplicate"):
        run_interleaved_four_way_comparison(
            duplicate,
            make_processors([]),
            RequestBudget(),
        )


def test_forbidden_retrieval_rejected():
    processors = make_processors([])

    def invalid_no_retrieval(complaint):
        return result_for(
            complaint,
            retrieval_attempts=1,
        )

    processors["no_retrieval"] = invalid_no_retrieval

    with pytest.raises(
        RuntimeError,
        match="Retrieval occurred",
    ):
        run_interleaved_four_way_comparison(
            synthetic_dataset(),
            processors,
            RequestBudget(),
        )


def test_missing_variant_rejected():
    processors = make_processors([])
    processors.pop("gemini_only")

    with pytest.raises(ValueError, match="Exactly four"):
        run_interleaved_four_way_comparison(
            synthetic_dataset(),
            processors,
            RequestBudget(),
        )
