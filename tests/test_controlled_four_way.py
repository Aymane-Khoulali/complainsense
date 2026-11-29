"""Offline tests for fail-closed four-way experiments."""

from types import SimpleNamespace

import pytest

from src.evaluation.controlled_four_way import (
    ControlledExperimentAborted,
    run_controlled_four_way_comparison,
)
from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.four_way_comparison import FOUR_WAY_ORDER
from src.llm.request_budget import RequestBudget
from src.pipeline.agent_schemas import ComplaintInput


def synthetic_dataset():
    complaint = ComplaintInput(
        complaint_id="SYNTH-CONTROLLED-001",
        complaint_text="A fictional unauthorized bank withdrawal.",
    )

    annotation = EvaluationAnnotation(
        complaint_id=complaint.complaint_id,
        source_label="banking",
        expected_decision="banking",
        supporting_evidence="fictional unauthorized bank withdrawal",
        annotation_reason="Synthetic test case.",
    )

    return EvaluationDataset(
        complaints=(complaint,),
        annotations=(annotation,),
    )


def successful_result():
    return SimpleNamespace(
        final_decision="ROUTE",
        recommended_category="banking",
        escalation_reason=None,
        agent_result=SimpleNamespace(
            tool_calls=0,
            retrieval_attempts=0,
            observations=[],
        ),
    )


def test_successful_comparison_is_accepted():
    budget = RequestBudget()
    counts = {name: 0 for name in FOUR_WAY_ORDER}

    def make_processor(name):
        def process(complaint):
            counts[name] += 1
            return successful_result()

        return process

    processors = {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }

    report = run_controlled_four_way_comparison(
        synthetic_dataset(),
        processors,
        budget,
    )

    assert len(report.variants) == 4
    assert all(count == 1 for count in counts.values())
    assert budget.aborted is False


def test_aborted_budget_rejects_comparison():
    budget = RequestBudget()
    counts = {name: 0 for name in FOUR_WAY_ORDER}

    def make_processor(name):
        def process(complaint):
            counts[name] += 1

            if name == "non_agent_baseline":
                budget.abort()

            return successful_result()

        return process

    processors = {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }

    with pytest.raises(
        ControlledExperimentAborted,
        match="budget was aborted",
    ):
        run_controlled_four_way_comparison(
            synthetic_dataset(),
            processors,
            budget,
        )

    assert budget.aborted is True

    # The first variant runs; later processors must not
    # perform additional underlying work.
    assert counts["non_agent_baseline"] == 1
    assert counts["full_agent"] == 0
    assert counts["no_retrieval"] == 0
    assert counts["gemini_only"] == 0


def test_preaborted_budget_rejected_without_processing():
    budget = RequestBudget()
    budget.abort()

    calls = []

    def process(complaint):
        calls.append(complaint.complaint_id)
        return successful_result()

    processors = {
        name: process
        for name in FOUR_WAY_ORDER
    }

    with pytest.raises(
        ControlledExperimentAborted,
        match="already aborted",
    ):
        run_controlled_four_way_comparison(
            synthetic_dataset(),
            processors,
            budget,
        )

    assert calls == []


def test_incorrect_processor_set_rejected():
    budget = RequestBudget()

    with pytest.raises(
        ValueError,
        match="Exactly four",
    ):
        run_controlled_four_way_comparison(
            synthetic_dataset(),
            {"gemini_only": lambda c: successful_result()},
            budget,
        )


def test_noncallable_processor_rejected():
    budget = RequestBudget()

    processors = {
        name: lambda c: successful_result()
        for name in FOUR_WAY_ORDER
    }

    processors["full_agent"] = None

    with pytest.raises(
        TypeError,
        match="must be callable",
    ):
        run_controlled_four_way_comparison(
            synthetic_dataset(),
            processors,
            budget,
        )
