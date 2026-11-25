"""Tests for the ComplainSense comparison runner.

All inputs are synthetic and all processors are simulated.
"""

from types import SimpleNamespace

import pytest

from src.evaluation.comparison_runner import run_comparison
from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.pipeline.agent_schemas import ComplaintInput


def synthetic_dataset():
    complaints = (
        ComplaintInput(
            complaint_id="SYNTH-COMP-001",
            complaint_text="A fictional unauthorized bank payment.",
        ),
        ComplaintInput(
            complaint_id="SYNTH-COMP-002",
            complaint_text="A fictional debt collection dispute.",
        ),
    )

    annotations = (
        EvaluationAnnotation(
            complaint_id=complaints[0].complaint_id,
            source_label="banking",
            expected_decision="banking",
            supporting_evidence="Fictional evidence.",
            annotation_reason="Synthetic classification.",
        ),
        EvaluationAnnotation(
            complaint_id=complaints[1].complaint_id,
            source_label="debt_collection",
            expected_decision="debt_collection",
            supporting_evidence="Fictional evidence.",
            annotation_reason="Synthetic classification.",
        ),
    )

    return EvaluationDataset(
        complaints=complaints,
        annotations=annotations,
    )


def make_processor(
    seen,
    *,
    retrievals=0,
    agent=True,
):
    def process(complaint):
        seen.append(complaint.complaint_id)

        category = (
            "banking"
            if complaint.complaint_id.endswith("001")
            else "debt_collection"
        )

        agent_result = (
            SimpleNamespace(
                tool_calls=1 + retrievals,
                retrieval_attempts=retrievals,
                observations=[],
            )
            if agent
            else None
        )

        return SimpleNamespace(
            final_decision="ROUTE",
            recommended_category=category,
            escalation_reason=None,
            agent_result=agent_result,
        )

    return process


def test_all_variants_use_identical_inputs():
    dataset = synthetic_dataset()

    seen = {
        "non_agent_baseline": [],
        "full_agent": [],
        "no_retrieval": [],
    }

    processors = {
        "non_agent_baseline": make_processor(
            seen["non_agent_baseline"],
            agent=False,
        ),
        "full_agent": make_processor(
            seen["full_agent"],
            retrievals=1,
        ),
        "no_retrieval": make_processor(
            seen["no_retrieval"],
        ),
    }

    comparison = run_comparison(dataset, processors)

    expected_ids = (
        "SYNTH-COMP-001",
        "SYNTH-COMP-002",
    )

    assert comparison.complaint_ids == expected_ids

    for name in seen:
        assert tuple(seen[name]) == expected_ids

    assert len(comparison.variants) == 3


def test_all_variants_use_same_scoring():
    dataset = synthetic_dataset()

    processors = {
        "non_agent_baseline": make_processor([], agent=False),
        "full_agent": make_processor([], retrievals=1),
        "no_retrieval": make_processor([]),
    }

    comparison = run_comparison(dataset, processors)

    for variant in comparison.variants:
        summary = variant.evaluation.routing_summary

        assert summary.total_cases == 2
        assert summary.correct_cases == 2
        assert summary.accuracy == 1.0


def test_forbidden_retrieval_detected():
    dataset = synthetic_dataset()

    processors = {
        "non_agent_baseline": make_processor([], agent=False),
        "full_agent": make_processor([], retrievals=1),
        "no_retrieval": make_processor([], retrievals=1),
    }

    with pytest.raises(RuntimeError, match="Retrieval occurred"):
        run_comparison(dataset, processors)


def test_missing_variant_rejected():
    dataset = synthetic_dataset()

    processors = {
        "full_agent": make_processor([], retrievals=1),
    }

    with pytest.raises(ValueError, match="exactly"):
        run_comparison(dataset, processors)


def test_identical_variant_order():
    dataset = synthetic_dataset()

    processors = {
        "no_retrieval": make_processor([]),
        "full_agent": make_processor([], retrievals=1),
        "non_agent_baseline": make_processor([], agent=False),
    }

    comparison = run_comparison(dataset, processors)

    assert [
        variant.config.name
        for variant in comparison.variants
    ] == [
        "non_agent_baseline",
        "full_agent",
        "no_retrieval",
    ]
