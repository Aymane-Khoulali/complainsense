"""Synthetic tests for four-way failure-aware reporting.

No Gemini API calls, trained models, or final evaluation data.
"""

import json
from types import SimpleNamespace

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.failure_aware_reporting import (
    build_failure_aware_four_way_summary,
)
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    run_four_way_comparison,
)
from src.pipeline.agent_schemas import ComplaintInput


def make_dataset():
    cases = (
        ("SYNTH-REVIEW", "human_review"),
        ("SYNTH-BANK", "banking"),
    )

    complaints = tuple(
        ComplaintInput(
            complaint_id=case_id,
            complaint_text=f"Synthetic complaint {case_id}.",
        )
        for case_id, _ in cases
    )

    annotations = tuple(
        EvaluationAnnotation(
            complaint_id=case_id,
            source_label="synthetic",
            expected_decision=expected,
            supporting_evidence="synthetic",
            annotation_reason="synthetic",
        )
        for case_id, expected in cases
    )

    return EvaluationDataset(
        complaints=complaints,
        annotations=annotations,
    )


def normal_processor(complaint):
    if complaint.complaint_id == "SYNTH-REVIEW":
        return SimpleNamespace(
            final_decision="HUMAN_REVIEW",
            escalation_reason="Safety policy",
            agent_result=None,
            pipeline_result=None,
        )

    return SimpleNamespace(
        final_decision="ROUTE",
        escalation_reason=None,
        agent_result=None,
        pipeline_result=SimpleNamespace(
            recommended_category="banking",
        ),
    )


def failing_gemini_processor(complaint):
    if complaint.complaint_id == "SYNTH-REVIEW":
        raise RuntimeError("Synthetic technical failure")

    return normal_processor(complaint)


def test_failure_adjustment_applies_to_all_four_variants():
    dataset = make_dataset()

    processors = {
        name: normal_processor
        for name in FOUR_WAY_ORDER
    }

    processors["gemini_only"] = failing_gemini_processor

    report = run_four_way_comparison(dataset, processors)

    summary = build_failure_aware_four_way_summary(report)

    assert summary["total_complaints"] == 2
    assert summary["variant_order"] == list(FOUR_WAY_ORDER)
    assert set(summary["variants"]) == set(FOUR_WAY_ORDER)

    gemini = summary["variants"]["gemini_only"]

    assert gemini["raw_correct_cases"] == 2
    assert gemini["nonfailure_correct_cases"] == 1
    assert gemini["raw_routing_accuracy"] == pytest.approx(1.0)
    assert gemini["failure_adjusted_accuracy"] == pytest.approx(0.5)
    assert gemini["processing_failures"] == 1
    assert gemini["matched_human_reviews"] == 0

    for name in FOUR_WAY_ORDER:
        if name == "gemini_only":
            continue

        variant = summary["variants"][name]

        assert variant["raw_correct_cases"] == 2
        assert variant["nonfailure_correct_cases"] == 2
        assert variant["failure_adjusted_accuracy"] == 1.0
        assert variant["processing_failures"] == 0
        assert variant["matched_human_reviews"] == 1

    # Ready for lossless JSON serialization.
    json.dumps(summary, allow_nan=False)


def test_missing_architecture_is_rejected():
    dataset = make_dataset()

    processors = {
        name: normal_processor
        for name in FOUR_WAY_ORDER
    }

    report = run_four_way_comparison(dataset, processors)

    incomplete = SimpleNamespace(
        complaint_ids=report.complaint_ids,
        variants=report.variants[:-1],
    )

    with pytest.raises(ValueError):
        build_failure_aware_four_way_summary(incomplete)
