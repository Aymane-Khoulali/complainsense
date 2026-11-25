"""Synthetic tests for failure-aware reporting."""

from types import SimpleNamespace

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.detailed_runner import run_detailed_evaluation
from src.evaluation.error_analysis import (
    analyze_evaluation,
    is_processing_failure,
)
from src.pipeline.agent_schemas import ComplaintInput


def make_dataset(decisions):
    complaints = []
    annotations = []

    for number, decision in enumerate(decisions, start=1):
        complaint_id = f"SYNTH-AUDIT-{number:03d}"

        complaints.append(
            ComplaintInput(
                complaint_id=complaint_id,
                complaint_text="A completely fictional complaint.",
            )
        )

        annotations.append(
            EvaluationAnnotation(
                complaint_id=complaint_id,
                source_label="synthetic",
                expected_decision=decision,
                supporting_evidence="Fictional evidence.",
                annotation_reason="Synthetic evaluation.",
            )
        )

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )


def result(
    decision,
    category="banking",
    reason=None,
    spans=True,
):
    return SimpleNamespace(
        final_decision=decision,
        recommended_category=category,
        escalation_reason=reason,
        agent_result=None,
        pipeline_result=SimpleNamespace(
            recommended_category=category,
            classification=None,
            explanation=SimpleNamespace(
                evidence_spans_valid=spans
            ),
            verification=SimpleNamespace(
                verdict="SUPPORTED"
            ),
        ),
    )


def test_recognizes_technical_failures():
    assert is_processing_failure(
        "Pipeline failure at explanation: RuntimeError"
    )
    assert is_processing_failure(
        "Evaluation processing failed: ValueError"
    )
    assert not is_processing_failure(
        "Routing policy gates not satisfied: confidence_sufficient"
    )


def test_failure_matching_human_review_is_not_success():
    dataset = make_dataset(["human_review"])

    def broken_processor(complaint):
        raise RuntimeError("Synthetic technical failure")

    detailed = run_detailed_evaluation(
        dataset,
        broken_processor,
    )
    audit = analyze_evaluation(detailed)

    assert audit.raw_correct_cases == 1
    assert audit.nonfailure_correct_cases == 0
    assert audit.processing_failures == 1
    assert audit.failure_adjusted_accuracy == 0.0


def test_correct_human_review_without_failure():
    dataset = make_dataset(["human_review"])

    detailed = run_detailed_evaluation(
        dataset,
        lambda complaint: result(
            "HUMAN_REVIEW",
            reason="Routing policy gates not satisfied",
        ),
    )
    audit = analyze_evaluation(detailed)

    assert audit.matched_human_reviews == 1
    assert audit.processing_failures == 0
    assert audit.failure_adjusted_accuracy == 1.0


def test_unnecessary_review_detected():
    dataset = make_dataset(["banking"])

    detailed = run_detailed_evaluation(
        dataset,
        lambda complaint: result(
            "HUMAN_REVIEW",
            reason="Automatic routing disabled",
        ),
    )
    audit = analyze_evaluation(detailed)

    assert audit.unnecessary_human_reviews == 1
    assert audit.nonfailure_correct_cases == 0


def test_wrong_route_and_invalid_evidence():
    dataset = make_dataset(["credit_reporting"])

    detailed = run_detailed_evaluation(
        dataset,
        lambda complaint: result(
            "ROUTE",
            category="banking",
            spans=False,
        ),
    )
    audit = analyze_evaluation(detailed)

    assert audit.incorrect_routes == 1
    assert audit.incorrect_category_predictions == 1
    assert audit.invalid_citation_cases == 1


def test_multiple_cases_have_separate_outcomes():
    dataset = make_dataset([
        "banking",
        "human_review",
        "debt_collection",
    ])

    outputs = iter([
        result("ROUTE", category="banking"),
        result(
            "HUMAN_REVIEW",
            reason="Routing policy gates not satisfied",
        ),
        result(
            "HUMAN_REVIEW",
            reason="Automatic routing disabled",
        ),
    ])

    detailed = run_detailed_evaluation(
        dataset,
        lambda complaint: next(outputs),
    )
    audit = analyze_evaluation(detailed)

    assert audit.total_cases == 3
    assert audit.outcome_counts == {
        "correct_route": 1,
        "matched_human_review": 1,
        "unnecessary_human_review": 1,
    }
    assert audit.failure_adjusted_accuracy == pytest.approx(2 / 3)
