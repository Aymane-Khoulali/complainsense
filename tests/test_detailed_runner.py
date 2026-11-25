"""Tests for combined ComplainSense evaluation reporting.

All complaints and processor outputs are synthetic.
No live Gemini requests or held-out evaluation data.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.detailed_runner import run_detailed_evaluation
from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
)


def make_dataset(expected_decisions):
    complaints = []
    annotations = []

    for index, expected in enumerate(expected_decisions, start=1):
        complaint_id = f"SYNTH-{index:03d}"

        complaints.append(
            ComplaintInput(
                complaint_id=complaint_id,
                complaint_text=f"Synthetic complaint {index}.",
            )
        )

        annotations.append(
            EvaluationAnnotation(
                complaint_id=complaint_id,
                source_label="synthetic",
                expected_decision=expected,
                supporting_evidence="Synthetic evidence",
                annotation_reason="Synthetic annotation",
            )
        )

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )


def classification(category="banking"):
    probabilities = {
        "banking": 0.04,
        "credit_reporting": 0.04,
        "debt_collection": 0.04,
    }
    probabilities[category] = 0.92

    return ClassificationResult(
        predicted_category=category,
        class_probabilities=probabilities,
        confidence=0.92,
        influential_features=[],
    )


def make_result(
    category="banking",
    decision="HUMAN_REVIEW",
    spans=True,
    semantic="SUPPORTED",
):
    return SimpleNamespace(
        final_decision=decision,
        escalation_reason=(
            "Automatic routing disabled"
            if decision == "HUMAN_REVIEW"
            else None
        ),
        agent_result=SimpleNamespace(
            tool_calls=2,
            retrieval_attempts=1,
            observations=[
                {
                    "tool": "classify_complaint",
                    "result": classification(category).model_dump(),
                }
            ],
        ),
        pipeline_result=SimpleNamespace(
            recommended_category=category,
            classification=classification(category),
            explanation=SimpleNamespace(
                evidence_spans_valid=spans,
            ),
            verification=SimpleNamespace(
                verdict=semantic,
            ),
        ),
    )


def test_classifier_prediction_preserved_during_review():
    dataset = make_dataset(["banking"])

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: make_result(),
    )

    assert report.routing_summary.accuracy == 0.0
    assert report.detailed_metrics.category_accuracy == 1.0
    assert report.detailed_metrics.human_review_rate == 1.0


def test_processor_called_exactly_once_per_complaint():
    dataset = make_dataset(
        ["banking", "credit_reporting", "debt_collection"]
    )

    outputs = iter([
        make_result("banking"),
        make_result("credit_reporting"),
        make_result("debt_collection"),
    ])

    processor = MagicMock(side_effect=lambda _: next(outputs))

    report = run_detailed_evaluation(dataset, processor)

    assert processor.call_count == 3
    assert report.detailed_metrics.category_accuracy == 1.0


def test_mixed_category_predictions():
    dataset = make_dataset(
        ["banking", "credit_reporting", "debt_collection"]
    )

    outputs = iter([
        make_result("banking"),
        make_result("banking"),
        make_result("debt_collection"),
    ])

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: next(outputs),
    )

    assert report.detailed_metrics.category_accuracy == pytest.approx(
        2 / 3
    )
    assert (
        report.detailed_metrics.confusion_matrix[
            "credit_reporting"
        ]["banking"]
        == 1
    )


def test_source_span_metrics():
    dataset = make_dataset(["banking", "banking"])

    outputs = iter([
        make_result(spans=True),
        make_result(spans=False),
    ])

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: next(outputs),
    )

    assert report.detailed_metrics.citation_evaluated_cases == 2
    assert report.detailed_metrics.citation_valid_rate == 0.5


def test_semantic_verdict_metrics():
    dataset = make_dataset(["banking", "banking"])

    outputs = iter([
        make_result(semantic="SUPPORTED"),
        make_result(semantic="CONTRADICTED"),
    ])

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: next(outputs),
    )

    assert report.detailed_metrics.semantic_verdict_counts == {
        "SUPPORTED": 1,
        "CONTRADICTED": 1,
    }


def test_independent_support_remains_unset():
    dataset = make_dataset(["banking"])

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: make_result(),
    )

    assert (
        report.detailed_metrics.independent_explanation_reviewed
        == 0
    )
    assert (
        report.detailed_metrics.independent_explanation_support_rate
        is None
    )


def test_processor_exception_records_missing_prediction():
    dataset = make_dataset(["banking"])

    def failing_processor(complaint):
        raise RuntimeError("Synthetic failure")

    report = run_detailed_evaluation(
        dataset,
        failing_processor,
    )

    assert report.routing_summary.human_review_count == 1
    assert report.detailed_metrics.available_category_predictions == 0
    assert report.detailed_metrics.category_accuracy == 0.0


def test_missing_classification_remains_missing():
    dataset = make_dataset(["banking"])

    processor = lambda complaint: SimpleNamespace(
        final_decision="HUMAN_REVIEW",
        escalation_reason="No classifier result",
        agent_result=None,
        pipeline_result=None,
    )

    report = run_detailed_evaluation(dataset, processor)

    assert report.detailed_metrics.available_category_predictions == 0
    assert report.detailed_metrics.category_prediction_coverage == 0.0


def test_agent_observation_classification_fallback():
    dataset = make_dataset(["banking"])

    result = make_result()

    result.pipeline_result = None

    report = run_detailed_evaluation(
        dataset,
        lambda complaint: result,
    )

    assert report.detailed_metrics.category_accuracy == 1.0
    assert report.detailed_metrics.available_category_predictions == 1


def test_expected_labels_not_exposed():
    dataset = make_dataset(["credit_reporting"])

    processor = MagicMock(
        return_value=make_result("credit_reporting")
    )

    run_detailed_evaluation(dataset, processor)

    argument = processor.call_args.args[0]

    assert isinstance(argument, ComplaintInput)
    assert set(argument.model_dump()) == {
        "complaint_id",
        "complaint_text",
    }
