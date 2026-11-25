"""Detailed evaluation tests for the Gemini-only baseline.

All cases are fictional. No real Gemini calls or held-out data.
"""

from unittest.mock import Mock

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.detailed_runner import run_detailed_evaluation
from src.evaluation.error_analysis import analyze_evaluation
from src.llm.gemini_only_baseline import GeminiOnlyBaseline
from src.pipeline.agent_schemas import ComplaintInput


def make_dataset(labels):
    complaints = []
    annotations = []

    for index, label in enumerate(labels, start=1):
        complaint_id = f"SYNTH-ONLY-EVAL-{index:03d}"

        complaints.append(
            ComplaintInput(
                complaint_id=complaint_id,
                complaint_text=(
                    f"Fictional consumer complaint number {index}."
                ),
            )
        )

        annotations.append(
            EvaluationAnnotation(
                complaint_id=complaint_id,
                source_label="synthetic",
                expected_decision=label,
                supporting_evidence="Fictional supporting text",
                annotation_reason="Synthetic reference decision",
            )
        )

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )


def baseline_with_responses(*responses):
    client = Mock()
    client.generate_structured.side_effect = list(responses)
    return GeminiOnlyBaseline(client), client


def test_detailed_runner_records_gemini_category():
    dataset = make_dataset(["banking"])
    baseline, client = baseline_with_responses(
        {"category": "banking"}
    )

    report = run_detailed_evaluation(dataset, baseline.run)

    assert report.routing_summary.accuracy == 1.0
    assert report.detailed_metrics.category_accuracy == 1.0
    assert report.detailed_metrics.available_category_predictions == 1
    assert report.detailed_cases[0].predicted_category == "banking"
    client.generate_structured.assert_called_once()


def test_gemini_abstention_has_no_category():
    dataset = make_dataset(["human_review"])
    baseline, _ = baseline_with_responses(
        {"category": "human_review"}
    )

    report = run_detailed_evaluation(dataset, baseline.run)

    assert report.routing_summary.accuracy == 1.0
    assert report.routing_summary.human_review_count == 1
    assert report.detailed_cases[0].predicted_category is None
    assert report.detailed_metrics.available_category_predictions == 0
    assert report.detailed_metrics.category_accuracy is None

    audit = analyze_evaluation(report)
    assert audit.matched_human_reviews == 1
    assert audit.processing_failures == 0


def test_abstention_on_labeled_case_reduces_coverage():
    dataset = make_dataset(["credit_reporting"])
    baseline, _ = baseline_with_responses(
        {"category": "human_review"}
    )

    report = run_detailed_evaluation(dataset, baseline.run)

    assert report.detailed_metrics.category_prediction_coverage == 0.0
    assert report.detailed_metrics.category_accuracy == 0.0
    assert report.detailed_metrics.macro_f1 == 0.0

    audit = analyze_evaluation(report)
    assert audit.unnecessary_human_reviews == 1


def test_api_failure_not_counted_as_successful_review():
    dataset = make_dataset(["human_review"])
    baseline, _ = baseline_with_responses(
        RuntimeError("Synthetic Gemini API failure")
    )

    report = run_detailed_evaluation(dataset, baseline.run)
    audit = analyze_evaluation(report)

    assert report.routing_summary.accuracy == 1.0
    assert audit.processing_failures == 1
    assert audit.matched_human_reviews == 0
    assert audit.nonfailure_correct_cases == 0
    assert audit.failure_adjusted_accuracy == 0.0


def test_mixed_cases_and_unavailable_explanation_metrics():
    dataset = make_dataset([
        "banking",
        "human_review",
        "credit_reporting",
    ])

    baseline, client = baseline_with_responses(
        {"category": "banking"},
        {"category": "human_review"},
        RuntimeError("Synthetic outage"),
    )

    report = run_detailed_evaluation(dataset, baseline.run)
    metrics = report.detailed_metrics
    audit = analyze_evaluation(report)

    assert metrics.total_cases == 3
    assert metrics.labeled_category_cases == 2
    assert metrics.available_category_predictions == 1
    assert metrics.category_prediction_coverage == pytest.approx(0.5)
    assert metrics.category_accuracy == pytest.approx(0.5)
    assert metrics.human_review_rate == pytest.approx(2 / 3)

    assert metrics.citation_evaluated_cases == 0
    assert metrics.citation_valid_rate is None
    assert metrics.semantic_verdict_counts == {}
    assert metrics.independent_explanation_support_rate is None

    assert audit.processing_failures == 1
    assert audit.matched_human_reviews == 1
    assert audit.failure_adjusted_accuracy == pytest.approx(2 / 3)

    assert client.generate_structured.call_count == 3
