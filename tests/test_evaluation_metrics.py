"""Tests for ComplainSense detailed evaluation metrics.

Uses synthetic cases only. No API calls or held-out data.
"""

import pytest

from src.evaluation.metrics import (
    DetailedEvaluationCase,
    calculate_detailed_metrics,
)


def make_case(
    complaint_id="SYNTH-001",
    expected="banking",
    predicted="banking",
    decision="HUMAN_REVIEW",
    spans=None,
    semantic=None,
    independent=None,
):
    return DetailedEvaluationCase(
        complaint_id=complaint_id,
        expected_category=expected,
        predicted_category=predicted,
        final_decision=decision,
        source_spans_valid=spans,
        semantic_verdict=semantic,
        explanation_independently_supported=independent,
    )


def test_perfect_classification():
    cases = [
        make_case("A", "banking", "banking"),
        make_case("B", "credit_reporting", "credit_reporting"),
        make_case("C", "debt_collection", "debt_collection"),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.category_accuracy == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.category_prediction_coverage == 1.0


def test_missing_prediction_penalized():
    cases = [
        make_case("A", "banking", "banking"),
        make_case("B", "credit_reporting", None),
        make_case("C", "debt_collection", "debt_collection"),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.category_accuracy == pytest.approx(2 / 3)
    assert metrics.category_prediction_coverage == pytest.approx(2 / 3)
    assert metrics.macro_f1 == pytest.approx(2 / 3)


def test_wrong_category_reduces_accuracy():
    cases = [
        make_case("A", "banking", "debt_collection"),
        make_case("B", "credit_reporting", "credit_reporting"),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.category_accuracy == 0.5
    assert metrics.confusion_matrix["banking"]["debt_collection"] == 1


def test_human_review_not_treated_as_missing_prediction():
    cases = [
        make_case(
            "A",
            "banking",
            "banking",
            decision="HUMAN_REVIEW",
        )
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.category_accuracy == 1.0
    assert metrics.human_review_rate == 1.0


def test_citation_validity_rate():
    cases = [
        make_case("A", spans=True),
        make_case("B", spans=False),
        make_case("C", spans=None),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.citation_evaluated_cases == 2
    assert metrics.citation_valid_cases == 1
    assert metrics.citation_valid_rate == 0.5


def test_semantic_verdict_counts():
    cases = [
        make_case("A", semantic="SUPPORTED"),
        make_case("B", semantic="CONTRADICTED"),
        make_case("C", semantic="SUPPORTED"),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.semantic_verdict_counts == {
        "SUPPORTED": 2,
        "CONTRADICTED": 1,
    }


def test_independent_explanation_support():
    cases = [
        make_case("A", independent=True),
        make_case("B", independent=False),
        make_case("C", independent=None),
    ]

    metrics = calculate_detailed_metrics(cases)

    assert metrics.independent_explanation_reviewed == 2
    assert metrics.independent_explanation_supported == 1
    assert metrics.independent_explanation_support_rate == 0.5


def test_empty_cases_return_none_rates():
    metrics = calculate_detailed_metrics([])

    assert metrics.total_cases == 0
    assert metrics.category_accuracy is None
    assert metrics.macro_f1 is None
    assert metrics.human_review_rate is None
    assert metrics.citation_valid_rate is None


def test_duplicate_complaint_ids_rejected():
    cases = [
        make_case("A"),
        make_case("A"),
    ]

    with pytest.raises(ValueError, match="Duplicate complaint IDs"):
        calculate_detailed_metrics(cases)


def test_route_requires_category():
    cases = [
        make_case(
            "A",
            expected="banking",
            predicted=None,
            decision="ROUTE",
        )
    ]

    with pytest.raises(
        ValueError,
        match="ROUTE requires a predicted category",
    ):
        calculate_detailed_metrics(cases)
