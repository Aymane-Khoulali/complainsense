"""Tests for ComplainSense evaluation runner.

Uses synthetic data and simulated processors.
No Gemini API calls or held-out evaluation cases.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.evaluation_runner import evaluate_dataset
from src.pipeline.agent_schemas import ComplaintInput


def make_dataset(decisions):
    complaints = []
    annotations = []

    for index, expected in enumerate(decisions, start=1):
        complaint_id = f"SYNTH-{index:03d}"

        complaints.append(
            ComplaintInput(
                complaint_id=complaint_id,
                complaint_text=f"Synthetic complaint number {index}.",
            )
        )

        annotations.append(
            EvaluationAnnotation(
                complaint_id=complaint_id,
                source_label="banking",
                expected_decision=expected,
                supporting_evidence="Synthetic evidence",
                annotation_reason="Synthetic annotation",
            )
        )

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )


def route(category="banking", tool_calls=2, retrievals=1):
    return SimpleNamespace(
        final_decision="ROUTE",
        escalation_reason=None,
        agent_result=SimpleNamespace(
            tool_calls=tool_calls,
            retrieval_attempts=retrievals,
        ),
        pipeline_result=SimpleNamespace(
            recommended_category=category,
        ),
    )


def human_review(reason="Safety policy"):
    return SimpleNamespace(
        final_decision="HUMAN_REVIEW",
        escalation_reason=reason,
        agent_result=None,
        pipeline_result=None,
    )


def test_correct_routing():
    dataset = make_dataset(["banking"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: route("banking"),
    )

    assert summary.total_cases == 1
    assert summary.correct_cases == 1
    assert summary.incorrect_cases == 0
    assert summary.accuracy == 1.0
    assert summary.records[0].predicted_decision == "banking"


def test_incorrect_category():
    dataset = make_dataset(["banking"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: route("debt_collection"),
    )

    assert summary.correct_cases == 0
    assert summary.accuracy == 0.0
    assert summary.records[0].predicted_category == "debt_collection"


def test_correct_human_review():
    dataset = make_dataset(["human_review"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: human_review(),
    )

    assert summary.correct_cases == 1
    assert summary.human_review_count == 1
    assert summary.human_review_rate == 1.0


def test_unnecessary_human_review_is_not_correct_category():
    dataset = make_dataset(["banking"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: human_review(),
    )

    assert summary.correct_cases == 0
    assert summary.human_review_count == 1
    assert summary.records[0].predicted_category is None


def test_expected_labels_not_sent_to_processor():
    dataset = make_dataset(["credit_reporting"])

    processor = MagicMock(
        return_value=route("credit_reporting")
    )

    evaluate_dataset(dataset, processor)

    processor.assert_called_once()

    argument = processor.call_args.args[0]

    assert isinstance(argument, ComplaintInput)
    assert set(argument.model_dump()) == {
        "complaint_id",
        "complaint_text",
    }
    assert not hasattr(argument, "expected_decision")
    assert not hasattr(argument, "annotation_reason")


def test_processor_failure_escalates():
    dataset = make_dataset(["human_review"])

    def failing_processor(complaint):
        raise RuntimeError("Sensitive internal details")

    summary = evaluate_dataset(
        dataset,
        failing_processor,
    )

    record = summary.records[0]

    assert record.predicted_decision == "human_review"
    assert record.correct is True
    assert "RuntimeError" in record.escalation_reason
    assert "Sensitive internal details" not in (
        record.escalation_reason
    )


def test_invalid_route_category_escalates():
    dataset = make_dataset(["human_review"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: route("invented_category"),
    )

    record = summary.records[0]

    assert record.predicted_decision == "human_review"
    assert record.predicted_category is None
    assert record.correct is True


def test_agent_execution_metrics_preserved():
    dataset = make_dataset(["banking"])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: route(
            "banking",
            tool_calls=3,
            retrievals=2,
        ),
    )

    record = summary.records[0]

    assert record.agent_tool_calls == 3
    assert record.retrieval_attempts == 2


def test_multiple_cases_and_rates():
    dataset = make_dataset(
        ["banking", "human_review", "credit_reporting"]
    )

    outputs = iter([
        route("banking"),
        human_review(),
        route("banking"),
    ])

    summary = evaluate_dataset(
        dataset,
        lambda complaint: next(outputs),
    )

    assert summary.total_cases == 3
    assert summary.correct_cases == 2
    assert summary.incorrect_cases == 1
    assert summary.accuracy == pytest.approx(2 / 3)
    assert summary.human_review_count == 1
    assert summary.human_review_rate == pytest.approx(1 / 3)
    assert len(summary.records) == 3
