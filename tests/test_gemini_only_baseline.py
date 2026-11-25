"""Synthetic tests for the independent Gemini-only baseline.

No live Gemini calls, ML artifacts, retrieval, or held-out data.
"""

from unittest.mock import Mock

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.evaluation_runner import evaluate_dataset
from src.llm.gemini_only_baseline import (
    GeminiOnlyBaseline,
    GeminiOnlyResponse,
)
from src.pipeline.agent_schemas import ComplaintInput


def complaint(text="A fictional account transfer failed."):
    return ComplaintInput(
        complaint_id="SYNTH-GEM-001",
        complaint_text=text,
    )


def fake_client(response=None, error=None):
    client = Mock()
    if error is not None:
        client.generate_structured.side_effect = error
    else:
        client.generate_structured.return_value = response
    return client


@pytest.mark.parametrize(
    "category",
    ["banking", "debt_collection", "credit_reporting"],
)
def test_valid_categories(category):
    client = fake_client(
        GeminiOnlyResponse(category=category)
    )

    result = GeminiOnlyBaseline(client).run(complaint())

    assert result.final_decision == "ROUTE"
    assert result.recommended_category == category
    assert result.escalation_reason is None


def test_ambiguous_complaint_requests_review():
    client = fake_client(
        GeminiOnlyResponse(category="human_review")
    )

    result = GeminiOnlyBaseline(client).run(
        complaint(
            "A fictional debt collection issue also appears "
            "on my credit report, and I cannot tell which "
            "organization caused the problem."
        )
    )

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.recommended_category is None


@pytest.mark.parametrize(
    "malformed",
    [
        {"category": "insurance"},
        {"category": "BANKING"},
        {"category": "banking", "confidence": 0.99},
        {"wrong_field": "banking"},
        {},
        None,
    ],
)
def test_malformed_responses_fail_closed(malformed):
    client = fake_client(malformed)

    result = GeminiOnlyBaseline(client).run(complaint())

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.recommended_category is None
    assert result.escalation_reason.startswith(
        "Evaluation processing failed:"
    )


def test_api_failure_fails_closed():
    client = fake_client(
        error=RuntimeError("Synthetic API outage")
    )

    result = GeminiOnlyBaseline(client).run(complaint())

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.recommended_category is None
    assert "Synthetic API outage" not in (
        result.escalation_reason or ""
    )


def test_empty_complaint_never_calls_gemini():
    client = fake_client(
        GeminiOnlyResponse(category="banking")
    )

    result = GeminiOnlyBaseline(client).run(complaint("   "))

    assert result.final_decision == "HUMAN_REVIEW"
    assert result.recommended_category is None
    client.generate_structured.assert_not_called()


def test_prompt_uses_text_not_complaint_id():
    client = fake_client(
        GeminiOnlyResponse(category="banking")
    )

    baseline = GeminiOnlyBaseline(client)
    baseline.run(complaint("Fictional payment issue."))

    kwargs = client.generate_structured.call_args.kwargs
    prompt = kwargs["prompt"]

    assert "Fictional payment issue." in prompt
    assert "SYNTH-GEM-001" not in prompt
    assert kwargs["response_schema"] is GeminiOnlyResponse


def test_existing_evaluation_runner_compatibility():
    client = fake_client(
        GeminiOnlyResponse(category="banking")
    )
    baseline = GeminiOnlyBaseline(client)

    dataset = EvaluationDataset(
        complaints=(complaint(),),
        annotations=(
            EvaluationAnnotation(
                complaint_id="SYNTH-GEM-001",
                source_label="synthetic",
                expected_decision="banking",
                supporting_evidence="Fictional evidence",
                annotation_reason="Synthetic annotation",
            ),
        ),
    )

    report = evaluate_dataset(dataset, baseline.run)

    assert report.total_cases == 1
    assert report.correct_cases == 1
    assert report.records[0].predicted_category == "banking"
    assert report.records[0].predicted_decision == "banking"

    client.generate_structured.assert_called_once()
