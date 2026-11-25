"""Tests for four-way ComplainSense comparison.

Synthetic complaints only. No live Gemini calls, trained
model loading, or protected evaluation data.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    run_four_way_comparison,
)
from src.llm.gemini_only_baseline import (
    GeminiOnlyBaseline,
    GeminiOnlyResponse,
)
from src.pipeline.agent_schemas import ComplaintInput


def synthetic_dataset():
    complaints = (
        ComplaintInput(
            complaint_id="SYNTH-FOUR-001",
            complaint_text=(
                "A fictional unauthorized bank withdrawal."
            ),
        ),
        ComplaintInput(
            complaint_id="SYNTH-FOUR-002",
            complaint_text=(
                "A fictional debt collector demanding "
                "payment for a settled debt."
            ),
        ),
    )

    annotations = (
        EvaluationAnnotation(
            complaint_id="SYNTH-FOUR-001",
            source_label="banking",
            expected_decision="banking",
            supporting_evidence="Fictional bank withdrawal.",
            annotation_reason="Synthetic development case.",
        ),
        EvaluationAnnotation(
            complaint_id="SYNTH-FOUR-002",
            source_label="debt_collection",
            expected_decision="debt_collection",
            supporting_evidence="Fictional debt collector.",
            annotation_reason="Synthetic development case.",
        ),
    )

    return EvaluationDataset(
        complaints=complaints,
        annotations=annotations,
    )


def hybrid_processor(seen, *, retrieval_attempts=0):
    def process(complaint):
        seen.append(complaint.complaint_id)

        category = (
            "banking"
            if complaint.complaint_id.endswith("001")
            else "debt_collection"
        )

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

    return process


def make_processors(*, gemini_categories=None):
    if gemini_categories is None:
        gemini_categories = [
            "banking",
            "debt_collection",
        ]

    client = MagicMock()

    client.generate_structured.side_effect = [
        GeminiOnlyResponse(category=category)
        for category in gemini_categories
    ]

    baseline = GeminiOnlyBaseline(client)

    seen = {
        "non_agent_baseline": [],
        "full_agent": [],
        "no_retrieval": [],
    }

    processors = {
        "gemini_only": baseline.run,
        "non_agent_baseline": hybrid_processor(
            seen["non_agent_baseline"]
        ),
        "full_agent": hybrid_processor(
            seen["full_agent"],
            retrieval_attempts=1,
        ),
        "no_retrieval": hybrid_processor(
            seen["no_retrieval"]
        ),
    }

    return processors, client, seen


def test_four_way_identical_inputs_and_metrics():
    dataset = synthetic_dataset()
    processors, client, seen = make_processors()

    report = run_four_way_comparison(
        dataset,
        processors,
    )

    expected_ids = (
        "SYNTH-FOUR-001",
        "SYNTH-FOUR-002",
    )

    assert report.complaint_ids == expected_ids

    assert tuple(
        variant.name for variant in report.variants
    ) == FOUR_WAY_ORDER

    for name in seen:
        assert tuple(seen[name]) == expected_ids

    for variant in report.variants:
        metrics = variant.evaluation.detailed_metrics
        summary = variant.evaluation.routing_summary

        assert summary.total_cases == 2
        assert metrics.labeled_category_cases == 2
        assert metrics.category_accuracy == 1.0
        assert metrics.category_prediction_coverage == 1.0

    assert client.generate_structured.call_count == 2

    # Gemini-only must use structured category prediction.
    for call in client.generate_structured.call_args_list:
        assert call.kwargs["response_schema"] is GeminiOnlyResponse


def test_gemini_abstention_is_not_a_category_prediction():
    dataset = synthetic_dataset()

    processors, _, _ = make_processors(
        gemini_categories=[
            "banking",
            "human_review",
        ]
    )

    report = run_four_way_comparison(
        dataset,
        processors,
    )

    gemini = report.variants[0]

    assert gemini.name == "gemini_only"

    metrics = gemini.evaluation.detailed_metrics

    assert metrics.labeled_category_cases == 2
    assert metrics.available_category_predictions == 1
    assert metrics.category_prediction_coverage == 0.5

    assert gemini.evaluation.routing_summary.human_review_count == 1


def test_missing_variant_rejected():
    processors, _, _ = make_processors()
    processors.pop("gemini_only")

    with pytest.raises(ValueError, match="Exactly four"):
        run_four_way_comparison(
            synthetic_dataset(),
            processors,
        )


def test_retrieval_forbidden_in_no_retrieval_variant():
    processors, _, _ = make_processors()

    processors["no_retrieval"] = hybrid_processor(
        [],
        retrieval_attempts=1,
    )

    with pytest.raises(RuntimeError, match="Retrieval occurred"):
        run_four_way_comparison(
            synthetic_dataset(),
            processors,
        )


def test_duplicate_ids_rejected():
    dataset = synthetic_dataset()

    duplicate_dataset = EvaluationDataset(
        complaints=(
            dataset.complaints[0],
            dataset.complaints[0],
        ),
        annotations=(
            dataset.annotations[0],
            dataset.annotations[0],
        ),
    )

    processors, _, _ = make_processors()

    with pytest.raises(ValueError, match="duplicate"):
        run_four_way_comparison(
            duplicate_dataset,
            processors,
        )
