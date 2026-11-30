"""Regression tests for opt-in explanation evidence recording.

All inputs and processor outputs are synthetic.
No network calls, model inference, or final evaluation data.
"""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from src.evaluation.explanation_evidence import (
    ExplanationEvidenceRecorder,
    SUPPORTED_VARIANTS,
)
from src.pipeline.agent_schemas import ComplaintInput


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="SYNTHETIC-RECORDER-001",
        complaint_text="A fictional bank charged an unauthorized fee.",
    )


@pytest.fixture
def synthetic_outputs(complaint):
    explanation = SimpleNamespace(
        generated_explanation=(
            "The complaint concerns an unauthorized banking fee."
        ),
        supporting_evidence=[
            {
                "text": "unauthorized fee",
                "start": 28,
                "end": 44,
            }
        ],
        span_validation=SimpleNamespace(
            model_dump=lambda mode="json": {
                "status": "SUPPORTED",
            },
        ),
        evidence_spans_valid=True,
    )

    verification = SimpleNamespace(
        verdict="SUPPORTED",
        rationale="Synthetic semantic-verification result.",
        unsupported_claims=[],
        source_spans_valid=True,
        assessed_by_gemini=True,
    )

    routing = SimpleNamespace(
        policy_checks={
            "automatic_routing_enabled": False,
            "independent_verification_approved": False,
        },
    )

    pipeline = SimpleNamespace(
        complaint_id=complaint.complaint_id,
        final_decision="HUMAN_REVIEW",
        recommended_category="banking",
        stage="completed",
        explanation=explanation,
        verification=verification,
        routing=routing,
    )

    agent = SimpleNamespace(
        complaint_id=complaint.complaint_id,
        final_decision="HUMAN_REVIEW",
        pipeline_result=pipeline,
    )

    gemini_only = SimpleNamespace(
        final_decision="ROUTE",
        recommended_category="banking",
    )

    return {
        "gemini_only": gemini_only,
        "non_agent_baseline": pipeline,
        "full_agent": agent,
        "no_retrieval": agent,
    }


def test_supported_architectures():
    assert SUPPORTED_VARIANTS == {
        "gemini_only",
        "non_agent_baseline",
        "full_agent",
        "no_retrieval",
    }


def test_all_architectures_capture_once(
    complaint,
    synthetic_outputs,
):
    calls = Counter()

    def make_processor(name, output):
        def process(item):
            assert item is complaint
            calls[name] += 1
            return output

        return process

    processors = {
        name: make_processor(name, result)
        for name, result in synthetic_outputs.items()
    }

    recorder = ExplanationEvidenceRecorder()
    wrapped = recorder.wrap_processors(processors)

    for name, expected_result in synthetic_outputs.items():
        actual_result = wrapped[name](complaint)
        assert actual_result is expected_result

    assert len(recorder.records) == 4
    assert all(calls[name] == 1 for name in SUPPORTED_VARIANTS)
    assert sum(calls.values()) == 4


def test_gemini_only_has_no_explanation(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    recorder.capture(
        "gemini_only",
        complaint,
        synthetic_outputs["gemini_only"],
    )

    record = recorder.records[0]

    assert record["generated_explanation"] is None
    assert record["supporting_evidence"] is None
    assert record["semantic_verification"] is None
    assert record["recommended_category"] == "banking"


@pytest.mark.parametrize(
    "variant",
    [
        "non_agent_baseline",
        "full_agent",
        "no_retrieval",
    ],
)
def test_hybrid_explanation_capture(
    variant,
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    recorder.capture(
        variant,
        complaint,
        synthetic_outputs[variant],
    )

    record = recorder.records[0]

    assert record["generated_explanation"] == (
        "The complaint concerns an unauthorized banking fee."
    )

    assert len(record["supporting_evidence"]) == 1

    assert record["span_validation"]["status"] == "SUPPORTED"

    assert record["semantic_verification"]["verdict"] == (
        "SUPPORTED"
    )

    assert record["evidence_spans_valid"] is True


def test_human_review_never_preapproved(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    for variant, result in synthetic_outputs.items():
        recorder.capture(variant, complaint, result)

    for record in recorder.records:
        assert record["independent_human_review"] == {
            "status": "NOT_REVIEWED",
            "assessment": None,
        }


def test_duplicate_capture_rejected(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    recorder.capture(
        "full_agent",
        complaint,
        synthetic_outputs["full_agent"],
    )

    with pytest.raises(ValueError, match="Duplicate"):
        recorder.capture(
            "full_agent",
            complaint,
            synthetic_outputs["full_agent"],
        )

    assert len(recorder.records) == 1


def test_same_complaint_allowed_for_different_variants(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    recorder.capture(
        "full_agent",
        complaint,
        synthetic_outputs["full_agent"],
    )

    recorder.capture(
        "no_retrieval",
        complaint,
        synthetic_outputs["no_retrieval"],
    )

    assert len(recorder.records) == 2


def test_invalid_variant_rejected(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    with pytest.raises(ValueError, match="Unsupported variant"):
        recorder.capture(
            "unknown_architecture",
            complaint,
            synthetic_outputs["full_agent"],
        )

    assert len(recorder.records) == 0


def test_invalid_complaint_type_rejected(
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    with pytest.raises(TypeError, match="ComplaintInput"):
        recorder.capture(
            "full_agent",
            "not a complaint object",
            synthetic_outputs["full_agent"],
        )


def test_mismatched_complaint_id_rejected(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    mismatched = SimpleNamespace(
        complaint_id="SYNTHETIC-OTHER-ID",
        final_decision="HUMAN_REVIEW",
        pipeline_result=synthetic_outputs["non_agent_baseline"],
    )

    with pytest.raises(ValueError, match="ID mismatch"):
        recorder.capture(
            "full_agent",
            complaint,
            mismatched,
        )

    assert len(recorder.records) == 0


def test_record_snapshot_isolation(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    recorder.capture(
        "full_agent",
        complaint,
        synthetic_outputs["full_agent"],
    )

    external = recorder.records[0]

    external["independent_human_review"]["status"] = (
        "ALTERED_EXTERNALLY"
    )

    external["supporting_evidence"].clear()

    internal = recorder.records[0]

    assert internal["independent_human_review"]["status"] == (
        "NOT_REVIEWED"
    )

    assert len(internal["supporting_evidence"]) == 1


def test_serialization_and_annotation_separation(
    complaint,
    synthetic_outputs,
):
    recorder = ExplanationEvidenceRecorder()

    for variant, result in synthetic_outputs.items():
        recorder.capture(variant, complaint, result)

    serialized = json.dumps(
        recorder.records,
        allow_nan=False,
        ensure_ascii=False,
    )

    assert complaint.complaint_text not in serialized
    assert "expected_decision" not in serialized
    assert "annotation_reason" not in serialized
    assert "source_label" not in serialized


def test_processor_exception_does_not_capture(complaint):
    recorder = ExplanationEvidenceRecorder()

    calls = Counter()

    def failing_processor(item):
        calls["full_agent"] += 1
        raise RuntimeError("Synthetic processor failure")

    processors = {
        variant: (
            failing_processor
            if variant == "full_agent"
            else lambda item: SimpleNamespace(
                final_decision="HUMAN_REVIEW",
            )
        )
        for variant in SUPPORTED_VARIANTS
    }

    wrapped = recorder.wrap_processors(processors)

    with pytest.raises(RuntimeError, match="Synthetic processor"):
        wrapped["full_agent"](complaint)

    assert calls["full_agent"] == 1
    assert len(recorder.records) == 0


def test_incorrect_processor_set_rejected():
    recorder = ExplanationEvidenceRecorder()

    with pytest.raises(ValueError, match="four supported variants"):
        recorder.wrap_processors({
            "full_agent": lambda complaint: None,
        })


def test_non_callable_processor_rejected():
    recorder = ExplanationEvidenceRecorder()

    processors = {
        variant: lambda complaint: None
        for variant in SUPPORTED_VARIANTS
    }

    processors["full_agent"] = None

    with pytest.raises(TypeError, match="not callable"):
        recorder.wrap_processors(processors)
