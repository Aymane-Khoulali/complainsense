"""Offline fail-closed tests for journal integrity."""

from types import SimpleNamespace

import pytest

from src.evaluation.controlled_four_way import (
    ControlledExperimentAborted,
)
from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.execution_journal import ExecutionJournal
from src.evaluation.explanation_evidence import (
    ExplanationEvidenceRecorder,
)
from src.evaluation.four_way_comparison import FOUR_WAY_ORDER
from src.evaluation.interleaved_four_way import (
    run_interleaved_four_way_comparison,
)
from src.llm.request_budget import RequestBudget
from src.pipeline.agent_schemas import ComplaintInput


def dataset():
    complaint = ComplaintInput(
        complaint_id="SYNTH-JOURNAL-FAIL-001",
        complaint_text="Fictional banking complaint.",
    )
    annotation = EvaluationAnnotation(
        complaint_id=complaint.complaint_id,
        source_label="banking",
        expected_decision="banking",
        supporting_evidence="Synthetic.",
        annotation_reason="Offline safety test.",
    )
    return EvaluationDataset(
        complaints=(complaint,),
        annotations=(annotation,),
    )


def processors(calls, *, model_fails=False):
    def make_processor(name):
        def process(complaint):
            calls.append(name)
            if model_fails:
                raise ValueError("Synthetic model failure")
            return SimpleNamespace(
                final_decision="HUMAN_REVIEW",
                recommended_category="banking",
                escalation_reason="Synthetic safety gate",
            )
        return process

    return {
        name: make_processor(name)
        for name in FOUR_WAY_ORDER
    }


def test_disk_failure_aborts_successful_processor(
    tmp_path, monkeypatch
):
    journal = ExecutionJournal(tmp_path / "journal.jsonl")
    recorder = ExplanationEvidenceRecorder()
    calls = []

    def fail_write(record):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(journal, "append", fail_write)

    wrapped = journal.wrap_processors(
        processors(calls), recorder
    )

    with pytest.raises(
        ControlledExperimentAborted,
        match="journal integrity failure",
    ):
        run_interleaved_four_way_comparison(
            dataset(), wrapped, RequestBudget()
        )

    assert calls == ["gemini_only"]


def test_disk_failure_aborts_model_exception(
    tmp_path, monkeypatch
):
    journal = ExecutionJournal(tmp_path / "journal.jsonl")
    recorder = ExplanationEvidenceRecorder()
    calls = []

    def fail_write(record):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(journal, "append", fail_write)

    wrapped = journal.wrap_processors(
        processors(calls, model_fails=True),
        recorder,
    )

    with pytest.raises(
        ControlledExperimentAborted,
        match="journal integrity failure",
    ):
        run_interleaved_four_way_comparison(
            dataset(), wrapped, RequestBudget()
        )

    assert calls == ["gemini_only"]
    assert len(recorder.records) == 0


def test_capture_failure_aborts_experiment(
    tmp_path, monkeypatch
):
    journal = ExecutionJournal(tmp_path / "journal.jsonl")
    recorder = ExplanationEvidenceRecorder()
    calls = []

    def fail_capture(*args):
        raise ValueError("Simulated capture failure")

    monkeypatch.setattr(recorder, "capture", fail_capture)

    wrapped = journal.wrap_processors(
        processors(calls), recorder
    )

    with pytest.raises(
        ControlledExperimentAborted,
        match="journal integrity failure",
    ):
        run_interleaved_four_way_comparison(
            dataset(), wrapped, RequestBudget()
        )

    assert calls == ["gemini_only"]
    assert journal.path.read_text() == ""


def test_normal_processor_failure_still_records_exception(
    tmp_path,
):
    journal = ExecutionJournal(tmp_path / "journal.jsonl")
    recorder = ExplanationEvidenceRecorder()
    calls = []

    wrapped = journal.wrap_processors(
        processors(calls, model_fails=True),
        recorder,
    )

    report = run_interleaved_four_way_comparison(
        dataset(), wrapped, RequestBudget()
    )

    assert len(report.variants) == 4
    assert len(calls) == 4

    import json
    entries = [
        json.loads(line)
        for line in journal.path.read_text().splitlines()
    ]
    assert len(entries) == 4
    assert all(e["status"] == "EXCEPTION" for e in entries)
