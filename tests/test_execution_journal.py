"""Offline tests for the durable execution journal."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.execution_journal import ExecutionJournal
from src.evaluation.explanation_evidence import (
    ExplanationEvidenceRecorder,
)
from src.evaluation.four_way_comparison import FOUR_WAY_ORDER
from src.pipeline.agent_schemas import ComplaintInput


def complaint():
    return ComplaintInput(
        complaint_id="SYNTH-JOURNAL-001",
        complaint_text="Fictional complaint.",
    )


def result():
    return SimpleNamespace(
        final_decision="HUMAN_REVIEW",
        recommended_category=None,
        escalation_reason="Synthetic policy review",
    )


def test_successful_execution_is_durable(tmp_path):
    path = tmp_path / "run" / "journal.jsonl"
    journal = ExecutionJournal(path)
    recorder = ExplanationEvidenceRecorder()

    wrapped = journal.wrap_processors(
        {
            name: lambda item: result()
            for name in FOUR_WAY_ORDER
        },
        recorder,
    )

    for variant in FOUR_WAY_ORDER:
        wrapped[variant](complaint())

    lines = path.read_text().splitlines()

    assert len(lines) == 4
    assert len(recorder.records) == 4

    parsed = [json.loads(line) for line in lines]

    assert {item["variant"] for item in parsed} == set(
        FOUR_WAY_ORDER
    )

    assert all(
        item["status"] == "COMPLETED"
        for item in parsed
    )

    assert all(
        "evidence" in item
        for item in parsed
    )


def test_failure_is_recorded_without_sensitive_details(
    tmp_path,
):
    path = tmp_path / "journal.jsonl"
    journal = ExecutionJournal(path)
    recorder = ExplanationEvidenceRecorder()

    def failing(item):
        raise RuntimeError(
            "SECRET-DO-NOT-RECORD"
        )

    wrapped = journal.wrap_processors(
        {
            name: failing
            for name in FOUR_WAY_ORDER
        },
        recorder,
    )

    with pytest.raises(RuntimeError):
        wrapped["gemini_only"](complaint())

    contents = path.read_text()

    assert "SECRET-DO-NOT-RECORD" not in contents

    entry = json.loads(contents.strip())

    assert entry["status"] == "EXCEPTION"
    assert entry["exception_type"] == "RuntimeError"
    assert "evidence" not in entry


def test_duplicate_identity_rejected(tmp_path):
    journal = ExecutionJournal(
        tmp_path / "journal.jsonl"
    )

    entry = {
        "variant": "gemini_only",
        "complaint_id": "SYNTH-001",
        "status": "COMPLETED",
    }

    journal.append(entry)

    with pytest.raises(ValueError):
        journal.append(entry)


def test_existing_journal_cannot_be_overwritten(
    tmp_path,
):
    path = tmp_path / "journal.jsonl"
    path.write_text("Existing data")

    with pytest.raises(FileExistsError):
        ExecutionJournal(path)

    assert path.read_text() == "Existing data"


def test_private_file_permissions(tmp_path):
    path = tmp_path / "journal.jsonl"

    ExecutionJournal(path)

    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
