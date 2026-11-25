"""Tests for the ComplainSense held-out evaluation CSV loader.

Uses synthetic CSV files only. No real evaluation cases or
Gemini API calls are involved.
"""

import csv

import pytest

from src.evaluation.dataset_loader import load_evaluation_csv
from src.pipeline.agent_schemas import ComplaintInput


COLUMNS = [
    "complaint_id",
    "text",
    "source_label",
    "expected_decision",
    "supporting_evidence",
    "annotation_reason",
]


def write_csv(path, rows, columns=None, encoding="utf-8"):
    with path.open("w", newline="", encoding=encoding) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns or COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)


def sample_row(**overrides):
    row = {
        "complaint_id": "SYNTH-001",
        "text": "My bank charged an unexpected fee.",
        "source_label": "banking",
        "expected_decision": "banking",
        "supporting_evidence": "unexpected fee",
        "annotation_reason": "Mentions a disputed bank fee.",
    }
    row.update(overrides)
    return row


def test_valid_csv_loads(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(path, [sample_row()])

    dataset = load_evaluation_csv(path)

    assert len(dataset.complaints) == 1
    assert len(dataset.annotations) == 1
    assert dataset.complaints[0].complaint_id == "SYNTH-001"
    assert dataset.annotations[0].expected_decision == "banking"


def test_model_input_excludes_answer_key(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(path, [sample_row()])

    dataset = load_evaluation_csv(path)
    complaint = dataset.complaints[0]

    assert isinstance(complaint, ComplaintInput)
    assert set(complaint.model_dump()) == {
        "complaint_id",
        "complaint_text",
    }
    assert "expected_decision" not in complaint.model_dump()
    assert "annotation_reason" not in complaint.model_dump()


def test_duplicate_id_rejected(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(path, [sample_row(), sample_row()])

    with pytest.raises(ValueError, match="Duplicate complaint ID"):
        load_evaluation_csv(path)


def test_missing_required_column_rejected(tmp_path):
    path = tmp_path / "evaluation.csv"

    columns = [
        column
        for column in COLUMNS
        if column != "expected_decision"
    ]

    row = sample_row()
    row.pop("expected_decision")

    write_csv(path, [row], columns=columns)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_evaluation_csv(path)


def test_invalid_decision_rejected(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(
        path,
        [sample_row(expected_decision="invented_category")],
    )

    with pytest.raises(ValueError, match="Invalid expected decision"):
        load_evaluation_csv(path)


def test_blank_complaint_rejected(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(path, [sample_row(text="  ")])

    with pytest.raises(ValueError, match="Missing complaint text"):
        load_evaluation_csv(path)


def test_empty_dataset_rejected(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(path, [])

    with pytest.raises(ValueError, match="contains no cases"):
        load_evaluation_csv(path)


def test_utf8_bom_supported(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(
        path,
        [sample_row()],
        encoding="utf-8-sig",
    )

    dataset = load_evaluation_csv(path)

    assert len(dataset.complaints) == 1


def test_human_review_annotation_supported(tmp_path):
    path = tmp_path / "evaluation.csv"
    write_csv(
        path,
        [
            sample_row(
                expected_decision="human_review",
                annotation_reason="Insufficient information.",
            )
        ],
    )

    dataset = load_evaluation_csv(path)

    assert (
        dataset.annotations[0].expected_decision
        == "human_review"
    )
