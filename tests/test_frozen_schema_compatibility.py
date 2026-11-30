"""Synthetic tests for frozen adjudication CSV compatibility."""

import csv

import pytest

from src.evaluation.dataset_loader import load_evaluation_csv


BASE_ROW = {
    "complaint_id": "SYNTH-FROZEN-001",
    "text": "A fictional complaint about an account fee.",
    "expected_decision": "banking",
    "supporting_evidence": "Fictional supporting evidence.",
    "annotation_reason": "Synthetic review.",
}


def write_csv(path, fields, row):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def test_adjudicated_schema_without_source_label(tmp_path):
    path = tmp_path / "synthetic_adjudicated.csv"
    row = {
        **BASE_ROW,
        "adjudication_status": "adjudicated",
    }

    write_csv(path, list(row), row)
    dataset = load_evaluation_csv(path)

    assert len(dataset.complaints) == 1
    assert dataset.annotations[0].source_label == ""
    assert dataset.annotations[0].expected_decision == "banking"
    assert dataset.complaints[0].complaint_text == BASE_ROW["text"]


def test_original_schema_preserved(tmp_path):
    path = tmp_path / "synthetic_original.csv"
    row = {
        **BASE_ROW,
        "source_label": "synthetic_source",
    }

    write_csv(path, list(row), row)
    dataset = load_evaluation_csv(path)

    assert dataset.annotations[0].source_label == "synthetic_source"


def test_missing_both_labels_is_rejected(tmp_path):
    path = tmp_path / "invalid.csv"

    write_csv(path, list(BASE_ROW), BASE_ROW)

    with pytest.raises(ValueError, match="source_label"):
        load_evaluation_csv(path)
