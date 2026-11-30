"""Tests for results export using synthetic complaints only."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.dataset_loader import (
    EvaluationAnnotation,
    EvaluationDataset,
)
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    run_four_way_comparison,
)
from src.evaluation.results_export import (
    export_four_way_results,
)
from src.pipeline.agent_schemas import ComplaintInput


def synthetic_report():
    complaint = ComplaintInput(
        complaint_id="SYNTH-EXPORT-001",
        complaint_text="A fictional banking complaint.",
    )

    annotation = EvaluationAnnotation(
        complaint_id=complaint.complaint_id,
        source_label="synthetic",
        expected_decision="human_review",
        supporting_evidence="synthetic",
        annotation_reason="synthetic",
    )

    dataset = EvaluationDataset(
        complaints=(complaint,),
        annotations=(annotation,),
    )

    def processor(complaint):
        return SimpleNamespace(
            complaint_id=complaint.complaint_id,
            final_decision="HUMAN_REVIEW",
            escalation_reason="Safety policy",
            agent_result=None,
            pipeline_result=None,
        )

    return run_four_way_comparison(
        dataset,
        {
            name: processor
            for name in FOUR_WAY_ORDER
        },
    )


def synthetic_metadata():
    return {
        "git_commit": "synthetic-test-revision",
        "dataset_sha256": "synthetic-not-real",
        "model_artifacts": {},
        "gemini_model": "synthetic-no-api",
        "cache_enabled": False,
        "routing_config": {
            "enable_automatic_routing": False
        },
        "execution_timestamp_utc": (
            "2026-11-30T00:00:00+00:00"
        ),
    }


def test_export_preserves_reports_and_checksums(
    tmp_path,
):
    report = synthetic_report()
    destination = tmp_path / "experiment-001"

    manifest = export_four_way_results(
        report,
        evidence_records=[],
        metadata=synthetic_metadata(),
        output_dir=destination,
    )

    for filename, expected_hash in (
        manifest["artifact_sha256"].items()
    ):
        content = (destination / filename).read_bytes()
        assert hashlib.sha256(
            content
        ).hexdigest() == expected_hash

    full = json.loads(
        (destination / "full_report.json").read_text()
    )
    summary = json.loads(
        (
            destination
            / "failure_aware_summary.json"
        ).read_text()
    )
    saved_manifest = json.loads(
        (destination / "manifest.json").read_text()
    )

    assert full["complaint_ids"] == [
        "SYNTH-EXPORT-001"
    ]
    assert summary["total_complaints"] == 1
    assert set(summary["variants"]) == set(
        FOUR_WAY_ORDER
    )
    assert saved_manifest == manifest
    assert manifest["evidence_record_count"] == 0

    for name in [
        "manifest.json",
        *manifest["artifact_sha256"],
    ]:
        assert (
            (destination / name).stat().st_mode
            & 0o777
        ) == 0o600


def test_existing_export_cannot_be_overwritten(
    tmp_path,
):
    report = synthetic_report()
    destination = tmp_path / "experiment-001"

    kwargs = {
        "evidence_records": [],
        "metadata": synthetic_metadata(),
        "output_dir": destination,
    }

    export_four_way_results(report, **kwargs)

    original = (
        destination / "manifest.json"
    ).read_bytes()

    with pytest.raises(FileExistsError):
        export_four_way_results(
            report,
            **kwargs,
        )

    assert (
        destination / "manifest.json"
    ).read_bytes() == original


def test_missing_metadata_rejected_without_writing(
    tmp_path,
):
    destination = tmp_path / "bad-export"

    with pytest.raises(ValueError):
        export_four_way_results(
            synthetic_report(),
            evidence_records=[],
            metadata={},
            output_dir=destination,
        )

    assert not destination.exists()
