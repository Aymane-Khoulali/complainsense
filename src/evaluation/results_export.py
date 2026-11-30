"""Reproducible export of an existing four-way comparison.

No inference, API calls, dataset loading, or modifications to
evaluation results occur in this module.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation.failure_aware_reporting import (
    build_failure_aware_four_way_summary,
)
from src.evaluation.four_way_comparison import (
    FOUR_WAY_ORDER,
    FourWayComparisonReport,
)


REQUIRED_METADATA = {
    "git_commit",
    "dataset_sha256",
    "model_artifacts",
    "gemini_model",
    "cache_enabled",
    "routing_config",
    "execution_timestamp_utc",
}


def _encode(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        ) + "\n"
    ).encode("utf-8")


def _write_new(path: Path, payload: bytes) -> str:
    fd = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)

    return hashlib.sha256(payload).hexdigest()


def export_four_way_results(
    report: FourWayComparisonReport,
    *,
    evidence_records: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Save immutable, checksum-linked experiment artifacts.

    The caller supplies verified metadata and an unused
    output directory. Results are not recomputed.
    """

    if not isinstance(report, FourWayComparisonReport):
        raise TypeError("Expected FourWayComparisonReport.")

    missing = REQUIRED_METADATA - set(metadata)
    if missing:
        raise ValueError(
            "Missing experiment metadata: "
            + ", ".join(sorted(missing))
        )

    if not report.complaint_ids:
        raise ValueError("Cannot export an empty experiment.")

    if len(set(report.complaint_ids)) != len(
        report.complaint_ids
    ):
        raise ValueError("Duplicate complaint IDs.")

    if tuple(v.name for v in report.variants) != (
        FOUR_WAY_ORDER
    ):
        raise ValueError("Unexpected variant order.")

    for variant in report.variants:
        ids = tuple(
            record.complaint_id
            for record in (
                variant.evaluation.routing_summary.records
            )
        )
        if ids != report.complaint_ids:
            raise ValueError(
                f"Record IDs differ for {variant.name}."
            )

    summary = build_failure_aware_four_way_summary(
        report
    )

    artifacts = {
        "full_report.json": asdict(report),
        "failure_aware_summary.json": summary,
        "explanation_evidence.json": list(
            evidence_records
        ),
    }

    # Validate every payload before creating output files.
    encoded = {
        name: _encode(value)
        for name, value in artifacts.items()
    }

    manifest = {
        "format_version": 1,
        "experiment_type": (
            "complainsense_four_way_comparison"
        ),
        "exported_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "complaint_count": len(report.complaint_ids),
        "variants": list(FOUR_WAY_ORDER),
        "evidence_record_count": len(evidence_records),
        "metadata": dict(metadata),
        "artifact_sha256": {},
    }

    directory = Path(output_dir).expanduser()
    directory.mkdir(
        parents=True,
        mode=0o700,
        exist_ok=False,
    )
    directory.chmod(0o700)

    for name, payload in encoded.items():
        manifest["artifact_sha256"][name] = (
            _write_new(directory / name, payload)
        )

    _write_new(
        directory / "manifest.json",
        _encode(manifest),
    )

    return manifest
