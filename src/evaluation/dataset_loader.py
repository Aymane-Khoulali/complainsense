"""Load held-out ComplainSense evaluation annotations.

The loader separates model-visible complaint inputs from
human-authored reference annotations.

Never send expected decisions or annotation reasons to
the classifier, retriever, Gemini planner, or explanation
generator.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from src.pipeline.agent_schemas import ComplaintInput


ALLOWED_DECISIONS = {
    "banking",
    "credit_reporting",
    "debt_collection",
    "human_review",
}

REQUIRED_COLUMNS = {
    "complaint_id",
    "text",
    "source_label",
    "expected_decision",
    "supporting_evidence",
    "annotation_reason",
}


@dataclass(frozen=True)
class EvaluationAnnotation:
    complaint_id: str
    source_label: str
    expected_decision: str
    supporting_evidence: str
    annotation_reason: str


@dataclass(frozen=True)
class EvaluationDataset:
    complaints: tuple[ComplaintInput, ...]
    annotations: tuple[EvaluationAnnotation, ...]

    def __post_init__(self):
        if len(self.complaints) != len(self.annotations):
            raise ValueError(
                "Complaint and annotation counts differ."
            )

        for complaint, annotation in zip(
            self.complaints,
            self.annotations,
        ):
            if complaint.complaint_id != annotation.complaint_id:
                raise ValueError(
                    "Complaint and annotation IDs differ."
                )


def load_evaluation_csv(
    path: str | Path,
) -> EvaluationDataset:
    """Validate an evaluation CSV without executing models."""

    path = Path(path)

    complaints = []
    annotations = []
    seen_ids = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("CSV has no header.")

        columns = set(reader.fieldnames)
        missing = REQUIRED_COLUMNS - columns

        # The frozen, adjudicated ground-truth CSV has
        # adjudication_status instead of source_label.
        # Do not infer source_label from the target decision.
        if (
            missing == {"source_label"}
            and "adjudication_status" in columns
        ):
            missing = set()

        if missing:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            complaint_id = (row["complaint_id"] or "").strip()
            complaint_text = (row["text"] or "").strip()
            expected_decision = (
                (row["expected_decision"] or "")
                .strip()
                .lower()
            )

            if not complaint_id:
                raise ValueError(
                    f"Missing complaint ID at line {line_number}."
                )

            if complaint_id in seen_ids:
                raise ValueError(
                    f"Duplicate complaint ID at line {line_number}."
                )

            if not complaint_text:
                raise ValueError(
                    f"Missing complaint text at line {line_number}."
                )

            if expected_decision not in ALLOWED_DECISIONS:
                raise ValueError(
                    f"Invalid expected decision at line {line_number}: "
                    f"{expected_decision}"
                )

            seen_ids.add(complaint_id)

            complaints.append(
                ComplaintInput(
                    complaint_id=complaint_id,
                    complaint_text=complaint_text,
                )
            )

            annotations.append(
                EvaluationAnnotation(
                    complaint_id=complaint_id,
                    source_label=(
                        row.get("source_label") or ""
                    ).strip(),
                    expected_decision=expected_decision,
                    supporting_evidence=(
                        row["supporting_evidence"] or ""
                    ).strip(),
                    annotation_reason=(
                        row["annotation_reason"] or ""
                    ).strip(),
                )
            )

    if not complaints:
        raise ValueError("Evaluation CSV contains no cases.")

    return EvaluationDataset(
        complaints=tuple(complaints),
        annotations=tuple(annotations),
    )
