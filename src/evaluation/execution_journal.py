"""Durable, append-only processor execution journal.

Designed for controlled experiment diagnostics.

The journal does not load evaluation data, call models,
or make API requests. Recorded entries exclude raw
exception messages and credentials.
"""

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any

from src.evaluation.explanation_evidence import (
    ExplanationEvidenceRecorder,
)
from src.evaluation.four_way_comparison import FOUR_WAY_ORDER
from src.pipeline.agent_schemas import ComplaintInput


class JournalIntegrityError(RuntimeError):
    """Evidence capture or durable journal persistence failed."""


class ExecutionJournal:
    """Append completed execution records durably to JSONL."""

    def __init__(
        self,
        path: str | Path,
    ) -> None:
        self.path = Path(path).expanduser()

        self.path.parent.mkdir(
            parents=True,
            mode=0o700,
            exist_ok=True,
        )

        self.path.parent.chmod(0o700)

        self._lock = threading.Lock()
        self._seen = set()

        fd = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        os.close(fd)

    def append(self, record: Mapping[str, Any]) -> None:
        """Append a JSON entry and sync it to disk."""

        key = (
            record.get("variant"),
            record.get("complaint_id"),
        )

        if (
            key[0] not in FOUR_WAY_ORDER
            or not isinstance(key[1], str)
            or not key[1]
        ):
            raise ValueError("Invalid journal identity.")

        entry = dict(record)

        entry["recorded_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()

        payload = (
            json.dumps(
                entry,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            ) + "\n"
        ).encode("utf-8")

        with self._lock:
            if key in self._seen:
                raise ValueError(
                    "Duplicate journal entry."
                )

            with self.path.open("ab") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())

            self._seen.add(key)

    def wrap_processors(
        self,
        processors: Mapping[
            str,
            Callable[[ComplaintInput], Any],
        ],
        recorder: ExplanationEvidenceRecorder,
    ) -> dict[str, Callable[[ComplaintInput], Any]]:
        """Journal completed outputs and raised exceptions."""

        if set(processors) != set(FOUR_WAY_ORDER):
            raise ValueError("Exactly four processors required.")

        wrapped = {}

        for variant, processor in processors.items():
            if not callable(processor):
                raise TypeError(
                    f"Processor not callable: {variant}"
                )

            def run(
                complaint: ComplaintInput,
                *,
                _variant=variant,
                _processor=processor,
            ):
                try:
                    result = _processor(complaint)
                except Exception as exc:
                    try:
                        self.append({
                            "variant": _variant,
                            "complaint_id": complaint.complaint_id,
                            "status": "EXCEPTION",
                            "exception_type": type(exc).__name__,
                        })
                    except Exception as journal_exc:
                        raise JournalIntegrityError(
                            "Failed to persist processor exception."
                        ) from journal_exc
                    raise

                try:
                    recorder.capture(
                        _variant,
                        complaint,
                        result,
                    )

                    self.append({
                        "variant": _variant,
                        "complaint_id": complaint.complaint_id,
                        "status": "COMPLETED",
                        "evidence": recorder.records[-1],
                    })
                except Exception as journal_exc:
                    raise JournalIntegrityError(
                        "Failed to capture or persist processor evidence."
                    ) from journal_exc

                return result

            wrapped[variant] = run

        return wrapped
