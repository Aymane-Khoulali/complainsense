"""Controlled four-way ComplainSense final experiment.

Default mode performs integrity preflight only.
Live evaluation requires explicit execution authorization.
"""

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PRIVATE_ROOT = Path.home() / ".complainsense-final-experiment"
CONFIG_PATH = PRIVATE_ROOT / "execution_config.json"
DATASET_PATH = ROOT / "data/evaluation/final_ground_truth.csv"
EXPECTED_DATASET_HASH = (
    "94f2d6244cd3ea43d815ac623004ae88f668461cd079b891aba8cbaa1d866bb2"
)
EXPECTED_EXCLUSION_HASH = (
    "e7e9ec9e9562b7a064d50dc902f01a3188bf325c7a58a520c0be38002553dd97"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def preflight():
    """Verify artifacts without reading frozen complaint contents."""

    if not CONFIG_PATH.is_file():
        raise RuntimeError("Frozen execution configuration missing.")

    configuration = json.loads(CONFIG_PATH.read_text())
    revision = git("rev-parse", "HEAD")

    if configuration["experiment"] != "complainsense_final_four_way":
        raise RuntimeError("Unexpected experiment configuration.")

    if configuration["status"] != "PREFLIGHT_ONLY_NOT_EXECUTED":
        raise RuntimeError("Unexpected frozen configuration status.")

    subprocess.run(
        [
            "git", "merge-base", "--is-ancestor",
            configuration["git_commit"], revision,
        ],
        cwd=ROOT,
        check=True,
    )

    frozen_paths = {
        "data/evaluation/final_ground_truth.csv":
            EXPECTED_DATASET_HASH,
        "data/evaluation/exclusion_manifest.csv":
            EXPECTED_EXCLUSION_HASH,
    }

    if configuration["frozen_files_sha256"] != frozen_paths:
        raise RuntimeError("Frozen file manifest mismatch.")

    for name, expected in frozen_paths.items():
        if sha256_file(ROOT / name) != expected:
            raise RuntimeError(f"Frozen checksum mismatch: {name}")

    model_hashes = configuration["model_artifacts_sha256"]

    if len(model_hashes) != 5:
        raise RuntimeError("Expected five model artifact hashes.")

    for name, expected in model_hashes.items():
        if sha256_file(ROOT / name) != expected:
            raise RuntimeError(f"Model artifact mismatch: {name}")

    if configuration["planned_complaints"] != 20:
        raise RuntimeError("Unexpected complaint count.")

    if configuration["planned_executions"] != 80:
        raise RuntimeError("Unexpected execution count.")

    if configuration["planned_architectures"] != [
        "gemini_only",
        "non_agent_baseline",
        "full_agent",
        "no_retrieval",
    ]:
        raise RuntimeError("Architecture order mismatch.")

    if configuration["cache_enabled"] is not False:
        raise RuntimeError("Caching must be disabled.")

    if configuration["application_max_attempts_per_request"] != 1:
        raise RuntimeError("Application retries must be disabled.")

    if configuration["automatic_routing_enabled"]:
        raise RuntimeError("Automatic routing must remain disabled.")

    if configuration["independent_verification_approved"]:
        raise RuntimeError("Independent approval must remain disabled.")

    print("PASS: Frozen files match approved checksums.")
    print("PASS: Five model artifact checksums match.")
    print("PASS: Architecture and safety configuration match.")
    print("Source revision:", revision[:7])
    print("Frozen configuration:", CONFIG_PATH)

    return configuration, revision


def execute(configuration, revision, total_cap):
    """Run the final comparison only with explicit authorization."""

    if total_cap is None or total_cap < 1:
        raise ValueError("A positive total-request cap is required.")

    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(
            "Tracked source changes must be committed before execution."
        )

    from dotenv import load_dotenv
    from src.evaluation.dataset_loader import load_evaluation_csv
    from src.evaluation.execution_journal import ExecutionJournal
    from src.evaluation.explanation_evidence import (
        ExplanationEvidenceRecorder,
    )
    from src.evaluation.four_way_comparison import FOUR_WAY_ORDER
    from src.evaluation.interleaved_four_way import (
        run_interleaved_four_way_comparison,
    )
    from src.evaluation.processor_factory import (
        build_experiment_processors,
    )
    from src.evaluation.results_export import (
        export_four_way_results,
    )
    from src.llm.gemini_client import GeminiClient
    from src.llm.gemini_only_baseline import GeminiOnlyBaseline
    from src.llm.strict_request_budget import StrictRequestBudget

    load_dotenv(ROOT / ".env", override=False)

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing.")

    dataset = load_evaluation_csv(DATASET_PATH)

    if len(dataset.complaints) != 20:
        raise RuntimeError("Expected exactly 20 frozen complaints.")

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "-" + revision[:7]
    )

    run_dir = PRIVATE_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    run_dir.chmod(0o700)

    journal = ExecutionJournal(run_dir / "journal.jsonl")
    recorder = ExplanationEvidenceRecorder()

    budget = StrictRequestBudget(
        max_total_attempts=total_cap,
        max_requests=8,
        window_seconds=60.0,
    )

    client = None
    try:
        client = GeminiClient(
            model=configuration["gemini_model"],
            use_cache=False,
            max_attempts=1,
            request_budget=budget,
        )

        processors = build_experiment_processors(client)
        processors["gemini_only"] = GeminiOnlyBaseline(client).run

        if set(processors) != set(FOUR_WAY_ORDER):
            raise RuntimeError("Incorrect four-way processor configuration.")

        wrapped = journal.wrap_processors(processors, recorder)

        report = run_interleaved_four_way_comparison(
            dataset,
            wrapped,
            budget,
        )

        entries = [
            json.loads(line)
            for line in journal.path.read_text().splitlines()
        ]

        expected_keys = {
            (name, complaint.complaint_id)
            for name in FOUR_WAY_ORDER
            for complaint in dataset.complaints
        }

        journal_keys = [
            (entry["variant"], entry["complaint_id"])
            for entry in entries
        ]

        if (
            len(entries) != 80
            or len(set(journal_keys)) != 80
            or set(journal_keys) != expected_keys
        ):
            raise RuntimeError("Incomplete execution journal.")

        completed_keys = {
            (entry["variant"], entry["complaint_id"])
            for entry in entries
            if entry["status"] == "COMPLETED"
        }

        evidence_keys = {
            (entry["variant"], entry["complaint_id"])
            for entry in recorder.records
        }

        if evidence_keys != completed_keys:
            raise RuntimeError("Evidence coverage mismatch.")

        if budget.aborted:
            raise RuntimeError("Request budget aborted.")

        timestamp = datetime.now(timezone.utc).isoformat()

        metadata = {
            "git_commit": revision,
            "dataset_sha256": EXPECTED_DATASET_HASH,
            "model_artifacts":
                configuration["model_artifacts_sha256"],
            "gemini_model": client.model,
            "cache_enabled": False,
            "routing_config": {
                "confidence_threshold": 0.85,
                "enable_automatic_routing": False,
                "independent_verification_approved": False,
            },
            "execution_timestamp_utc": timestamp,
            "request_budget": {
                "max_total_attempts": total_cap,
                "max_requests_per_window": 8,
                "window_seconds": 60,
                "attempts_recorded": budget.attempts,
                "aborted": budget.aborted,
            },
            "application_max_attempts_per_request": 1,
            "execution_journal": str(journal.path),
            "frozen_configuration_sha256":
                sha256_file(CONFIG_PATH),
        }

        export_four_way_results(
            report,
            evidence_records=recorder.records,
            metadata=metadata,
            output_dir=run_dir / "completed_results",
        )

        print("PASS: Final comparison completed and exported.")
        print("Completed results:", run_dir / "completed_results")
        print("Journal entries:", len(entries))
        print("Application request attempts:", budget.attempts)

    except BaseException:
        print("EXPERIMENT NOT ACCEPTED AS COMPLETE.")
        print("Any existing journal remains at:", journal.path)
        raise

    finally:
        if client is not None:
            client.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize live frozen evaluation.",
    )

    parser.add_argument(
        "--confirm-frozen-run",
        action="store_true",
        help="Additional live-execution confirmation.",
    )

    parser.add_argument(
        "--max-total-attempts",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    print("=== COMPLAINSENSE FINAL EXPERIMENT ===")
    configuration, revision = preflight()

    if not args.execute:
        print("PREFLIGHT ONLY: No evaluation performed.")
        print("Gemini API requests: 0")
        return

    if not args.confirm_frozen_run:
        parser.error(
            "Live execution requires --confirm-frozen-run."
        )

    execute(configuration, revision, args.max_total_attempts)


if __name__ == "__main__":
    main()
