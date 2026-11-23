"""Protect the frozen ComplainSense evaluation holdout."""

from pathlib import Path
import hashlib

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST = (
    PROJECT_ROOT / "data/evaluation/exclusion_manifest.csv"
)

FROZEN_SHA256 = (
    "e7e9ec9e9562b7a064d50dc902f01a3188bf325c7a58"
    "a520c0be38002553dd97"
)

EXPECTED_PROTECTED_IDS = 41


def load_excluded_ids(
    manifest_path: str | Path = DEFAULT_MANIFEST,
) -> set[str]:
    """Load and verify the frozen exclusion manifest."""

    path = Path(manifest_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Exclusion manifest not found: {path}"
        )

    actual_sha256 = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_sha256 != FROZEN_SHA256:
        raise ValueError(
            "Frozen exclusion manifest checksum mismatch."
        )

    manifest = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
    )

    required = {"complaint_id", "exclusion_reason"}

    if not required.issubset(manifest.columns):
        raise ValueError(
            "Exclusion manifest has missing columns."
        )

    ids = manifest["complaint_id"].str.strip()

    if ids.eq("").any():
        raise ValueError("Empty complaint ID detected.")

    if ids.duplicated().any():
        raise ValueError("Duplicate complaint IDs detected.")

    if len(ids) != EXPECTED_PROTECTED_IDS:
        raise ValueError(
            f"Expected {EXPECTED_PROTECTED_IDS} protected IDs, "
            f"found {len(ids)}."
        )

    return set(ids)


def exclude_evaluation_cases(
    dataframe: pd.DataFrame,
    manifest_path: str | Path = DEFAULT_MANIFEST,
) -> pd.DataFrame:
    """Exclude frozen evaluation and near-duplicate IDs."""

    if "complaint_id" not in dataframe.columns:
        raise ValueError("Missing complaint_id column.")

    excluded_ids = load_excluded_ids(manifest_path)

    filtered = dataframe.loc[
        ~dataframe["complaint_id"]
        .astype(str)
        .str.strip()
        .isin(excluded_ids)
    ].copy()

    filtered.reset_index(drop=True, inplace=True)

    remaining_ids = set(
        filtered["complaint_id"].astype(str).str.strip()
    )

    if remaining_ids & excluded_ids:
        raise RuntimeError(
            "Evaluation holdout exclusion failed."
        )

    return filtered
