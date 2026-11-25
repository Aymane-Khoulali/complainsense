"""Search the protected ComplainSense semantic retrieval index."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.common.evaluation_holdout import load_excluded_ids


ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "models/retrieval"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def load_retrieval_index():
    """Load and validate saved retrieval artifacts."""

    embeddings_path = INDEX_DIR / "embeddings.npy"
    cases_path = INDEX_DIR / "cases.csv"
    metadata_path = INDEX_DIR / "metadata.json"

    for path in (
        embeddings_path,
        cases_path,
        metadata_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing retrieval artifact: {path}"
            )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata["encoder"] != MODEL_NAME:
        raise ValueError("Retrieval encoder mismatch.")

    if sha256(embeddings_path) != metadata["embeddings_sha256"]:
        raise ValueError("Embedding checksum mismatch.")

    if sha256(cases_path) != metadata["cases_sha256"]:
        raise ValueError("Retrieval cases checksum mismatch.")

    manifest_path = (
        ROOT / "data/evaluation/exclusion_manifest.csv"
    )

    if (
        sha256(manifest_path)
        != metadata["exclusion_manifest_sha256"]
    ):
        raise ValueError("Exclusion manifest checksum mismatch.")

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False,
    )

    cases = pd.read_csv(
        cases_path,
        dtype=str,
        keep_default_na=False,
    )

    expected_shape = (
        metadata["record_count"],
        metadata["encoder_dimension"],
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Retrieval index shape mismatch.")

    if len(cases) != len(embeddings):
        raise ValueError("Retrieval case count mismatch.")

    if not cases["complaint_id"].is_unique:
        raise ValueError("Duplicate complaint IDs in retrieval index.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    protected_ids = load_excluded_ids()

    if set(cases["complaint_id"]) & protected_ids:
        raise ValueError(
            "Protected evaluation complaints found in retrieval index."
        )

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    encoder = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    return encoder, embeddings, cases


def retrieve_similar(
    text: str,
    top_k: int = 5,
    exclude_id: str | None = None,
) -> list[dict]:
    """Return similar historical complaints with real cosine scores."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint text must be non-empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    encoder, embeddings, cases = load_retrieval_index()

    query = encoder.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    scores = embeddings @ query

    order = np.argsort(-scores)

    results = []

    for index in order:
        case = cases.iloc[int(index)]
        complaint_id = case["complaint_id"]

        if exclude_id is not None and complaint_id == str(exclude_id):
            continue

        results.append({
            "complaint_id": complaint_id,
            "similarity_score": float(scores[index]),
            "supporting_excerpt": case["text"][:300].strip(),
        })

        if len(results) == top_k:
            break

    return results
