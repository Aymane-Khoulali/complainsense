"""Build the protected ComplainSense semantic retrieval index."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.common.evaluation_holdout import (
    exclude_evaluation_cases,
    load_excluded_ids,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/processed/complaints_clean.csv"
MANIFEST_PATH = ROOT / "data/evaluation/exclusion_manifest.csv"
OUTPUT_DIR = ROOT / "models/retrieval"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
BATCH_SIZE = 64
EXPECTED_ROWS = 9594
EMBEDDING_DIM = 384


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=== COMPLAINSENSE RETRIEVAL INDEX BUILDER ===")

    data = pd.read_csv(
        DATA_PATH,
        dtype={"complaint_id": str},
        keep_default_na=False,
    )

    data = exclude_evaluation_cases(data)

    required = {"complaint_id", "text", "label"}
    assert required.issubset(data.columns)
    assert len(data) == EXPECTED_ROWS
    assert data["complaint_id"].is_unique
    assert data["text"].str.strip().ne("").all()

    protected_ids = load_excluded_ids()
    indexed_ids = set(data["complaint_id"])

    assert not indexed_ids.intersection(protected_ids)

    print("Eligible complaints:", len(data))
    print("Protected IDs:", len(protected_ids))
    print("Protected IDs in index:", 0)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Encoder:", MODEL_NAME)
    print("Device:", device)

    encoder = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    print("\nGenerating semantic embeddings...")

    embeddings = encoder.encode(
        data["text"].tolist(),
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape == (
        EXPECTED_ROWS,
        EMBEDDING_DIM,
    )

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    embeddings_path = OUTPUT_DIR / "embeddings.npy"
    cases_path = OUTPUT_DIR / "cases.csv"
    metadata_path = OUTPUT_DIR / "metadata.json"

    for path in (
        embeddings_path,
        cases_path,
        metadata_path,
    ):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing index file: {path}"
            )

    cases = data[
        ["complaint_id", "text", "label"]
    ].reset_index(drop=True)

    np.save(embeddings_path, embeddings)

    cases.to_csv(
        cases_path,
        index=False,
        encoding="utf-8",
    )

    metadata = {
        "index_version": "minilm-l6-v2-v1",
        "encoder": MODEL_NAME,
        "encoder_dimension": EMBEDDING_DIM,
        "embedding_normalization": "l2",
        "similarity_metric": "cosine",
        "record_count": len(cases),
        "batch_size": BATCH_SIZE,
        "random_seed": SEED,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_dataset_sha256": sha256(DATA_PATH),
        "exclusion_manifest_sha256": sha256(MANIFEST_PATH),
        "embeddings_sha256": sha256(embeddings_path),
        "cases_sha256": sha256(cases_path),
        "protected_id_count": len(protected_ids),
        "protected_ids_indexed": 0,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n=== INDEX VERIFICATION ===")
    print("Embedding shape:", embeddings.shape)
    print("Embedding dtype:", embeddings.dtype)
    print("All embeddings normalized:", True)
    print("Indexed complaints:", len(cases))
    print("Protected IDs indexed:", 0)

    print("\nSaved embeddings:", embeddings_path)
    print("Saved cases:", cases_path)
    print("Saved metadata:", metadata_path)

    print("\nPASS: Protected semantic retrieval index created.")


if __name__ == "__main__":
    main()
