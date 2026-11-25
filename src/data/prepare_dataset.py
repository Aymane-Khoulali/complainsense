import csv
import hashlib
import json
import os
import re
import zipfile
from collections import Counter
from io import TextIOWrapper
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(
    os.environ.get(
        "COMPLAINSENSE_DATA_ARCHIVE",
        str(
            Path.home()
            / "Downloads/CCDB_Export_16_March_2026.zip"
        ),
    )
)
OUTPUT = ROOT / "data/processed/complaints_clean.csv"
AUDIT = ROOT / "data/processed/preprocessing_audit.json"

CATEGORY_MAP = {
    "Debt collection": "debt_collection",
    "Checking or savings account": "banking",
    "Credit reporting or other personal consumer reports": "credit_reporting",
}

def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()

def main():
    records = []
    stats = Counter()
    seen_ids = set()
    seen_texts = set()

    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open(archive.namelist()[0]) as file:
            reader = csv.DictReader(
                TextIOWrapper(file, encoding="utf-8-sig")
            )

            for row in reader:
                stats["total"] += 1

                complaint_id = row["Complaint ID"].strip()
                product = row["Product"].strip()
                text = normalize_text(
                    row["Consumer complaint narrative"]
                )

                if not complaint_id or not text:
                    stats["missing_id_or_text"] += 1
                    continue

                if len(text.split()) < 30:
                    stats["too_short"] += 1
                    continue

                if complaint_id in seen_ids:
                    stats["duplicate_ids"] += 1
                    continue

                seen_ids.add(complaint_id)

                if product not in CATEGORY_MAP:
                    stats["out_of_scope"] += 1
                    continue

                text_hash = hashlib.sha256(
                    text.casefold().encode("utf-8")
                ).hexdigest()

                if text_hash in seen_texts:
                    stats["duplicate_narratives"] += 1
                    continue

                seen_texts.add(text_hash)

                records.append({
                    "complaint_id": complaint_id,
                    "text": text,
                    "original_product": product,
                    "label": CATEGORY_MAP[product],
                    "text_hash": text_hash,
                })

    df = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT, index=False)

    stats["clean_records"] = len(df)
    stats["category_counts"] = df["label"].value_counts().to_dict()

    AUDIT.write_text(json.dumps(dict(stats), indent=2))

    print("=== COMPLAINSENSE PREPROCESSING ===")
    print(f"Clean records: {len(df):,}")
    print(df["label"].value_counts())
    print(f"\nSaved: {OUTPUT}")
    print(f"Audit: {AUDIT}")

if __name__ == "__main__":
    main()
