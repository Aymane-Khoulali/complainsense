import csv
import random
import zipfile
from io import TextIOWrapper
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path.home() / "Downloads/CCDB_Export_16_March_2026.zip"
CLEAN = ROOT / "data/processed/complaints_clean.csv"
OUTPUT = ROOT / "data/evaluation/candidates.csv"

SEED = 42
rng = random.Random(SEED)

TARGETS = {
    "credit_reporting": 16,
    "debt_collection": 8,
    "banking": 6,
}

def main():
    df = pd.read_csv(CLEAN, dtype={"complaint_id": str})

    selected = []

    for label, count in TARGETS.items():
        subset = df[df["label"] == label]
        sample = subset.sample(n=count, random_state=SEED)

        for _, row in sample.iterrows():
            selected.append({
                "complaint_id": str(row["complaint_id"]),
                "text": row["text"],
                "source_label": label,
                "expected_decision": "",
                "review_notes": "",
            })

    # Select out-of-scope examples from the original archive.
    supported = {
        "Debt collection",
        "Checking or savings account",
        "Credit reporting or other personal consumer reports",
    }

    candidates = []

    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open(archive.namelist()[0]) as file:
            reader = csv.DictReader(
                TextIOWrapper(file, encoding="utf-8-sig")
            )

            for row in reader:
                product = row["Product"].strip()
                text = row["Consumer complaint narrative"].strip()

                if product in supported or len(text.split()) < 30:
                    continue

                candidates.append({
                    "complaint_id": row["Complaint ID"].strip(),
                    "text": " ".join(text.split()),
                    "source_label": "out_of_scope",
                    "expected_decision": "",
                    "review_notes": f"Original product: {product}",
                })

    # Choose across distinct products for a more varied
    # out-of-scope evaluation.
    rng.shuffle(candidates)

    seen_products = set()
    seen_ids = {item["complaint_id"] for item in selected}
    seen_texts = {" ".join(item["text"].casefold().split()) for item in selected}

    def add_candidate(candidate):
        complaint_id = candidate["complaint_id"]
        normalized_text = " ".join(candidate["text"].casefold().split())

        if not complaint_id or complaint_id in seen_ids:
            return False
        if normalized_text in seen_texts:
            return False

        selected.append(candidate)
        seen_ids.add(complaint_id)
        seen_texts.add(normalized_text)
        return True

    # First select one complaint per distinct out-of-scope product.
    out_of_scope_count = 0

    for candidate in candidates:
        product = candidate["review_notes"]
        if product not in seen_products and add_candidate(candidate):
            seen_products.add(product)
            out_of_scope_count += 1

        if out_of_scope_count == 10:
            break

    # If fewer than 10 products exist, fill from other complaints.
    if out_of_scope_count < 10:
        for candidate in candidates:
            if add_candidate(candidate):
                out_of_scope_count += 1

            if out_of_scope_count == 10:
                break

    if out_of_scope_count != 10:
        raise ValueError(
            f"Only {out_of_scope_count} valid out-of-scope candidates found"
        )

    result = pd.DataFrame(selected)
    result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)

    print("=== EVALUATION CANDIDATES ===")
    print(result["source_label"].value_counts())
    print(f"\nTotal candidates: {len(result)}")
    print(f"Unique IDs: {result['complaint_id'].nunique()}")
    print(f"Saved: {OUTPUT}")
    print("\nThese candidates require manual review.")

if __name__ == "__main__":
    main()
