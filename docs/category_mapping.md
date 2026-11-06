# ComplainSense — Category Mapping

## Supported complaint categories

| CFPB Product | Internal Label |
|---|---|
| Debt collection | debt_collection |
| Checking or savings account | banking |
| Credit reporting or other personal consumer reports | credit_reporting |

## Out-of-scope complaints

All other CFPB product categories are outside the initial
ComplainSense classification scope.

Out-of-scope is an evaluation/routing outcome, not a fourth
logistic regression training class.

## Initial filtering rules

1. Require a nonempty consumer complaint narrative.
2. Require at least 30 whitespace-separated words.
3. Require a nonempty Complaint ID.
4. Remove duplicate complaint IDs.
5. Check for duplicate or near-duplicate narratives before splitting.
6. Preserve the original CFPB product label for traceability.

## Evaluation safeguards

- Freeze 20 manually reviewed evaluation cases before model training.
- Keep evaluation cases out of training and retrieval data.
- Include 15 in-scope and 5 ambiguous/out-of-scope cases.
- Never tune thresholds using the final evaluation cases.
- Document uncertain labels and annotation disagreements.
- Report observed performance, including failures.

## Dataset provenance

Source: CFPB Consumer Complaint Narratives Archive
Archive: CCDB_Export_16_March_2026.zip
CSV: CCDB_Export_16_March_2026.csv

Initial audit:
- 614,945 records
- 21,640 nonempty narratives
- 20,664 narratives containing at least 30 words
- 0 duplicate complaint IDs

Target usable records:
- debt_collection: 7,856
- banking: 3,315
- credit_reporting: 716

These counts precede narrative deduplication.
