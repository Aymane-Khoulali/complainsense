# ComplainSense — Evaluation Freeze

Freeze date (UTC): 2026-11-20T09:58:34.646980+00:00

## Final evaluation

- 20 independently reviewed complaints
- 10 initial agreements and 10 jointly adjudicated disagreements
- Final distribution: 8 credit_reporting, 4 debt_collection, 3 banking, 5 human_review
- Initial observed agreement: 50%

## Leakage prevention

- 20 evaluation IDs reserved
- 21 additional candidate IDs excluded by conservative character TF-IDF screening at similarity >= 0.75
- 36 total exclusions from the 9,630-row cleaned corpus
- 9,594 eligible training/retrieval candidates
- Screening is a safeguard, not a guarantee against all leakage

## Frozen files and SHA-256

- `data/evaluation/final_ground_truth.csv`: `94f2d6244cd3ea43d815ac623004ae88f668461cd079b891aba8cbaa1d866bb2`
- `data/evaluation/exclusion_manifest.csv`: `e7e9ec9e9562b7a064d50dc902f01a3188bf325c7a58a520c0be38002553dd97`

## Rules

1. Do not modify the frozen ground-truth labels or narratives.
2. Exclude all manifest IDs from training, validation, threshold tuning, and retrieval indexing.
3. Do not tune models or prompts on the final 20-case evaluation.
4. Verify checksums before the final experiment.
5. Document any justified change as a new evaluation version.

## Status

Ground truth and exclusion manifest frozen by checksum. ML pipeline enforcement and final evaluation remain pending.
