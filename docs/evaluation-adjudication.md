# ComplainSense — Evaluation Adjudication

## Method

- 20 complaints independently annotated by Aymane Khoulali and Ghizlane Chahid.
- Supported labels: credit_reporting, debt_collection, banking, human_review.
- Initial agreement: 10/20 (50%).
- Initial disagreements: 10/20.
- Both reviewers subsequently approved all 10 resolutions.
- Original independent annotation files remain unchanged.
- Supporting evidence and reasons are inherited from a reviewer whose label matches the final decision; their textual accuracy still requires verification.

## Resolved disagreements

The reviewers jointly adjudicated all ten disagreements. The public protocol records aggregate agreement and the resolution method.

## Finalization checks

- [x] Both original reviews contain 20 complete annotations.
- [x] All 10 disagreements jointly approved.
- [ ] Verify supporting evidence against source narratives.
- [ ] Verify training and retrieval exclusion of evaluation cases and near-duplicates.
- [ ] Record file checksum and freeze version.
- [ ] Run final integrated evaluation only after freeze.
