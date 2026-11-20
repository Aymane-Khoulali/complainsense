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

| Complaint ID | Aymane | Ghizlane | Final label |
|---|---|---|---|
| 20755682 | human_review | credit_reporting | human_review |
| 19976067 | human_review | credit_reporting | credit_reporting |
| 19972811 | human_review | credit_reporting | credit_reporting |
| 20387549 | human_review | credit_reporting | credit_reporting |
| 19886672 | credit_reporting | debt_collection | credit_reporting |
| 20383404 | credit_reporting | debt_collection | debt_collection |
| 20108916 | credit_reporting | banking | banking |
| 20505648 | human_review | banking | human_review |
| 20479761 | human_review | banking | human_review |
| 20780232 | credit_reporting | human_review | human_review |

## Finalization checks

- [x] Both original reviews contain 20 complete annotations.
- [x] All 10 disagreements jointly approved.
- [ ] Verify supporting evidence against source narratives.
- [ ] Verify training and retrieval exclusion of evaluation cases and near-duplicates.
- [ ] Record file checksum and freeze version.
- [ ] Run final integrated evaluation only after freeze.
