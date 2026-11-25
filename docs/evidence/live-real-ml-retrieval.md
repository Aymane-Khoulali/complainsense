# Live Gemini-Triggered Semantic Retrieval

Date: 2026-11-25
Scenario: FICTIONAL-LIVE-AMBIGUOUS-001

## Complaint

A debt collection agency claims I owe money for an account
I do not recognize. The same debt also appears on my credit
report as a delinquent account. I disputed the information
with both companies, but neither has explained whether the
debt belongs to me or corrected the credit report.

## Results

- Gemini planner status: FINISHED
- Real ML classification: debt_collection
- Classifier confidence: 0.8684
- Real classification calls: 1
- Real retrieval calls: 1
- Retrieved cases: 5
- Protected evaluation IDs retrieved: 0
- Automatic routing performed: No
- Frozen evaluation complaint used as input: No

## Retrieved Cases

| Complaint ID | Cosine similarity |
|---|---:|
| 20800913 | 0.8072 |
| 20582403 | 0.8009 |
| 20117494 | 0.7943 |
| 20292881 | 0.7866 |
| 20048239 | 0.7765 |

## Gemini Agent Decisions

1. CALL_TOOL classify_complaint
2. TOOL_RESULT classify_complaint
3. CALL_TOOL retrieve_similar_cases
4. TOOL_RESULT retrieve_similar_cases
5. FINISH
6. FINISHED

Gemini chose retrieval because the complaint involved both
a collection agency and an inaccurate credit report.

## Interpretation

PASS: Live Gemini independently selected and executed real
semantic retrieval after real Logistic Regression classification.

A temporary HTTP 503 error occurred but was recovered through
the client's retry mechanism.

This run validates agent-controlled retrieval, not downstream
explanation generation, semantic verification, or final routing.

Embedding similarity is not proof that historical complaints
establish facts about the current complaint.
