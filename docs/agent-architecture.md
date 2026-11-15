# ComplainSense — AI Agent Architecture

Status: Proposed architecture (not yet implemented)

## 1. Objective

ComplainSense is an AI-assisted consumer complaint analysis and
routing system.

Its agent coordinates classification, semantic retrieval and
evidence verification before recommending a complaint category
or human review.

The system does not autonomously resolve customer disputes.

## 2. Agent Architecture

We use one Gemini-powered agent with bounded tool calling.

Available tools:

1. classify_complaint
2. retrieve_similar_cases
3. verify_evidence

The agent may select additional tools based on previous outputs.
Tool calls and decisions must be logged.

Final routing is controlled by deterministic validation rules.

## 3. Tool Contracts

### classify_complaint

Owner: Aymane

Input:
- complaint_id
- complaint_text

Output:
- predicted_category
- class_probabilities
- confidence
- influential_features

Implementation:
TF-IDF + Logistic Regression.

### retrieve_similar_cases

Owner: Aymane

Input:
- complaint_text
- top_k

Output:
- retrieved complaint IDs
- similarity scores
- supporting text excerpts

Implementation:
Sentence-Transformer embeddings and cosine similarity.

### verify_evidence

Owner: Ghizlane

Input:
- original complaint
- generated explanation
- cited evidence

Output:
- verification status
- supported claims
- unsupported claims

Implementation:
Source-span validation and evidence consistency checks.

## 4. Agent Execution Policy

- Maximum 5 tool calls per complaint.
- Maximum 2 retrieval attempts.
- No fabricated complaint IDs or model probabilities.
- Every factual explanation must be supported by evidence.
- Unknown or insufficiently supported cases go to human review.
- Every tool invocation is recorded for reproducibility.
- API responses are cached where appropriate.

## 5. Explainable Routing

Explainable Routing means the system returns both a decision
and the evidence supporting that decision.

Required output:

- complaint_id
- recommended_category
- classifier_confidence
- supporting_evidence
- generated_explanation
- verification_status
- final_decision
- escalation_reason
- agent_trace

Supported categories:

- debt_collection
- banking
- credit_reporting

Final decisions:

- ROUTE
- HUMAN_REVIEW

Classifier probabilities are not automatically calibrated.
Routing thresholds must be selected on development data.

Gemini explanations must not be presented as mathematical
explanations of Logistic Regression predictions.

## 6. Evaluation

Primary hypothesis:
At least 16 of 20 predefined complaints are correctly
classified or appropriately escalated.

Experiments:

1. Gemini-only baseline
2. Full ComplainSense system
3. ComplainSense without semantic retrieval

Secondary measurements:

- Macro-F1
- Escalation precision and recall
- Explanation grounding
- Agent tool-use correctness

The final 20-case evaluation set must be annotated and frozen
before evaluating the full system.

## 7. Limitations and Risks

- Category imbalance
- Noisy CFPB labels
- Unknown or out-of-scope complaints
- Potential overconfident predictions
- Unsupported LLM explanations
- Gemini API quotas
- Evaluation data leakage

The agent must escalate rather than invent an unsupported answer.

## 8. Team Responsibilities

Aymane:
- Development environment
- Dataset preparation
- Logistic Regression
- Semantic retrieval
- Tool interfaces
- Final integration

Ghizlane:
- Gemini agent controller
- Tool-calling logic
- Grounded explanations
- Evidence verification
- Routing and escalation
- Experimental evaluation

Shared:
- Evaluation annotations
- Integration testing
- Documentation
- Final report and defence
