# ComplainSense — Explainable Routing Specification

Status: Proposed design, not yet implemented.

## Objective

For every complaint, ComplainSense must provide an
evidence-supported routing recommendation or explain why
human review is necessary.

The system does not automatically resolve financial disputes.

## Supported Categories

- debt_collection
- banking
- credit_reporting

## Agent Actions

ROUTE:
Recommend a supported complaint category.

RETRIEVE_MORE:
Request additional evidence within the agent's tool-call limits.

HUMAN_REVIEW:
Escalate when evidence is insufficient, contradictory,
out of scope, or the agent reaches its execution limits.

RETRIEVE_MORE is an intermediate action, not a final decision.

## Routing Requirements

A ROUTE decision requires:

1. A supported predicted category.
2. Classifier confidence meeting a development-tuned threshold.
3. Evidence from the original complaint supporting the category.
4. A verified explanation without unsupported factual claims.

Otherwise, the agent may retrieve additional evidence or
recommend human review.

Historical similarity alone must not override the evidence
contained in the original complaint.

## Explainability Requirements

Every result must contain:

- Complaint ID
- Recommended category
- Classifier confidence
- Relevant complaint evidence
- Influential classification features
- Retrieved case references, when available
- Human-readable explanation
- Evidence verification result
- Final routing decision
- Escalation reason, when applicable
- Agent execution trace

## Evidence Sources

Primary:
The original consumer complaint.

Secondary:
Retrieved historical complaints and their identifiers.

Retrieved complaints provide context, not proof that the
current complaint belongs to a particular category.

## Confidence and Calibration

Logistic Regression produces class probabilities, but
these must not automatically be treated as calibrated
real-world confidence.

Thresholds must be established using development data.

The final 20-case evaluation set must remain untouched
during threshold selection.

## Escalation Conditions

Recommend HUMAN_REVIEW when:

- The complaint cannot reliably be assigned to a supported category.
- The evidence is insufficient or contradictory.
- The explanation contains unresolved unsupported claims.
- The classifier's confidence is below the selected threshold.
- The agent reaches its execution limits.
- A required tool fails and the system cannot justify routing.

## Evaluation

Measure:

1. Correct routing or escalation on 20 predefined cases.
2. Escalation precision and recall.
3. Evidence-grounding accuracy.
4. Agent tool-use correctness.
5. Changes after removing semantic retrieval.

Primary hypothesis:
At least 16 out of 20 correct routing or escalation decisions.

## Limitations

A high classifier probability does not guarantee that
a complaint belongs to a supported category.

Evidence verification cannot establish the legal validity
of a customer's claims.

The system produces decision-support recommendations,
not binding financial decisions.
