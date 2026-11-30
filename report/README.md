# ComplainSense
## Intelligent Consumer Complaint Analysis and Explainable Routing

**Artificial Intelligence Course Project**
**Université Internationale de Rabat — 2026–2027**

**Authors:** Aymane Khoulali and Ghizlane Chahid

**Project type:** Academic research prototype and experimental evaluation

---

## Abstract

ComplainSense is an AI-assisted decision-support system for analyzing
consumer financial complaints. It combines supervised machine learning,
semantic retrieval, large language models, evidence-based explanations,
and deterministic routing controls.

The project investigates whether agentic orchestration and retrieval
provide measurable improvements over simpler complaint-classification
architectures.

Four architectures were evaluated against a frozen set of 20 manually
reviewed complaints: Gemini-only, a non-agent hybrid baseline, a full
agent with retrieval, and an agent without retrieval.

On the 15 category-labeled complaints, Gemini-only achieved 93.3%
category accuracy. The non-agent baseline and full agent each achieved
80.0%, and the no-retrieval architecture achieved 73.3%.

The full agent did not improve category accuracy over the non-agent
baseline. The hybrid architectures escalated every complaint because
automatic routing was intentionally disabled. Gemini-only achieved
70% routing accuracy but incorrectly routed all five reference
human-review complaints.

The results illustrate the distinction between classification
performance, routing safety, explanation verification, and technical
reliability. Given the limited evaluation size, the findings are
descriptive rather than evidence of production-level generalization.

**Keywords:** Consumer complaints, machine learning, artificial
intelligence, LLM, AI agents, retrieval, explainability, routing,
experimental evaluation.

---

## 1. Introduction

Financial institutions and consumer-protection organizations receive
complaints covering different products, disputes, and service failures.

Manually examining and categorizing these complaints can require
substantial effort. Automated classification can help identify the
appropriate category, but misclassification and unsupported routing
decisions create operational risks.

Large language models can generate natural-language explanations,
while supervised classifiers provide a conventional, reproducible
categorization approach. Retrieval systems can supply relevant
historical complaint context.

ComplainSense explores how these components can work together
without allowing an LLM to bypass deterministic routing safeguards.

### 1.1 Problem statement

The principal challenge is to develop a complaint-analysis system
that produces useful category recommendations, supports its explanations
with complaint evidence, and escalates cases when routing is not
authorized.

The project does not autonomously resolve disputes or make binding
financial decisions.

### 1.2 Objectives

- Classify complaints into supported financial categories.
- Retrieve similar historical complaints when appropriate.
- Generate readable, evidence-linked explanations.
- Verify source excerpts and assess explanation consistency.
- Apply deterministic routing and human-review safeguards.
- Compare agentic and non-agentic architectures empirically.

### 1.3 Research questions

**RQ1:** How does direct Gemini classification compare with a trained
supervised classifier in a hybrid pipeline?

**RQ2:** Does an agent controller improve observed classification or
operational outcomes?

**RQ3:** What changes when semantic retrieval is removed from the
agent architecture?

**RQ4:** How do the architectures differ in technical reliability,
escalation behavior, and automated explanation support?

---

## 2. Dataset and Data Preparation

### 2.1 Data source

The project uses the Consumer Financial Protection Bureau (CFPB)
Consumer Complaint Database, with a development archive dated
March 16, 2026.

The initial dataset audit documented:

| Dataset characteristic | Count |
|---|---:|
| Original records | 614,945 |
| Nonempty complaint narratives | 21,640 |
| Narratives containing at least 30 words | 20,664 |
| Duplicate complaint IDs in initial audit | 0 |

These are initial-audit counts, not the final trained sample size.

### 2.2 Target classes

| CFPB product grouping | Internal category |
|---|---|
| Checking or savings account | `banking` |
| Credit reporting or other personal consumer reports | `credit_reporting` |
| Debt collection | `debt_collection` |

Other products and ambiguous complaints may require human review.
Human review is an evaluation/routing outcome, not a fourth
Logistic Regression training class.

### 2.3 Preprocessing

The documented data-preparation policy includes removing records
without complaint narratives, requiring at least 30 words, retaining
valid complaint identifiers, checking duplicates, and preserving
original CFPB product labels for traceability.

Final evaluation complaints were excluded from training and
retrieval resources according to the frozen experimental protocol.

### 2.4 Frozen evaluation set

The held-out evaluation contained 20 manually reviewed complaints.

| Reference outcome | Number |
|---|---:|
| Banking | 3 |
| Credit reporting | 8 |
| Debt collection | 4 |
| Human review | 5 |
| **Total** | **20** |

This dataset was frozen before the final four-way evaluation.
Final-holdout outcomes were not used to tune the models or
routing thresholds.

---

## 3. System Architecture

ComplainSense combines conventional machine learning and
LLM-assisted processing.

### 3.1 Supervised classification

The non-LLM classifier uses TF-IDF representations and Logistic
Regression to predict one of the three supported categories.

The classification interface returns the predicted category,
class probabilities, confidence, and influential features.

Classifier probabilities are not assumed to be automatically
calibrated real-world confidence estimates.

### 3.2 Semantic retrieval

Semantic retrieval uses Sentence-Transformer embeddings and
similarity search to identify relevant historical complaints.

Retrieved cases include identifiers, similarity scores, and
supporting excerpts.

Historical examples provide context but do not independently
prove the category of a new complaint.

### 3.3 Gemini and the agent controller

Gemini supports structured planning, explanation generation,
and semantic verification.

In the evaluated full-agent configuration, the agent was
restricted to three tool calls and one retrieval attempt.

The implementation uses explicit tool contracts and bounded
execution rather than allowing unrestricted tool invocation.

### 3.4 Explainable processing

The downstream pipeline produces a category recommendation,
a human-readable explanation, supporting evidence, and a
semantic-verification assessment.

Source spans are checked against the original complaint.
The semantic verifier evaluates whether the explanation
contains unsupported material claims.

Automated verification is distinct from independent human review.

### 3.5 Deterministic routing

Final routing is controlled by Python policy checks rather
than by Gemini alone.

The evaluated hybrid systems had:

- Automatic routing disabled.
- Independent routing approval disabled.
- A configured confidence threshold of 0.85.
- Fail-closed escalation to human review.

As a result, the hybrid systems could produce category
recommendations but were not authorized to dispatch
complaints automatically.

---

## 4. Experimental Methodology

### 4.1 Compared architectures

**Architecture A — Gemini-only:** Direct structured Gemini
classification without the trained ML classifier, retrieval,
or agent controller.

**Architecture B — Non-agent hybrid:** TF-IDF/Logistic Regression
classification followed by explanation and verification, without
Gemini-directed tool planning or historical-case retrieval.

**Architecture C — Full agent:** Bounded Gemini-directed tool
orchestration with classification, semantic retrieval, explanation,
and verification.

**Architecture D — No-retrieval agent:** The agent architecture
with semantic retrieval disabled.

### 4.2 Execution protocol

All four architectures processed the same 20 frozen complaints.

The runner rotated architecture order across cases to avoid
always giving one architecture the same execution position.

The experiment used Gemini model `gemini-3.5-flash-lite`, with
application-level caching disabled and one application attempt
per request.

A shared rate budget and a lifetime request cap controlled
application-level request attempts.

The final experiment recorded 80 architecture-case executions
and 235 Gemini request attempts.

A durable execution journal preserved execution evidence.
Completed results were exported with SHA-256 checksums.

### 4.3 Metrics

The study distinguishes:

1. Category recommendation accuracy on the 15 category-labeled cases.
2. Correct final routing or human-review decisions on all 20 cases.
3. Technical processing failures.
4. Explanation evidence and automated verification coverage.
5. Paired, case-level correctness differences.

Missing category predictions are counted as incorrect when
reporting accuracy over the 15 reference category cases.

The final report does not treat routing accuracy as interchangeable
with classification accuracy.

---

## 5. Experimental Results

### 5.1 Classification accuracy

| Architecture | Correct / 15 | Accuracy |
|---|---:|---:|
| Gemini-only | 14/15 | **93.3%** |
| Non-agent hybrid | 12/15 | 80.0% |
| Full agent | 12/15 | 80.0% |
| No-retrieval agent | 11/15 | 73.3% |

For hybrid architectures, recommended categories were recovered
from the saved explanation-evidence artifacts because the
routing-summary records did not expose those categories when
the final decision was `HUMAN_REVIEW`.

No additional inference was performed to recover these results.

### 5.2 Per-class results

| Category | Gemini-only | Non-agent | Full agent | No retrieval |
|---|---:|---:|---:|---:|
| Banking (3) | 3/3 | 3/3 | 3/3 | 2/3 |
| Credit reporting (8) | 8/8 | 6/8 | 6/8 | 6/8 |
| Debt collection (4) | 3/4 | 3/4 | 3/4 | 3/4 |

The full agent and non-agent hybrid produced identical
correct/incorrect outcomes across all 15 category-labeled cases.

The no-retrieval system had one missing banking prediction.

### 5.3 Routing outcomes

| Architecture | Routing accuracy | Human reviews | Incorrect routes |
|---|---:|---:|---:|
| Gemini-only | 70.0% | 0 | 6 |
| Non-agent | 25.0% | 20 | 0 |
| Full agent | 25.0% | 20 | 0 |
| No retrieval | 25.0% | 20 | 0 |

All hybrid architectures escalated every complaint because of
their configured safety policy.

Gemini-only routed all 20 complaints, including all five cases
whose reference outcome required human review.

The architectures therefore did not have equivalent automatic
routing permissions.

### 5.4 Explanation verification

| Architecture | Generated explanations | Automated supported verdicts |
|---|---:|---:|
| Gemini-only | Not applicable | Not applicable |
| Non-agent | 20/20 | 20/20 |
| Full agent | 20/20 | 19/20 |
| No retrieval | 19/20 | 17/20 |

These verdicts reflect automated semantic assessment. They do
not constitute independent human verification.

The no-retrieval architecture had one recognized processing
failure.

### 5.5 Original research hypothesis

The original hypothesis proposed at least 16 correct final
routing or escalation decisions among the 20 complaints.

The observed results were:

- Gemini-only: 14/20 correct.
- Non-agent: 5/20 correct.
- Full agent: 5/20 correct.
- No retrieval: 5/20 correct.

**The original 16/20 routing hypothesis was not achieved by
any evaluated architecture.**

For the hybrid architectures, this result is strongly affected
by the intentional prohibition of automatic routing.

---

## 6. Discussion

### 6.1 Does agent orchestration improve classification?

Not in this evaluation.

The full agent and non-agent baseline each classified 12 of
15 category-labeled complaints correctly, with identical
case-level correctness outcomes.

This experiment does not demonstrate a category-accuracy benefit
from adding agent-directed orchestration.

### 6.2 Does retrieval improve performance?

The full agent correctly categorized one more case than the
no-retrieval variant.

However, the difference was associated with a missing
no-retrieval prediction. It does not prove a general causal
improvement from semantic retrieval.

### 6.3 How should routing safety be interpreted?

The Gemini-only baseline achieved the strongest category
accuracy but did not appropriately escalate any of the five
reference human-review cases.

The hybrid systems avoided automatic routes entirely, but
escalated 15 category-labeled cases that did not require
human review according to the reference annotations.

This illustrates a trade-off between permissive classification
and conservative escalation.

### 6.4 Explanation grounding and traceability

The hybrid systems generated explanations with recorded evidence
and automated verification outcomes.

These records improve auditability and support subsequent human
assessment, but the automated verdicts alone cannot establish
explanation correctness.

---

## 7. Limitations

The study has several important limitations:

- The final holdout contains only 20 cases.
- Category frequencies are unequal.
- The routing permissions differ between architectures.
- Automated semantic verification is not independent human review.
- One no-retrieval case experienced a processing failure.
- Observed accuracy differences are small in absolute case counts.
- Request-attempt counts do not measure monetary API cost.
- The results do not establish production readiness or
  general architectural superiority.

We make no statistical significance or general population-level
performance claim from this small final holdout.

---

## 8. Conclusion and Future Work

ComplainSense successfully integrates supervised complaint
classification, semantic retrieval, Gemini-based orchestration,
evidence-linked explanations, semantic verification, and
deterministic routing controls.

The frozen evaluation showed that Gemini-only achieved the
highest observed category accuracy, while the full agent
did not outperform the non-agent baseline on the tested cases.

The hybrid architectures demonstrated conservative escalation
behavior, but their disabled automatic routing prevented
meaningful measurement of operational auto-routing effectiveness.

Future work may include larger independently annotated evaluation
sets, human explanation-quality assessment, development-set
confidence calibration, and controlled evaluation of automatic
routing after independent safety approval.

The contribution of this project is an auditable AI-assisted
complaint analysis prototype with a reproducible experimental
comparison and transparent reporting of its limitations.

---

## 9. Reproducibility and Supporting Material

**Final evaluation date:** November 30, 2026.

**Executed source commit:** `3747317`.

**Final results documentation commit:** `e7d489b`.

**Frozen ground-truth SHA-256:**

`94f2d6244cd3ea43d815ac623004ae88f668461cd079b891aba8cbaa1d866bb2`

**Detailed supporting documents:**

- [Experimental Methodology](../docs/experimental-analysis-methodology.md)
- [Final Experimental Results](../docs/final-experimental-results.md)
- [Dataset Category Mapping](../docs/category_mapping.md)
- [Evaluation Freeze](../docs/evaluation-freeze.md)
- [Evaluation Adjudication](../docs/evaluation-adjudication.md)
- [Agent Architecture Design](../docs/agent-architecture.md)
- [Explainable Routing Specification](../docs/explainable-routing.md)

The agent architecture and routing specification linked above include
earlier proposed-design material. The final evaluated configuration,
experimental methodology, and results take precedence where those
historical proposals differ from the implemented system.

The immutable experiment results are stored privately on the
experiment machine, outside public Git version control.
