# ComplainSense — Experimental Analysis and Methodology

**Scope:** Four-way architectural comparison, V4/V5 rejection
analysis, experimental safeguards, and Source V8 lessons.

**Status:** Methodology and historical analysis. Final
comparative performance measurements are not reported here.

## 1. Motivation and Research Questions

ComplainSense investigates whether agentic orchestration and
semantic retrieval provide measurable benefits over simpler
approaches to consumer financial complaint classification.

We examine four architectures to separate the value of direct
LLM classification, supervised machine learning, agent-directed
tool use, and retrieval augmentation.

The main research questions are:

- RQ1: How does standalone Gemini classification compare with
  a hybrid pipeline using a trained supervised classifier?
- RQ2: Does agent-directed tool orchestration change
  classification and operational outcomes?
- RQ3: What is the contribution of semantic retrieval when the
  remainder of the agent architecture is held constant?
- RQ4: How reliably do the architectures execute, abstain,
  explain decisions, and handle failures?

The evaluation must distinguish model quality from
infrastructure reliability and routing-policy restrictions.

## 2. Compared Architectures

### A. Gemini-Only Baseline

The Gemini-only architecture sends the original complaint
text to Gemini using a versioned classification prompt.

Gemini returns one of:

- banking
- debt_collection
- credit_reporting
- human_review

The result is validated against a strict schema. Missing,
malformed, or failed responses fall back to human review.

This baseline does not invoke Logistic Regression, TF-IDF
features, semantic retrieval, or the agent controller.

Its purpose is to assess direct LLM classification without
the additional components of the hybrid architecture.

A category mapped to ROUTE is an experimental prediction,
not authorization for real-world automatic dispatch.

### B. Non-Agent Hybrid Baseline

The non-agent baseline uses the trained TF-IDF and Logistic
Regression classifier without Gemini-directed tool planning
or semantic historical-case retrieval.

The downstream hybrid pipeline may still use Gemini to
generate and assess explanations.

Therefore, this architecture is a non-agent-planning
baseline, not necessarily an LLM-free baseline.

Its purpose is to evaluate the supervised classifier and
downstream processing without agent-directed tool selection.

### C. Full Agent With Retrieval

The full architecture uses Gemini as a bounded planner.
It can request the trained classifier and, when appropriate,
retrieve semantically similar historical complaints using
the Sentence-Transformer-based retrieval system.

The controller executes available tools, records outcomes,
and enforces execution limits.

The downstream pipeline generates an explanation, checks
supporting source spans, performs semantic assessment, and
applies deterministic routing-policy checks.

Its purpose is to investigate the effects of agentic
orchestration and access to retrieval context.

### D. Agent Without Retrieval

This ablation retains the agent-based workflow and trained
classification component but makes retrieval unavailable.

The planner and controller must agree on the available
tool set so the planner does not request a disabled tool.

The purpose is to isolate the contribution of semantic
retrieval as closely as the architecture permits.

A meaningful retrieval ablation requires consistent model
versions, prompts, datasets, execution limits, and other
relevant settings across the two agent variants.

## 3. Controlled Experimental Design

### 3.1 Identical Evaluation Inputs

All four architectures must process the same approved
complaint texts, with consistent reference decisions and
metric definitions.

Reference labels must never be passed to the processor.

Model outputs must be collected before scoring against the
reference annotations.

The frozen final evaluation cases are excluded from
development, configuration changes, and prompt tuning.

Protected or near-duplicate case IDs must remain excluded
from training and retrieval according to the agreed protocol.

### 3.2 Interleaved Execution

Rather than execute every complaint for architecture A,
then every complaint for architecture B, execution rotates
the ordering of the four variants across complaints.

The integration branch includes an interleaved four-way
evaluation runner.

Interleaving is intended to reduce systematic differences
associated with execution order, such as temporal API
conditions or request-budget pressure.

It does not guarantee equal network conditions or identical
LLM outputs. Executed variant order must be recorded.

### 3.3 API Request Budgeting

External Gemini attempts are governed by a shared rolling
request budget.

The budget reserves capacity for an API attempt and can
abort additional attempts when execution must stop.

The integration implementation includes explicit rejection
handling for request-budget aborts.

Request-budget parameters, retry policy, aborted state,
and actual request counts must be recorded for each run.

API-level success must be distinguished from successful
completion of the agent and downstream pipeline.

### 3.4 API and Lifecycle Diagnostics

The Gemini client includes sanitized request diagnostics.

Observed event names in the integration implementation
include:

- gemini_request_started
- gemini_api_success
- gemini_api_failure

API failures may be classified by HTTP status into
categories including rate limiting, authentication,
invalid requests, and server errors.

These request events describe the API lifecycle only.

Separately, the experiment requires agent execution
status, requested tools, tool availability, termination
causes, and downstream pipeline completion status.

Without both layers, a successful API call cannot establish
that the complete complaint investigation succeeded.

Diagnostic logging must avoid credentials and sensitive
complaint contents.

### 3.5 Execution Consistency

For every experimental run, record:

- Git revision and execution timestamp
- Variant and execution order
- Gemini model and prompt versions
- Generation and cache settings
- Classifier and vectorizer artifact versions
- Retrieval encoder and index versions, where relevant
- Planner and controller tool registries
- Planner and controller execution limits
- Routing-policy configuration
- Request budget, attempts, and API outcomes
- Agent termination and processing failures
- Dataset version and scoring definitions

The system configurations must be frozen before final
held-out measurement.

## 4. Acceptance and Rejection Criteria

A completed four-way comparison is eligible for analysis
only if the approved cases and variants are all accounted
for and the recorded execution is interpretable.

Required evidence includes:

1. All expected variant/case combinations were attempted
   under the approved execution protocol.
2. Inference results correspond to the intended architecture.
3. Disabled or unavailable tools were not requested as part
   of a supposedly valid configuration.
4. Request-budget aborts did not truncate the comparison.
5. Lifecycle status and termination causes were recorded.
6. Failures and abstentions can be distinguished.
7. Outputs can be scored using consistent metric definitions.
8. Model, prompt, and data configurations were recorded.

A controlled experiment should be rejected as a completed
comparison if critical execution records are missing, an
invalid tool configuration interrupts processing, or an
abort prevents the intended comparison.

Rejected-run diagnostics may still inform engineering
changes. However, the run must not be presented as a
complete, valid performance comparison.

These are methodological acceptance conditions, not a
claim that every check was automatically enforced in
earlier experiment versions.

## 5. V4 — Incomplete Full-Agent Execution

### Observation

Experiment V4 had incomplete full-agent execution in two
cases. The exact termination causes were not recorded.

### Why the run was rejected

Without termination evidence, it is not possible to
distinguish among competing explanations such as execution
limits, unavailable tools, downstream processing errors,
or other lifecycle failures.

Assigning a specific cause afterward would be speculative.

The incomplete cases also undermine a complete four-way
comparison because the intended architecture was not
observed to finish its processing workflow.

Therefore, V4 was rejected as a completed comparative
experiment.

### Lesson

An experiment needs more than final labels or API logs.
It must record the complete agent lifecycle and the reason
for every incomplete execution.

V4's precise failure causes remain unestablished from
the available historical evidence.

## 6. V5 — Unavailable-Tool Failures

### Observation

Experiment V5 recorded:

- Two unavailable_tool failures.
- All 32 Gemini API requests succeeded.

### Why the run was rejected

API success demonstrates that the recorded requests
reached successful API outcomes. It does not prove that
the planner requested executable tools or that the agent
completed its investigation.

An unavailable_tool failure indicates that requested tool
execution was incompatible with the tools available to
the controller at that point.

The two failures therefore represent orchestration
problems, not evidence that the intended full agent
successfully completed all cases.

V5 was rejected as a completed comparative experiment,
despite the 32 successful API requests.

No classification-performance conclusion is drawn from
these request-success counts.

### Lesson

Tool-selection validity is a separate requirement from
LLM response validity and API availability.

The planner's permitted actions must be consistent with
the controller's actual tool registry.

## 7. Source V8 — Architectural Corrections

The integration branch contains two relevant corrections:

- f099ef6:
  fix(agent): synchronize planner and controller limits

- e7df1dc:
  fix(agent): align planner tools with controller registry

These corrections address two distinct configuration
consistency concerns.

### 7.1 Execution Limits

The planner and controller must operate under compatible
tool-call and retrieval-attempt limits.

Otherwise, a planner could propose an investigation
sequence that the controller cannot complete.

The limit-synchronization commit directly addresses that
architectural consistency requirement.

The available V4 records do not prove that this mismatch
caused its two incomplete executions.

### 7.2 Tool Registry Alignment

The planner must know which tools the controller has
actually registered.

If retrieval is disabled for an ablation, the planner
must not continue requesting that unavailable tool.

The tool-registry alignment commit addresses this
configuration requirement.

This correction is relevant to the unavailable_tool
failure class observed in V5.

Its effectiveness in a subsequent live controlled
experiment must be established from new execution logs.

### 7.3 Overall Lesson

A reliable agentic experiment requires agreement between
the LLM planner, tool registry, execution constraints, and
experimental configuration.

Passing API requests and unit tests is necessary evidence
of component behavior, but not sufficient evidence of a
completed controlled comparison.

### 7.4 V6 — Accepted Controlled Development Experiment

Following the Source V8 corrections, the team conducted V6
using fictional development complaints.

The integration owner reported:

- 12/12 fictional development comparisons completed.
- 36/36 Gemini API requests succeeded.
- Agent execution completed successfully.

V6 was accepted as a controlled development integration
validation. Unlike V4 and V5, the reported run completed
the intended comparison workflow without the previously
reported lifecycle failures.

These results support the operational feasibility of the
corrected experimental architecture. They do not establish
classification superiority, explanation factual accuracy,
or final held-out comparative performance.

The summary figures are based on the integration owner's
reported results. Raw execution evidence should be linked
in the final report when available.

### 7.5 Source V9 — Explanation Evidence Recording

A later engineering improvement, Source V9, introduced
an opt-in explanation evidence recorder.

Commit ea18120 added:

- src/evaluation/explanation_evidence.py
- tests/test_explanation_evidence.py

This provides an implementation for capturing explanation
evidence for subsequent evaluation and review.

Its addition does not itself establish that explanations
are factually correct or independently validated.

Independent human explanation review remains pending,
as does the final frozen-holdout evaluation.

## 8. Metrics and Interpretation

### Common Metrics

For every architecture, where supported by the existing
evaluation contract:

- Final decision accuracy against the reference decisions
- Three-category classification accuracy
- Three-category macro-F1
- Confusion matrix
- Category prediction coverage
- Human-review rate
- Recognized technical failure rate

For category accuracy and macro-F1, a missing category
prediction is not treated as a correct classification.

Human review is recorded separately from the three
financial categories.

Failures that happen to match a human-review reference
decision must not be reported as successful processing.

Every reported rate must include its numerator and
denominator.

### Architecture-Specific Measurements

For applicable variants:

- Agent tool calls and retrieval attempts
- Agent lifecycle failures
- Source-span validity
- Semantic-verification verdicts
- Independently assessed explanation consistency
- Gemini API requests and retries
- Latency or cost, if reliably measured

Gemini-only does not generate the same retrieval and
explanation artifacts as the hybrid pipeline.

Missing architecture-specific measurements must be
reported as not applicable or not measured rather
than assigned artificial zero scores.

### Interpretive Limitations

The four architectures are not identical except for
one component. Broad comparisons may reflect several
differences in implementation or behavior.

The full-agent versus no-retrieval comparison is the
most direct planned retrieval ablation, provided the
remaining configuration is held constant.

An LLM's semantic-verification judgment is not an
independent factual correctness assessment.

Temperature zero does not guarantee perfect
reproducibility.

The final held-out dataset is small, so report exact
counts and avoid overgeneralizing estimated performance.

## 9. Chronological Research Interpretation

The project progressed from a supervised text
classification pipeline toward a hybrid AI system
with grounded explanations and bounded agentic tools.

The introduction of controlled four-way experiments
made it necessary to verify not just classification
results but also orchestration correctness.

V4 revealed that incomplete lifecycle diagnostics
prevent reliable failure attribution.

V5 demonstrated that successful Gemini API requests
can coexist with invalid agent tool execution.

Source V8 introduced corrections to planner/controller
limit consistency and tool availability.

The subsequent V6 controlled development run was accepted:
the integration owner reported completion of all 12/12
fictional comparisons, 36/36 successful Gemini requests,
and successful agent execution.

V6 therefore provides development integration evidence
that the corrected workflow can complete successfully.
It does not establish final comparative performance.

Source V9 subsequently added opt-in explanation evidence
recording to support later assessment.

The rejected V4/V5 runs remain engineering lessons,
not valid comparative performance results.
Independent human explanation assessment and evaluation
on the frozen final set remain pending.

## 10. Evidence and Remaining Validation

Historical observations were supplied by the
integration owner and should be cross-checked against
archived experiment logs for the final report.

Relevant implementation evidence:

- src/evaluation/interleaved_four_way.py
- src/evaluation/controlled_four_way.py
- src/llm/request_budget.py
- src/llm/gemini_client.py
- src/evaluation/processor_factory.py

Relevant Git commits:

- 9b8ea88: interleaved four-way comparison
- 45a38b3: controlled request budgeting
- 78fa097: sanitized API diagnostics
- f099ef6: planner/controller limit alignment
- e7df1dc: planner/controller tool-registry alignment
- ea18120: opt-in explanation evidence recorder

Accepted development milestone:

- V6: 12/12 fictional comparisons completed, 36/36
  Gemini API requests successful, and successful agent
  completion, as reported by the integration owner.
- V6 validates integration behavior, not final
  comparative performance.

Still pending:

- Link archived V4/V5 records where available.
- Link V6's complete execution evidence where available.
- Conduct independent human explanation review.
- Execute and evaluate the approved frozen protocol.
- Record actual held-out four-way comparative measurements.

No final held-out performance results are claimed in
this methodology document.
