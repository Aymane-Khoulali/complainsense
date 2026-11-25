# ComplainSense — Chronological Experiment Log

## Purpose

Maintain a traceable record of project development and scientific
experiments for the final 5–6-page academic report.

The professor requests a chronological explanation of:
- What we attempted.
- Why we attempted it.
- What succeeded or failed.
- How the results influenced improvements.
- Why each comparison was conducted.

Software tests, live demonstrations, development-set model
evaluations, and final held-out experiments are different
forms of evidence and must not be conflated.

Do not enter invented results.

## Recording rules

For each entry, document:

- Experiment identifier
- Date or verified development period
- Research question and hypothesis
- System configuration and Git revision
- Dataset and safeguards
- Actual observations
- Limitations or failures
- Engineering decision and next step
- Evidence location

Use these statuses:

- VERIFIED DEVELOPMENT: completed and supported by evidence.
- REPORTED: communicated by another team member; verify artifacts.
- PLANNED: not yet executed.
- BLOCKED: awaiting a dependency.
- COMPLETED: experiment executed and results recorded.

Do not mark planned work as completed.

---

## Stage 1 — Dataset exploration and preprocessing

Status: REPORTED / EVIDENCE TO CONSOLIDATE

Research question:
Can the CFPB complaint narratives support supervised
classification into the three chosen financial categories?

Why:
The project requires usable complaint texts, appropriate
categories, and a defensible training/evaluation split.

Previously reported development context:
- Source: CFPB Consumer Complaint Database.
- Selected categories: banking, credit_reporting, debt_collection.
- Cleaning and eligibility decisions were documented by
  the ML development team.

Evidence still required for the final report:
- Final cleaned dataset size and class distribution.
- Cleaning decisions and excluded records.
- Chronological train/validation split.
- Leakage-prevention procedures.
- Dataset version and preprocessing code revision.

Next decision:
Consolidate the verified dataset statistics with Aymane.
Do not infer missing experimental results.

## Stage 2 — Traditional ML classifier

Status: REPORTED / DEVELOPMENT METRICS

Research question:
Can TF-IDF features and Logistic Regression provide
a strong and interpretable classification baseline?

Hypothesis:
A supervised text classifier can learn useful patterns
across the three complaint categories.

Why:
Traditional ML provides a relatively transparent reference
for comparison with Gemini and agentic architectures.

Reported by the ML development team:
- Model: TF-IDF + Logistic Regression.
- Development validation accuracy: 95.15%.
- Development validation macro-F1: 88.35%.

These are reported development validation figures,
NOT final 20-case held-out results.

Evidence required:
- Training and validation sample counts.
- Exact split procedure.
- Per-class precision, recall, and F1.
- Confusion matrix.
- Model and vectorizer artifact versions.
- Training script and Git revision.

Next decision:
Verify the artifacts and use the trained model consistently
in the hybrid comparison variants.

## Stage 3 — Gemini agent and guarded routing

Status: VERIFIED DEVELOPMENT

Research question:
Can Gemini orchestrate tools and generate grounded
explanations without directly controlling routing safety?

Hypothesis:
Separating LLM planning from deterministic routing
may improve auditability and failure handling.

Development observations recorded previously:
- Gemini tool-selection tests succeeded.
- Gemini explanation generation was exercised.
- Source-span checking was exercised.
- Semantic verification was exercised.
- A live mock-ML end-to-end run returned HUMAN_REVIEW
  with automatic routing intentionally disabled.

Limitation:
A successful live workflow is not evidence of
classification accuracy or independently verified
explanation quality.

Next decision:
Connect the real ML adapters and test tool orchestration.

## Stage 4 — Real ML and Gemini integration

Status: REPORTED / INTEGRATION OWNER TO CONFIRM

Research question:
Can the agent use the trained classifier and semantic
retriever rather than simulated tools?

Aymane reported:
- Real Logistic Regression classifier implemented.
- Sentence-Transformer retrieval implemented.
- Agent adapters connected.
- Live Gemini integration succeeded.
- Gemini independently selected retrieval for a
  development complaint involving both debt collection
  and credit reporting.
- 186 automated tests passed on feat/ml-llm-integration
  after integrating prior evaluation work.

Important:
The 186-test milestone is a software verification result,
not measured held-out performance.

Evidence required:
- Integration commit.
- Live execution trace.
- Model artifact versions.
- Retrieval-index version.
- Screenshot or log demonstrating retrieval selection.
- Confirmed test-suite output from the integration branch.

Next decision:
Run controlled experiments with the real processor factory.

## Stage 5 — Comparison and failure-aware reporting

Status: VERIFIED DEVELOPMENT

Research question:
Can multiple system configurations be evaluated consistently
without hiding processing failures?

Implementation milestones:
- ML adapter contract checks.
- Three existing experiment configurations.
- Common comparison runner.
- Failure-aware evaluation reporting.
- Integration and Colab preparation guide.

Confirmed local milestones:
- Commit 9c559cd: comparison runner.
- Commit 70ffd85: failure-aware reporting.
- Commit 0535bae: integration and Colab guide.
- 164 automated tests passed during this development stage.

Limitation:
Synthetic tests validate evaluation software behavior;
they do not establish comparative model performance.

Next decision:
Apply the framework to real processors using the
preapproved experimental protocol.

## Stage 6 — Independent Gemini-only baseline

Status: VERIFIED DEVELOPMENT

Research question:
Can Gemini classify financial complaints without
the trained ML classifier, retrieval, or agent planning?

Hypothesis:
Direct LLM classification provides a useful reference
against more complex hybrid systems.

Implementation:
- src/llm/gemini_only_baseline.py
- Prompt version: gemini-only-v1
- Strict category schema.
- Explicit human-review abstention.
- Safe handling of malformed responses and API failures.
- No external ML or retrieval dependency.

Confirmed milestones:
- Commit 1a95d75: standalone Gemini-only baseline.
- Commit b93295e: detailed evaluation compatibility.
- 183 automated tests passed on feat/llm-pipeline.

What was actually demonstrated:
- Valid simulated category responses are accepted.
- Invalid simulated outputs are rejected safely.
- API failures result in HUMAN_REVIEW.
- Evaluation compatibility is verified using fictional data.
- Processing failures are distinguished from intentional review.
- Unavailable evidence metrics remain unmeasured.

What has NOT been demonstrated:
- Gemini-only accuracy on real complaints.
- Gemini-only performance on the frozen evaluation set.
- Superiority over the trained ML classifier.

Next decision:
Integrate the baseline into the approved experimental
execution workflow without altering Aymane's processor factory.

---

## Planned controlled experiments

### EXP-01 — Gemini-only classification

Status: PLANNED

Comparison target:
Gemini-only against the non-agent hybrid baseline.

Why:
Measure whether direct Gemini classification differs
from the supervised ML-based approach.

Primary measurements:
- Category accuracy and macro-F1.
- Category prediction coverage.
- Human-review rate.
- Failure-adjusted decision accuracy.

Result: NOT RUN.
Interpretation: PENDING.
Evidence: PENDING.

### EXP-02 — Non-agent versus full agent

Status: PLANNED

Why:
Investigate differences introduced by agent orchestration
and the associated tool-use workflow.

Controls:
- Same complaints.
- Same trained classifier artifacts.
- Same approved reporting definitions.
- Recorded routing settings.

Result: NOT RUN.
Interpretation: PENDING.
Evidence: PENDING.

### EXP-03 — Retrieval ablation

Status: PLANNED

Comparison:
Full agent versus agent with retrieval disabled.

Why:
Estimate the contribution of semantic historical-case
retrieval while holding other settings consistent.

Confirm:
- Retrieval disabled in the actual tool registration.
- The same classification model is used.
- The same complaint set is used.
- Prompt and generation settings are recorded.

Result: NOT RUN.
Interpretation: PENDING.
Evidence: PENDING.

### EXP-04 — Human-review and failure analysis

Status: PLANNED

Why:
Distinguish genuine uncertainty, routing-policy escalation,
incorrect classification, and processing failures.

Measurements:
- Intentional abstentions.
- Processing failures.
- Unnecessary human reviews.
- Incorrect category decisions.
- Evidence failures where applicable.

Result: NOT RUN.
Interpretation: PENDING.
Evidence: PENDING.

### EXP-05 — Explanation and evidence assessment

Status: PLANNED

Why:
Evaluate whether generated explanations are grounded
in the original complaint.

Measurements:
- Valid source quotations.
- Unsupported statements.
- Semantic verification outcomes.
- Independent explanation review, if conducted.

Gemini-only does not generate the same explanation
artifacts and must not receive fabricated citation scores.

Result: NOT RUN.
Interpretation: PENDING.
Evidence: PENDING.

---

## Final evaluation freeze checklist

Before evaluating the frozen set, verify:

- [ ] All four variants are connected and tested.
- [ ] Real model versions and artifact hashes are recorded.
- [ ] Gemini model identifiers and prompts are recorded.
- [ ] Retrieval index excludes protected IDs.
- [ ] All 41 protected IDs remain excluded as agreed.
- [ ] Evaluation labels and examples remain untouched.
- [ ] No final-case prompt or threshold tuning occurred.
- [ ] Metric denominators and policy differences are documented.
- [ ] Technical failures are recorded separately.
- [ ] Team jointly approves the final configuration.
- [ ] Final evaluation is executed under the frozen protocol.
- [ ] Observed metrics and limitations are saved.

## Evidence inventory

Add verified links or relative paths for:
- Dataset exploration figures.
- ML training logs and metrics.
- Agent and retrieval traces.
- Software test outputs.
- Experiment configuration snapshots.
- Evaluation reports and confusion matrices.
- Relevant Git commits.
- Colab execution evidence.

Avoid storing sensitive complaints, credentials, or
protected evaluation material in public documentation.

## Report-writing guidance

The final report should follow the chronology:

Problem and dataset -> Traditional ML baseline ->
Gemini explanation and planning -> Real ML integration ->
Four-way experimentation -> Results and limitations.

Include failed attempts and engineering changes when
supported by logs or other actual evidence.

Do not fill result tables with expected or hypothetical
values presented as measurements.
