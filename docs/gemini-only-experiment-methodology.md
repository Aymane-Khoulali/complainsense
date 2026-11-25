# ComplainSense — Gemini-Only Baseline and Experimental Methodology

## 1. Research objective

This study compares four approaches to classifying consumer financial
complaints and deciding when human review is required.

Research questions:

RQ1. How does standalone Gemini classification compare with the
trained traditional ML-based system?

RQ2. Does Gemini-directed agent orchestration change classification
and routing outcomes relative to a non-agent hybrid pipeline?

RQ3. What is the effect of removing semantic retrieval from the agent?

RQ4. How do the alternatives differ in abstentions, processing
failures, explanation evidence, and computational cost?

These are research questions, not claims about experimental results.

## 2. Experimental systems

### E1 — Gemini-only baseline

Implementation: src/llm/gemini_only_baseline.py

Input:
- Original complaint text only.

Components:
- GeminiClient.
- Strict structured-response validation.
- Three possible category predictions or human_review.

Excluded:
- Logistic Regression.
- TF-IDF classifier.
- Sentence-Transformer retrieval.
- Retrieval index.
- Tool-selection agent.
- Downstream hybrid explanation and semantic verification.

A valid category maps to ROUTE for experimental scoring.
This is not authorization for operational automatic routing.

Ambiguous, invalid, and failed responses result in HUMAN_REVIEW.
API/validation failures must be reported separately from
intentional model abstentions.

The Gemini-only prompt is versioned as gemini-only-v1.

### E2 — Non-agent hybrid baseline

Configuration name: non_agent_baseline

The trained classifier is used without agent tool-selection
planning or semantic retrieval.

The existing downstream pipeline can still use Gemini for
explanation generation and semantic verification.

This is not an entirely LLM-free baseline.

### E3 — Full ComplainSense agent

Configuration name: full_agent

The agent uses Gemini to select tools, including ML classification
and optional retrieval of historical complaints.

Downstream components perform explanation generation,
source-span validation, semantic verification, and conservative
routing checks.

### E4 — Agent without retrieval

Configuration name: no_retrieval

The agent uses the trained ML classifier, but the semantic
retrieval tool is unavailable.

The remaining pipeline should match the full-agent variant
as closely as possible.

Disabling retrieval must be enforced in the actual processor,
not only described in configuration metadata.

## 3. Hypotheses and planned comparisons

H1 — Gemini-only versus non-agent hybrid:
Compare direct LLM classification with the integrated trained-ML
approach. Measure differences in category accuracy, macro-F1,
prediction coverage, abstention rate, and failure rate.

Interpretation limitation:
The systems differ in more than one component. This comparison
does not isolate the causal effect of one specific component.

H2 — Full agent versus non-agent hybrid:
Investigate whether agent-directed tool use changes final
decisions and operational behavior.

Interpretation limitation:
Differences may arise from planning, retrieval availability,
or downstream execution behavior.

H3 — Full agent versus no-retrieval agent:
Investigate the contribution of semantic retrieval.

This is the clearest planned retrieval ablation, provided
classifier artifacts, prompts, routing settings, and all
other relevant settings are held constant.

H4 — Gemini-only abstentions and failures:
Determine whether human-review outcomes reflect intentional
uncertainty or technical problems.

Do not report an API failure as a successful human-review
decision, even when it matches the reference label.

## 4. Dataset and leakage prevention

The final 20-case annotated evaluation set is frozen.

All 41 protected or near-duplicate complaint IDs must remain
excluded according to the team's agreed protection protocol.

During development:
- Use fictional complaints or approved development data.
- Never tune prompts using final evaluation complaints.
- Never modify held-out reference annotations.
- Never use held-out labels for confidence calibration.
- Never place protected examples in the retrieval index.
- Never select favorable final examples after observing scores.

Before final evaluation, both team members must confirm the
dataset version, case IDs, artifact versions, prompts, and
evaluation code revision.

If protected data influenced a configuration, document the
contamination and do not describe the affected set as untouched.

## 5. Fairness and reproducibility

All four variants should use the same complaint inputs,
reference decisions, and evaluation definitions.

Record for every run:
- Git commit and timestamp.
- Variant name.
- Prompt version.
- Gemini model identifier.
- Model generation settings.
- Cache enabled or disabled.
- Number of Gemini attempts and retries.
- ML model and vectorizer versions, where relevant.
- Retrieval encoder and index versions, where relevant.
- Routing settings.
- Dataset version and approved case IDs.
- Actual processing failures.

Use identical inputs and a stable order.

Gemini temperature 0 reduces sampling variability but
does not guarantee identical responses across every run.

Account for possible cache effects when comparing latency
and live API usage.

Do not change prompts or thresholds in response to the
frozen set's results.

## 6. Comparable primary metrics

### Decision accuracy

The number of decisions matching the reference decision
divided by the number of evaluated cases.

Reference decisions may be:
- banking
- debt_collection
- credit_reporting
- human_review

Report the numerator and denominator.

### Category accuracy

Correct category predictions divided by the number of
cases whose reference decision is one of the three categories.

Missing predictions and abstentions count as incorrect
category predictions in the existing evaluator.

### Macro-F1

Unweighted mean of F1 scores for:
- banking
- credit_reporting
- debt_collection

The existing implementation treats missing predictions
as false negatives for the reference category.

human_review is not a fourth class in this macro-F1.

### Category prediction coverage

Available category predictions divided by the number
of cases with a reference category.

Report accuracy together with coverage so that excessive
abstention does not appear deceptively successful.

### Human-review rate

Cases ending in HUMAN_REVIEW divided by all evaluated cases.

Report intentional abstentions separately from technical
failures whenever possible.

### Technical failure rate

Explicitly detected technical failures divided by all
evaluated cases.

The current error-analysis module detects recognized
failure-reason prefixes and is not an exhaustive structured
failure-classification system.

## 7. Architecture-specific metrics

For hybrid variants where applicable:
- Agent tool-call counts.
- Retrieval attempts.
- Evidence source-span validity.
- Semantic-verifier verdict distribution.
- Independently assessed explanation support.
- Routing policy gate failures.

These measures are not automatically available for Gemini-only.

Missing explanation or citation data for Gemini-only must be
reported as NOT APPLICABLE, not as a failed citation.

Latency, token consumption, and API costs may be compared
only when measured using documented consistent conditions.

A Gemini semantic verdict is not independent proof of
explanation factual correctness.

## 8. Routing-policy comparability limitation

The Gemini-only baseline emits ROUTE as a category-scoring
representation rather than a safety-approved dispatch action.

The hybrid pipeline has additional conservative routing
gates, and automatic routing may remain disabled by default.

Therefore, a raw comparison of ROUTE versus HUMAN_REVIEW
may confound classification behavior with policy settings.

The team must distinguish:
- Classification decisions before operational safety gates.
- Final decisions after safety gates.
- Technical failures.
- Genuine uncertainty-driven abstentions.

Do not interpret policy-induced reviews as classification
failures without explaining the active policy.

## 9. Software validation versus experimental evidence

Synthetic pytest cases validate implementation behavior,
including schema validation, error handling, safe fallback,
and evaluation compatibility.

They do not estimate classification performance on real
consumer complaints.

Live development demonstrations provide functional evidence
that Gemini and the pipeline execute as intended.

Only the approved final evaluation can provide held-out
performance estimates.

Given the small held-out set, results must be reported
with exact counts and caution about uncertainty.

## 10. Planned scientific reporting

For every experiment record:

1. Research question.
2. Hypothesis.
3. Reason for running the experiment.
4. Exact configuration.
5. Inputs and experimental safeguards.
6. Measured results or explicit status NOT RUN.
7. Failures, limitations, and interpretation.
8. Next engineering or research decision.

The final report should explain the chronological evolution
of ComplainSense, not merely list final metric values.

Its target length is 5–6 pages, and the presentation
language is English.

## 11. Current status

Confirmed on feat/llm-pipeline:

- Standalone Gemini-only classifier implemented.
- Strict structured category validation implemented.
- Safe human-review fallback tested.
- Existing routing evaluation compatibility tested.
- Detailed evaluation and failure analysis compatibility tested.
- 183 automated tests passed at commit b93295e.

Reported by the integration owner:
- Real ML classifier and semantic retriever integrated.
- Live Gemini integration exercised.
- 186 automated tests passed on the integrated branch
  at the time of that update.

The branch test totals refer to different revisions.

Not yet established by this document:
- Real Gemini-only classification accuracy.
- Four-variant experimental performance.
- Final held-out results.
- Clean Colab reproducibility.
- Independent explanation quality measurements.
