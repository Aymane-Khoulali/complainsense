# ComplainSense — LLM Pipeline Implementation Guide

## Ownership

**Module owner:** Ghizlane Chahid

This document describes the Gemini-powered complaint analysis,
evidence verification, routing, and evaluation components.

The main project README and overall integration are coordinated
with Aymane Khoulali.

## 1. Overview

The LLM pipeline provides explainable complaint classification
support through a bounded tool-selection agent.

The workflow consists of:

1. Gemini selects investigation tools.
2. The controller executes approved tools.
3. The classifier's output is reused downstream.
4. Gemini generates a complaint explanation.
5. Supporting quotations are checked against the complaint.
6. Gemini assesses explanation consistency.
7. A deterministic Python policy determines routing.
8. The evaluation framework records predictions and metrics.

The system is a decision-support prototype.

## 2. Gemini Client

Implementation: `src/llm/gemini_client.py`

Features:

- Structured JSON generation using Pydantic schemas.
- Local response caching.
- Bounded retry handling.
- Structured response validation.
- Sanitized client errors.

The API key must be configured locally using
`GEMINI_API_KEY`.

Never commit credentials or the local `.env` file.

## 3. Gemini Agent

Implementations:

- `src/llm/gemini_planner.py`
- `src/pipeline/agent_controller.py`
- `src/pipeline/agent_schemas.py`

The agent selects tools using structured Gemini output.

Supported tool names:

- `classify_complaint`
- `retrieve_similar_cases`
- `verify_evidence`

The controller enforces:

- Maximum five tool calls per complaint.
- Maximum two retrieval attempts.
- Tool execution tracing.
- Controlled escalation on failures.

The current integrated workflow registers classification
and retrieval tools with the agent. Explanation generation
and semantic verification run downstream.

An agent status of `FINISHED` is not final routing approval.

## 4. Explanation Generation

Implementation: `src/llm/explanation_generator.py`

Gemini receives:

- Original complaint text.
- A classifier-recommended category.

Gemini generates:

- A human-readable explanation.
- Supporting evidence excerpts copied from the complaint.

The generator independently checks the excerpts against
the original complaint before returning its result.

The generator does not make final routing decisions.

## 5. Source-Span Validation

Implementation: `src/verification/span_validator.py`

The validator:

- Checks that cited excerpts occur in the original text.
- Normalizes whitespace for matching.
- Recovers source character offsets.
- Identifies unsupported excerpts.
- Distinguishes supported, partial, and unsupported citations.

An exact quotation is not proof of the explanation's
semantic correctness.

## 6. Semantic Verification

Implementation: `src/verification/semantic_verifier.py`

Gemini evaluates the consistency of the generated
explanation with the original complaint.

Assessment verdicts:

- `SUPPORTED`
- `CONTRADICTED`
- `INSUFFICIENT`
- `NOT_EVALUATED` when source validation blocks assessment

Gemini's verdict is an automated assessment, not
independent proof of explanation correctness.

Independent evaluation remains necessary.

## 7. Deterministic Routing

Implementation: `src/pipeline/routing_policy.py`

The Python routing policy checks:

- Confidence validity and threshold.
- Complaint and category consistency.
- Supporting evidence validity.
- Semantic assessment result.
- Independent approval configuration.
- Automatic-routing authorization.

Possible final decisions:

- `ROUTE`
- `HUMAN_REVIEW`

Automatic routing is disabled by default.

The provisional confidence threshold must be calibrated
using development data before enabling automatic routing.

## 8. End-to-End Integration

Implementations:

- `src/pipeline/end_to_end.py`
- `src/pipeline/agent_integration.py`

The agent first executes classification and optional
retrieval.

The integration reuses the classification observation
without invoking the classifier a second time.

A separate downstream pipeline instance processes each
request, avoiding mutation of the shared classifier
reference.

Failures escalate to human review.

Shared client and model concurrency behavior has not
yet been independently validated.

## 9. Evaluation Framework

Implementations:

- `src/evaluation/dataset_loader.py`
- `src/evaluation/evaluation_runner.py`
- `src/evaluation/metrics.py`
- `src/evaluation/detailed_runner.py`

The evaluation framework separates complaint inputs
from reference annotations.

It measures:

- Final routing accuracy.
- Category classification accuracy.
- Macro-F1.
- Prediction coverage.
- Human-review rate.
- Evidence citation validity.
- Semantic-verdict distribution.
- Independently assessed explanation support, when available.

Classification performance is reported independently
of final routing decisions.

Held-out evaluation cases must not be used for training
or development tuning.

## 10. Testing

Run the test suite from the project root:

```bash
python -m pytest -q
```

Last confirmed result:

**137 automated tests passed.**

These tests primarily use fictional complaints and mocked
Gemini responses.

## 11. Live Gemini Validation

Reproduce the fictional live integration test:

```bash
python -m scripts.test_live_end_to_end
```

This requires a configured Gemini API key and may
consume API quota.

The observed development experiment completed with:

- Gemini agent: `FINISHED`
- Tool calls: 2
- Retrieval attempts: 1
- Mock classifier result: `banking`
- Mock classifier confidence: `0.90`
- Valid source citations: True
- Gemini semantic verdict: `SUPPORTED`
- Final routing decision: `HUMAN_REVIEW`

Automatic routing and independent approval were disabled.

See `docs/evidence/live-end-to-end-validation.md`.

## 12. Real ML Integration

The real classifier and retriever are being developed
on Aymane's ML branch.

The final system must connect those modules through
the shared schemas and tool-handler interfaces.

See `docs/ml-integration-contract.md`.

The current integration has only been demonstrated
with deterministic mock ML components.

## 13. Remaining Work

- Integrate the real trained classifier.
- Integrate semantic retrieval and its model/index.
- Validate dependencies in a clean environment.
- Freeze final evaluation settings.
- Run the independently reviewed evaluation set.
- Compare Gemini-only, full-agent, and no-retrieval variants.
- Independently assess explanation accuracy.
- Validate Google Colab reproducibility.
- Document measured results and limitations.

## 14. Security

- Never commit Gemini API keys.
- Do not expose sensitive complaint information.
- Treat complaint text as untrusted input.
- Do not treat retrieved cases as proof.
- Do not use Gemini's verdict as independent ground truth.
- Preserve human review when processing is uncertain.
