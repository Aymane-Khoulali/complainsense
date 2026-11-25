# ComplainSense — ML Integration Contract

## Purpose

This document defines the interface between the ML modules
and the Gemini-powered complaint processing pipeline.

The Gemini pipeline is implemented on:

`feat/llm-pipeline`

The ML implementation is being developed separately on:

`feat/data-ml-pipeline`

The goal is to integrate the modules without changing their
internal ML architectures or duplicating classification work.

## 1. Complaint input

The shared input model is:

`src.pipeline.agent_schemas.ComplaintInput`

Fields:

- complaint_id: str
- complaint_text: str

Example:

```python
ComplaintInput(
    complaint_id="MOCK-BANK-001",
    complaint_text="I noticed an unauthorized withdrawal.",
)
```

## 2. Classifier contract

The classifier adapter must expose:

```python
def classify_complaint(
    complaint: ComplaintInput,
) -> ClassificationResult:
    ...
```

The required output model is:

`src.pipeline.agent_schemas.ClassificationResult`

Fields:

- predicted_category
- class_probabilities
- confidence
- influential_features

Supported categories:

- banking
- credit_reporting
- debt_collection

The confidence score should represent the probability
assigned to the predicted category, within [0, 1].

The `class_probabilities` mapping must contain the
probabilities for all three supported categories.

The final implementation should ensure that probabilities
correspond to the classifier's actual outputs.

Classifier outputs must not be invented or replaced with
mock confidence scores.

## 3. Semantic retrieval contract

The retrieval adapter must expose:

```python
def retrieve_similar_cases(
    complaint: ComplaintInput,
) -> RetrievalResult:
    ...
```

The required output model is:

`src.pipeline.agent_schemas.RetrievalResult`

Each retrieved case must include:

- complaint_id
- similarity_score
- supporting_excerpt

Retrieved complaints must originate from the
approved retrieval index.

A retrieved example is context, not independent proof
of the current complaint's category.

The retrieval index must exclude final held-out
evaluation cases to avoid data leakage.

## 4. Agent execution

The existing controller is:

`src.pipeline.agent_controller.AgentController`

The controller calls registered tool handlers using
a `ComplaintInput` instance.

Supported tool names:

- classify_complaint
- retrieve_similar_cases
- verify_evidence

Current execution limits:

- Maximum tool calls: 5
- Maximum retrieval attempts: 2

The controller records observations and agent traces.

A completed agent investigation does not authorize
automatic routing.

## 5. Final integrated pipeline

The integration entry point is:

`src.pipeline.agent_integration.AgentPipelineIntegration`

The downstream sequential pipeline is:

`src.pipeline.end_to_end.ComplainSensePipeline`

Integration rules:

1. Reuse the agent's classification result.
2. Do not execute classification a second time.
3. Generate explanations from the original complaint.
4. Validate cited source excerpts.
5. Assess explanation consistency.
6. Apply deterministic Python routing checks.
7. Escalate failures to HUMAN_REVIEW.
8. Preserve agent execution traces.

## 6. Model artifacts

Aymane's ML implementation should document:

- Classifier training script
- Model-loading entry point
- Saved model artifact location
- Feature representation or vectorizer
- Classifier version
- Retrieval encoder version
- Retrieval index build procedure
- Required Python dependencies
- Reproducibility settings

Large trained artifacts should be managed according
to the repository's artifact-storage policy.

Do not commit credentials or restricted data.

## 7. Evaluation data separation

The 20 annotated evaluation complaints are reserved
for final evaluation.

They must not be used for model training, threshold
selection, prompt tuning, or retrieval index tuning.

The evaluation runner passes only complaint IDs and
complaint text to the processing pipeline.

Reference annotations are used only after predictions
have been generated.

## 8. Evaluation outputs

Relevant modules:

- `src/evaluation/dataset_loader.py`
- `src/evaluation/evaluation_runner.py`
- `src/evaluation/metrics.py`
- `src/evaluation/detailed_runner.py`

The evaluation framework can report:

- Final routing accuracy
- Category prediction accuracy
- Macro-F1
- Category prediction coverage
- Confusion matrix
- Human-review escalation rate
- Source-span validity
- Gemini semantic-verdict distribution
- Independently assessed explanation support rate

The classifier and routing metrics must remain separate.

## 9. Current validation status

Confirmed on the LLM branch:

- 137 automated tests passing.
- Live Gemini agent tool-selection test succeeded.
- Live Gemini explanation generation succeeded.
- Source-span validation succeeded.
- Gemini semantic assessment returned SUPPORTED.
- Deterministic routing returned HUMAN_REVIEW as configured.
- The live integration used mock ML classification and retrieval.

Not yet confirmed:

- Integration with the real trained classifier.
- Integration with the real semantic retriever.
- Final held-out evaluation performance.
- Independent assessment of explanation quality.
- Calibrated confidence threshold.
- Authorization to enable automatic routing.

## 10. Integration acceptance checklist

- [ ] Classifier adapter returns ClassificationResult.
- [ ] Retriever adapter returns RetrievalResult.
- [ ] Real model artifacts load successfully.
- [ ] All automated tests pass after integration.
- [ ] One fictional complaint completes the real-ML pipeline.
- [ ] Evaluation configuration is frozen.
- [ ] Final held-out evaluation is executed once.
- [ ] Evaluation results and limitations are documented.
- [ ] Team reviews final routing and escalation behavior.
