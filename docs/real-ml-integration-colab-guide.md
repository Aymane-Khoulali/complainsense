# ComplainSense — Real ML Integration and Google Colab Guide

## 1. Purpose

This document describes the procedure for integrating
Aymane's trained ML components with Ghizlane's Gemini
pipeline and preparing a reproducible Google Colab demo.

This is an integration plan, not a claim that real-model
integration or final evaluation has already succeeded.

## 2. Responsibilities

Aymane:
- Train and save the TF-IDF + Logistic Regression classifier.
- Provide model loading and prediction functions.
- Provide real class probabilities and influential features.
- Initialize the Sentence-Transformer retriever.
- Build the approved retrieval index.
- Document model artifact locations and versions.

Ghizlane:
- Validate model outputs against shared contracts.
- Connect ML tools to the existing agent architecture.
- Verify that classification is not executed twice.
- Prepare comparable experiment configurations.
- Test evidence verification and deterministic routing.
- Prepare evaluation reporting and integration documentation.

Both:
- Approve the final integration configuration.
- Validate Colab reproducibility.
- Run the frozen evaluation together.
- Review and report measured results.

## 3. Python dependencies

The project uses Python 3.12.

The root `requirements.txt` includes:

- pandas
- numpy
- scikit-learn
- sentence-transformers
- google-genai
- python-dotenv
- matplotlib
- seaborn
- pytest
- jupyter

The pipeline also imports Pydantic directly.

Before final integration, verify that Pydantic is explicitly
declared in the shared dependency manifest and that all
required dependency versions are compatible.

Do not change shared dependencies without coordination.

## 4. Shared interfaces

Input:

`src.pipeline.agent_schemas.ComplaintInput`

Fields:
- complaint_id
- complaint_text

Classifier output:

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

Classifier contract expectations:

- All three category probabilities are supplied.
- Probabilities are finite and within [0, 1].
- Probabilities sum to approximately 1.
- Confidence matches the selected class probability.
- The selected class has the highest probability.

Retriever output:

`src.pipeline.agent_schemas.RetrievalResult`

Each RetrievedCase includes:
- complaint_id
- similarity_score
- supporting_excerpt

Retrieval expectations:

- Returned complaint IDs are unique.
- Excerpts are nonempty.
- Similarity values are finite and within the schema bounds.
- The approved retrieval index excludes protected cases.

These expectations are tested using synthetic examples.

The current synthetic contract tests do not by themselves
prove that Aymane's real adapters satisfy every expectation.

## 5. Model artifact loading

Aymane must provide the finalized:

- Model artifact filenames and storage locations.
- TF-IDF vectorizer loading procedure.
- Logistic Regression loading procedure.
- Class-name mapping and class ordering.
- Model and vectorizer versions.
- Sentence-Transformer encoder identifier.
- Retrieval-index storage and loading procedure.
- Training and index-building configuration.

The exact artifact paths and adapter import names are
pending confirmation.

Do not assume model filenames or invent adapter imports.

Model artifacts must come from trusted project sources.
Avoid loading untrusted serialized Python model files.

## 6. Classifier integration

The classifier tool must follow the interface:

    classify_complaint(complaint: ComplaintInput)
        -> ClassificationResult

It must use the real trained classifier and vectorizer.

The adapter must convert model outputs into the exact
category names required by the Pydantic schema.

For each complaint, confirm:

1. The correct text is submitted.
2. TF-IDF transformation uses the saved vectorizer.
3. The saved classifier produces class probabilities.
4. Probabilities match the saved model's class ordering.
5. The correct predicted category is returned.
6. Confidence corresponds to the predicted category.
7. Influential features originate from the actual model.
8. The returned value satisfies the contract tests.

Use fictional complaints for integration testing.

## 7. Retriever integration

The retriever must follow the interface:

    retrieve_similar_cases(complaint: ComplaintInput)
        -> RetrievalResult

Initialization requires:

1. Loading the approved Sentence-Transformer encoder.
2. Loading or building the approved retrieval index.
3. Confirming consistent embedding dimensions.
4. Applying the expected embedding normalization.
5. Performing semantic similarity search.
6. Returning IDs, scores, and supporting excerpts.
7. Confirming protected cases are excluded.

Index-building data and the model's preprocessing
configuration must be recorded.

Retrieved cases are contextual examples, not independent
proof that the current complaint belongs to a category.

## 8. Connecting the agent

Components:

- GeminiClient
- GeminiPlanner
- AgentController
- AgentPipelineIntegration
- ComplainSensePipeline
- ExplanationGenerator
- SemanticVerifier
- RoutingPolicyConfig

The final application must register the real classifier
and retriever as tools in AgentController.

The existing integration should reuse the classification
observation produced during the agent investigation.

The original classifier must not be invoked a second
time by the downstream pipeline.

The integrated workflow is:

1. Create ComplaintInput.
2. Run Gemini tool planning.
3. Execute the real classifier when selected.
4. Retrieve similar complaints when enabled and selected.
5. Reuse the classification result downstream.
6. Generate a grounded explanation.
7. Validate cited source spans.
8. Assess semantic consistency.
9. Apply deterministic Python routing.
10. Record the decision, traces, and diagnostic results.

The controller supports a maximum of five tool calls
and two retrieval attempts.

Automatic routing remains disabled by default.

## 9. Experiment configurations

Configured in:

`src/evaluation/experiment_config.py`

Variants:

### non_agent_baseline

- Direct classification through ComplainSensePipeline.
- No Gemini tool-selection planning.
- No semantic retrieval.
- Gemini explanation and verification remain available.

This is a no-agent-planning baseline, not a Gemini-free
or classifier-only baseline.

### full_agent

- Gemini tool-selection planning.
- Real ML classification.
- Semantic retrieval enabled.
- Downstream explanation and verification.

### no_retrieval

- Gemini tool-selection planning.
- Real ML classification.
- No semantic retrieval.
- Same downstream processing stages.

The no-retrieval processor must not register the
retrieval tool.

The processor factory must enforce these differences,
not merely declare them in configuration metadata.

## 10. Comparison and evaluation reporting

Modules:

- src/evaluation/evaluation_runner.py
- src/evaluation/detailed_runner.py
- src/evaluation/metrics.py
- src/evaluation/experiment_config.py
- src/evaluation/comparison_runner.py
- src/evaluation/error_analysis.py

All variants must use:

- Identical complaint inputs.
- Identical complaint ordering.
- Identical evaluation metrics.
- Consistent classifier and retriever versions.
- Recorded prompts and generation settings.
- The same preapproved routing-policy configuration.

Report:

- Category accuracy.
- Macro-F1.
- Confusion matrix.
- Category prediction coverage.
- Final routing accuracy.
- Human-review escalation rate.
- Evidence citation validity.
- Gemini semantic-verdict distribution.
- Independently assessed explanation support.
- Processing failures.
- Unnecessary human reviews.
- Per-case error analysis.

Raw routing accuracy must be reported separately from
failure-adjusted accuracy.

A technical failure that happens to match a human-review
reference label must not be described as successful
complaint processing.

The existing error-analysis module recognizes known
failure-message prefixes, so failure detection is not
yet a complete structured event classification system.

## 11. Google Colab preparation

The final notebook should use a trusted version of
the project repository.

Suggested sequence:

1. Select a Python runtime compatible with dependencies.
2. Obtain the approved repository revision.
3. Install dependencies from the shared manifest.
4. Verify imports and Python/package versions.
5. Obtain trusted ML artifacts through the agreed method.
6. Initialize the vectorizer and classifier.
7. Initialize the semantic encoder and retrieval index.
8. Configure Gemini credentials through Colab Secrets.
9. Execute unit and integration tests.
10. Run a fictional development complaint.
11. Inspect category probabilities and retrieval results.
12. Inspect the generated explanation and evidence.
13. Inspect the routing decision and execution trace.

Do not hardcode API keys in the notebook.

Do not commit a Colab notebook containing credentials,
private tokens, or confidential complaint information.

The final notebook must run from top to bottom in a
clean runtime.

Colab compatibility and artifact-loading commands
remain to be validated after the real adapter interfaces
are finalized.

## 12. Example local verification commands

From the repository root:

    python -m pytest tests/test_ml_adapter_contract.py -q

    python -m pytest tests/test_agent_pipeline_integration.py -q

    python -m pytest tests/test_comparison_runner.py -q

    python -m pytest tests/test_error_analysis.py -q

    python -m pytest -q

These tests currently use simulated outputs.

Real-model smoke tests must be added when the actual
adapters become available.

## 13. Frozen evaluation protection

The final 20-case evaluation set is reserved.

All 41 protected or near-duplicate complaint IDs
must remain excluded according to the agreed protocol.

Do not:

- Modify frozen labels.
- Use frozen complaints for prompt engineering.
- Tune confidence thresholds using frozen examples.
- Train the classifier on protected cases.
- Include protected cases in the retrieval index.
- Run exploratory evaluations on the frozen set.

Integration checks must use separate development data
or completely fictional complaints.

The final evaluation must be coordinated by both team
members after configurations and model versions are
approved and recorded.

## 14. Integration acceptance checklist

- [ ] Real classifier loads from trusted saved artifacts.
- [ ] Real classifier output passes contract validation.
- [ ] Real retriever loads the approved encoder and index.
- [ ] Real retrieval output passes contract validation.
- [ ] All protected IDs are excluded.
- [ ] Classification is executed only once per complaint.
- [ ] No-retrieval configuration actually disables retrieval.
- [ ] All comparison variants use the same inputs and metrics.
- [ ] Routing and processing failures are recorded separately.
- [ ] A fictional real-ML integration smoke test succeeds.
- [ ] Automatic-routing policy is agreed and documented.
- [ ] Clean Google Colab execution succeeds.
- [ ] Final experiment configurations are frozen.
- [ ] Final held-out evaluation is approved and executed jointly.
- [ ] Results and limitations are documented.

## 15. Current development checkpoint

Confirmed on Ghizlane's LLM branch:

- 164 automated tests passed.
- Synthetic ML output contract checks completed.
- Experiment variants defined.
- Common comparison runner implemented.
- Failure-aware error-analysis reporting implemented.
- Live Gemini workflow validated with mock ML tools.

Pending:

- Real classifier adapter integration.
- Real Sentence-Transformer retriever integration.
- Actual processor factory enforcement of all variants.
- Full clean-runtime Colab validation.
- Final held-out system evaluation.

This guide will be updated when the real ML interfaces
and artifact-loading procedures are confirmed by Aymane.
