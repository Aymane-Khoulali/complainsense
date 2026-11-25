# ComplainSense — Evaluation Protocol

## 1. Objective

Evaluate the ComplainSense agentic complaint-routing system on
independently annotated consumer complaints.

The evaluation covers classification, tool orchestration,
evidence grounding, semantic consistency, routing decisions,
and failure handling.

Passing automated unit tests does not establish real-world
classification or explanation accuracy.

## 2. Evaluation Dataset

The evaluation material includes Ghizlane's 20 annotated
complaints and any additional independently reviewed cases
approved for the final evaluation.

The current annotation format contains:

- complaint_id
- text
- source_label
- expected_decision
- supporting_evidence
- annotation_reason

The supported categories are:

- banking
- credit_reporting
- debt_collection

HUMAN_REVIEW is an allowed expected outcome.

The final evaluation dataset size and annotation agreement
must be confirmed before results are reported.

## 3. Data Separation

Evaluation complaints and their labels must not be used for:

- Classifier training
- Hyperparameter optimization
- Confidence-threshold selection
- Prompt optimization
- Retrieval index tuning
- Selecting successful examples for the final reported metrics

Development data must be used for all system adjustments.

The evaluation dataset must remain held out until
the pipeline configuration is frozen.

If evaluation complaints have already influenced implementation
or prompt changes, this must be disclosed. Those cases should
not be described as an untouched holdout.

Annotation assistance and the final human review process
must be documented transparently.

## 4. Systems to Compare

The planned evaluation variants are:

### Variant A — Gemini-only baseline

Gemini predicts a category or recommends human review
without the full tool-based pipeline.

### Variant B — Full ComplainSense agent

The complete system includes:

1. Bounded Gemini tool-selection agent
2. ML complaint classification
3. Optional semantic case retrieval
4. Gemini explanation generation
5. Source-span validation
6. Gemini semantic consistency assessment
7. Deterministic routing policy

### Variant C — Without retrieval

The full system with semantic case retrieval disabled.

All variants must use the same held-out cases, with
comparable output categories and evaluation rules.

## 5. Classification and Routing Metrics

Measure:

- Category accuracy on cases with an expected category
- Macro F1 score across the three supported categories
- Confusion matrix
- Human-review escalation rate
- Correct routing or appropriate escalation rate
- Unsafe automatic-routing count
- Tool calls per complaint
- Retrieval attempts per complaint

A proposed success criterion is at least 16 of 20 cases
correctly routed or appropriately escalated, subject to
confirmation of the final evaluation rubric.

Report the numerator, denominator, and evaluation conditions.
Do not report an unmeasured performance result.

## 6. Evidence and Explanation Metrics

For each evaluated explanation, record:

- Whether supporting excerpts occur in the original complaint
- Whether cited source spans have valid offsets
- Whether any unsupported quotations were generated
- The semantic verifier's verdict
- Independently assessed explanation factual consistency
- Any material claims unsupported by the complaint
- Whether the generated explanation contradicts the complaint

The semantic verifier uses Gemini. A Gemini SUPPORTED
verdict is not independent proof of factual correctness.

Manual review or another independent assessment procedure
is required to evaluate semantic-verification quality.

## 7. Safety and Routing Policy

Automatic routing is disabled by default.

The confidence threshold currently configured in the code
is provisional and has not been calibrated on development data.

The following conditions require HUMAN_REVIEW:

- Agent or required tool failure
- Invalid or missing classification
- Insufficient classifier confidence
- Complaint/category inconsistencies
- Missing or invalid cited evidence
- Contradicted or insufficient semantic assessment
- Missing independent approval
- Automatic routing disabled by policy

Do not enable automatic routing for the final demonstration
unless the required validation and approvals have been
completed and documented.

## 8. Reproducibility

Record the following for each experiment:

- Git commit hash
- Model and prompt configuration
- Classifier and retriever artifact versions
- Dataset version and case identifiers
- Routing configuration
- Whether Gemini responses were cached
- Test or evaluation execution timestamp
- Tool traces and final decisions

Never commit API keys, private tokens, or sensitive
consumer information.

## 9. Current Verified Milestones

The following results were observed during development:

- 99 automated tests passed at commit 204601f.
- A live agent run successfully performed mock classification
  and mock semantic retrieval.
- A live end-to-end run completed with real Gemini planning,
  explanation generation, and semantic assessment.
- The live end-to-end example used a fictional banking complaint
  and simulated ML classifier/retrieval outputs.
- The resulting semantic verdict was SUPPORTED.
- The final routing decision was HUMAN_REVIEW because independent
  verification approval and automatic routing were disabled.

These are functional integration results, not final
classification or explanation accuracy measurements.

## 10. Outstanding Validation

Before the project can be declared fully evaluated:

1. Integrate Aymane's real classifier.
2. Integrate real semantic retrieval.
3. Freeze pipeline prompts and routing configuration.
4. Establish the final independently reviewed evaluation set.
5. Run and compare the evaluation variants.
6. Review semantic-verification failures independently.
7. Save the evaluation metrics, traces, and limitations.
8. Obtain agreement on any automatic-routing policy changes.
