# ComplainSense — Live End-to-End Validation

## Experiment overview

This experiment tested the integrated ComplainSense
architecture using live Gemini responses and deterministic
mock machine-learning tools.

The test was executed through:

`scripts/test_live_end_to_end.py`

This experiment demonstrates functional integration.
It does not measure real classifier or retrieval accuracy.

## Test configuration

- Complaint ID: MOCK-BANK-001
- Complaint type: Fictional banking complaint
- Gemini planner: Live
- Gemini explanation generator: Live
- Gemini semantic verifier: Live
- ML classifier: Mock
- Semantic retrieval: Mock
- Agent tool-call limit: 3
- Agent retrieval-attempt limit: 1
- Automatic routing: Disabled
- Independent verification approval: Disabled
- Gemini caching: Enabled

## Fictional test complaint

> I noticed an unauthorized withdrawal from my checking
> account, and my bank refused to reverse it.

## Agent execution

The agent returned:

- Status: FINISHED
- Tool calls: 2
- Retrieval attempts: 1
- Final agent action: FINISH

Tool execution sequence:

1. CALL_TOOL — classify_complaint
2. TOOL_RESULT — classify_complaint
3. CALL_TOOL — retrieve_similar_cases
4. TOOL_RESULT — retrieve_similar_cases
5. FINISH
6. FINISHED

The agent selected classification first and then retrieved
similar fictional cases before completing its investigation.

## Classification result

The mock classifier returned:

- Predicted category: banking
- Confidence: 0.90

This was a fixed mock prediction, not a measured ML
classification result.

## Generated explanation

Gemini returned:

> The complaint mentions a checking account and a bank,
> which are characteristic of the banking category, though
> this is only a recommended classification and not a
> definitive determination.

## Supporting evidence

Gemini cited:

- "checking account"
- "bank"

Source-span validation result:

- Evidence spans valid: True
- Both excerpts were found in the original complaint.

This establishes the presence of the quotations but does
not independently establish explanation correctness.

## Semantic verification

The live Gemini semantic verifier returned:

- Verdict: SUPPORTED
- Unsupported claims: None reported

Verifier rationale:

> The generated explanation accurately reflects the text
> in the original complaint by mentioning a checking
> account and a bank, both of which are verified by the
> source excerpts.

This is a model-generated assessment, not independent
human verification.

## Deterministic routing checks

| Policy check | Result |
|---|---|
| valid_confidence | True |
| category_consistent | True |
| complaint_consistent | True |
| source_spans_valid | True |
| semantic_assessment_supported | True |
| confidence_sufficient | True |
| independent_verification_approved | False |
| automatic_routing_enabled | False |

Final decision:

**HUMAN_REVIEW**

Escalation reason:

`Routing policy gates not satisfied:
independent_verification_approved,
automatic_routing_enabled`

The final result was expected because automatic routing
and independent approval were deliberately disabled.

## Gemini cache behavior

During the live experiment, the Gemini client reported:

- Cache HIT: 3
- Cache MISS: 2

The planner reused cached previous decisions.
The explanation and verification requests required
additional Gemini generations.

Cache reuse is relevant when interpreting repeatability
and API costs.

## Results and limitations

Verified functional outcomes:

- The agent completed its investigation.
- The mock classifier result was reused.
- Similar-case retrieval was executed.
- Explanation generation completed.
- Source-span validation succeeded.
- Gemini semantic verification completed.
- Deterministic routing returned HUMAN_REVIEW.
- Execution limits were respected.

Limitations:

1. Classification and retrieval were simulated.
2. Only one fictional complaint was tested.
3. Gemini participated in both explanation generation
   and semantic verification.
4. No independent explanation-quality assessment occurred.
5. Automatic routing remained disabled.
6. No final held-out evaluation metrics were calculated.

## Reproduction

From the project root:

```bash
DYLD_LIBRARY_PATH="$(brew --prefix expat)/lib" \
python -m scripts.test_live_end_to_end
```

Requires a configured Gemini API key in the local
environment and the project's Python dependencies.

The live script makes external Gemini API requests unless
responses are already available in the local cache.

## Follow-up

The final academic evaluation must use the real classifier,
real retriever, independently reviewed evaluation cases,
and frozen experiment configurations.
