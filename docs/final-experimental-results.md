# ComplainSense — Final Experimental Results and Discussion

## 1. Experimental Context

ComplainSense was evaluated through a frozen four-way comparison on
November 30, 2026. The evaluation used 20 independently annotated
consumer complaints, with the following reference distribution:

| Reference outcome | Cases |
|---|---:|
| Credit reporting | 8 |
| Debt collection | 4 |
| Banking | 3 |
| Human review | 5 |
| **Total** | **20** |

The first three categories form the 15-case subset used to measure
category recommendation correctness. The five human-review cases are
considered separately when evaluating escalation behavior.

The frozen ground-truth dataset and exclusion manifest were verified
against their recorded SHA-256 checksums before execution.

### Compared architectures

1. **Gemini-only baseline:** Direct category prediction using Gemini.
2. **Non-agent hybrid baseline:** Trained ML classification with
   explanation generation and semantic verification, without an
   agent controller.
3. **Full agent:** Gemini-guided tool orchestration, trained ML
   classification, retrieval, explanation generation, and verification.
4. **Agent without retrieval:** Agent-based architecture with
   retrieval disabled.

The comparison was executed in interleaved order. Every architecture
was evaluated against the same 20 complaints.

The experiment completed 80 architecture-case executions and recorded
235 application-level Gemini request attempts. One no-retrieval
processing failure was identified.

## 2. Category Recommendation Accuracy

Category accuracy is measured on the 15 complaints with banking,
credit-reporting, or debt-collection reference labels.

A correct recommendation must match the reference category. A missing
prediction counts as incorrect in the all-case denominator.

| Architecture | Correct | Accuracy |
|---|---:|---:|
| Gemini only | 14/15 | 93.3% |
| Non-agent baseline | 12/15 | 80.0% |
| Full agent | 12/15 | 80.0% |
| No retrieval | 11/15 | 73.3% |

For the three hybrid architectures, category predictions were
recovered from the original explanation-evidence export. Their
routing-summary records contained missing predicted-category fields
because the routing decision was `HUMAN_REVIEW`.

Therefore, those missing routing-summary fields must not be
interpreted as incorrect model classifications.

The no-retrieval architecture had 14 available category predictions
on the 15-category subset, with 11 correct. Its reported 73.3%
accuracy counts the missing prediction as incorrect.

### 2.1 Performance by reference category

| Reference category | Gemini only | Non-agent | Full agent | No retrieval |
|---|---:|---:|---:|---:|
| Banking (3) | 3/3 | 3/3 | 3/3 | 2/3 |
| Credit reporting (8) | 8/8 | 6/8 | 6/8 | 6/8 |
| Debt collection (4) | 3/4 | 3/4 | 3/4 | 3/4 |

The sample sizes are small, especially for banking and debt
collection. Percentages should be interpreted descriptively.

## 3. Confusion Matrices

Rows represent reference categories. Columns represent predicted
categories. Missing predictions are shown explicitly.

### 3.1 Gemini-only baseline

| Actual \ Predicted | Banking | Credit reporting | Debt collection | Missing |
|---|---:|---:|---:|---:|
| Banking | 3 | 0 | 0 | 0 |
| Credit reporting | 0 | 8 | 0 | 0 |
| Debt collection | 1 | 0 | 3 | 0 |

### 3.2 Non-agent hybrid baseline

| Actual \ Predicted | Banking | Credit reporting | Debt collection | Missing |
|---|---:|---:|---:|---:|
| Banking | 3 | 0 | 0 | 0 |
| Credit reporting | 0 | 6 | 2 | 0 |
| Debt collection | 1 | 0 | 3 | 0 |

### 3.3 Full-agent architecture

| Actual \ Predicted | Banking | Credit reporting | Debt collection | Missing |
|---|---:|---:|---:|---:|
| Banking | 3 | 0 | 0 | 0 |
| Credit reporting | 0 | 6 | 2 | 0 |
| Debt collection | 1 | 0 | 3 | 0 |

### 3.4 Agent without retrieval

| Actual \ Predicted | Banking | Credit reporting | Debt collection | Missing |
|---|---:|---:|---:|---:|
| Banking | 2 | 0 | 0 | 1 |
| Credit reporting | 0 | 6 | 2 | 0 |
| Debt collection | 1 | 0 | 3 | 0 |

The non-agent baseline and full agent produced identical
correct/incorrect outcomes on all 15 category-labeled complaints.
They also shared the same aggregate confusion matrix.

The no-retrieval variant lost one banking prediction relative to the
full agent. That observation does not establish a general causal
benefit of retrieval for category classification.

## 4. Paired Case-Level Comparison

| Compared architectures | Only first correct | Only second correct | Both correct | Both incorrect |
|---|---:|---:|---:|---:|
| Full agent vs. non-agent | 0 | 0 | 12 | 3 |
| Full agent vs. no retrieval | 1 | 0 | 11 | 3 |
| Gemini only vs. full agent | 2 | 0 | 12 | 1 |

These are paired comparisons over the same 15 category-labeled
complaints, not independent samples.

The full agent did not improve category correctness over the
non-agent baseline. Gemini-only correctly handled two cases that
the full agent did not, while both were correct on 12 cases.

The full agent had one additional correct result compared with
the no-retrieval variant. This was associated with a missing
no-retrieval category prediction.

No statistical significance or population-level superiority is
claimed from these observations.

## 5. Routing Decisions and Safety

The three hybrid architectures were evaluated with automatic routing
disabled and independent routing approval disabled.

Accordingly, their final decisions were `HUMAN_REVIEW` for all
20 complaints, regardless of whether they recommended the correct
category.

| Architecture | Routing accuracy | Human reviews | Incorrect routes | Processing failures |
|---|---:|---:|---:|---:|
| Gemini only | 70.0% | 0 | 6 | 0 |
| Non-agent | 25.0% | 20 | 0 | 0 |
| Full agent | 25.0% | 20 | 0 | 0 |
| No retrieval | 25.0% | 20 | 0 | 1 |

The five reference human-review complaints were escalated by the
hybrid architectures. The other 15 cases were also escalated,
representing unnecessary human reviews relative to the reference.

Gemini-only routed all 20 complaints, including all five cases
whose reference decision required human review. Its six incorrect
routes consisted of those five cases plus one incorrect category
assignment on a category-labeled complaint.

Thus, higher category accuracy does not automatically imply better
escalation behavior or a safer operational routing system.

Because the architectures did not share the same routing permissions,
their routing accuracy figures are not a controlled comparison of
automatic-routing capability.

## 6. Explanation Evidence and Automated Verification

| Architecture | Evidence records | Generated explanations | Automated `SUPPORTED` verdicts |
|---|---:|---:|---:|
| Gemini only | 20 | 0 | Not applicable |
| Non-agent | 20 | 20 | 20 |
| Full agent | 20 | 20 | 19 |
| No retrieval | 20 | 19 | 17 |

The full agent additionally had one `NOT_EVALUATED` semantic
verification. The no-retrieval variant had two `NOT_EVALUATED`
verifications and one unavailable verification associated with
a missing explanation.

A `SUPPORTED` verdict is produced by the automated semantic
verifier. It is **not** proof of independent human-validated
explanation correctness.

The earlier independent fictional development review must not be
misrepresented as human evaluation of these final 20 held-out cases.

## 7. Technical Reliability

The final comparison produced 80 durable journal entries and a
completed results export.

The failure-aware report identified:

- Gemini only: 0 processing failures
- Non-agent baseline: 0 processing failures
- Full agent: 0 processing failures
- No-retrieval agent: 1 processing failure

The failure-adjusted routing accuracy equaled the raw routing
accuracy in the exported summary: 70% for Gemini-only and 25%
for each hybrid architecture.

These reported equalities should not hide the no-retrieval
processing failure or the difference between valid
human-review escalation and technical failure fallback.

The application recorded 235 Gemini request attempts across the
final experiment. This is a request-attempt count, not a count
of successful model completions or a monetary cost measurement.

## 8. Research Interpretation

### 8.1 Agent orchestration

No category-accuracy gain was observed from full agent
orchestration compared with the non-agent hybrid baseline.

The role of agents in ComplainSense is therefore better described
through their orchestration, traceability, and tool-control
capabilities than through an unobserved accuracy improvement.

This evaluation alone does not demonstrate that those capabilities
deliver improved operational outcomes.

### 8.2 Retrieval ablation

The full agent correctly classified one more category-labeled
complaint than the no-retrieval architecture. The difference
involved a missing no-retrieval prediction, not an independently
demonstrated correction attributable to retrieved evidence.

The experiment therefore provides limited support for a
retrieval-related reliability difference, not proof of a
general retrieval-driven accuracy gain.

### 8.3 Conservative routing

The hybrid architectures' safety policy prevented unsupported
automatic routing, but at the cost of escalating all complaints.

This configuration demonstrates fail-closed behavior rather than
practical automatic-routing effectiveness.

The threshold and approval settings were not selected or adjusted
using final-holdout outcomes.

### 8.4 Explanation verification

The high automated support rates show that the verifier generally
accepted the generated explanations under its own criteria.

Independent human review of the final explanations remains
necessary before making strong claims about factual
explanation quality.

## 9. Threats to Validity and Limitations

1. **Small holdout:** Only 20 cases, including 15 category-labeled
   complaints and five human-review references.
2. **Unequal classes:** Credit reporting is more frequent than
   banking and debt collection.
3. **Routing-policy asymmetry:** Hybrid automatic routing was
   disabled, while Gemini-only produced route decisions.
4. **Automated verification:** Semantic support verdicts are not
   equivalent to independent human judgments.
5. **Technical failure:** One no-retrieval case lacked a completed
   explanation and category prediction.
6. **Limited generalizability:** Results may differ for other
   complaint distributions, model versions, prompts, or API states.
7. **No holdout tuning:** The frozen final results were inspected
   only for analysis, not for model selection or threshold tuning.
8. **Request accounting:** The 235 attempts are application-level
   counts; they do not measure total tokens or monetary cost.

These limitations prevent claims of production readiness or
general architectural superiority.

## 10. Reproducibility and Artifact Provenance

Final experiment date: November 30, 2026.

Executed source revision: `3747317`.

Frozen ground truth SHA-256:

`94f2d6244cd3ea43d815ac623004ae88f668461cd079b891aba8cbaa1d866bb2`

Frozen exclusion manifest SHA-256:

`e7e9ec9e9562b7a064d50dc902f01a3188bf325c7a58a520c0be38002553dd97`

Gemini model: `gemini-3.5-flash-lite`.

Application request attempts: 235.

Private output location (on the experiment machine):

`~/.complainsense-final-experiment/runs/20261130T191604729527Z-3747317/completed_results/`

The completed output contains:

- `manifest.json` — execution metadata and artifact hashes
- `full_report.json` — complete architecture-level evaluations
- `failure_aware_summary.json` — routing and processing-failure metrics
- `explanation_evidence.json` — captured category recommendations,
  explanations, and automated semantic-verification results

The three data artifacts were verified against their manifest SHA-256
checksums.

Category recommendation results for hybrid architectures were
reconstructed from `explanation_evidence.json` and compared against
the expected categories recorded in `full_report.json`. This
reconstruction was read-only and did not trigger any inference.

The frozen dataset and private evidence files should remain outside
public version control unless their contents have been reviewed for
confidentiality and publication permission.

## 11. Conclusion

The final frozen evaluation showed that Gemini-only achieved the
highest observed category accuracy at 93.3%, compared with 80.0%
for both the non-agent and full-agent hybrids and 73.3% for the
no-retrieval architecture.

Agent orchestration did not improve category accuracy on the
tested cases, and the limited retrieval-ablation difference
was associated with a missing prediction.

The central engineering contribution of ComplainSense lies in
combining trained ML classification, retrieval, agent-controlled
workflows, evidence-linked explanations, automated verification,
and conservative routing decisions.

The system's strict escalation policy successfully prevented
automatic hybrid routing but also escalated all complaints.
Future development would require independent explanation
validation and development-set-based routing approval before
automatic routing could be assessed as an operational capability.

These findings provide an auditable academic evaluation while
remaining transparent about the system's limitations.
