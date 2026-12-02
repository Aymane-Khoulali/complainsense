<p align="center">
  <img src="docs/assets/complainsense-thumbnail.png" alt="ComplainSense: a financial complaint is checked against its evidence, then routed or referred to a human reviewer" width="1200">
</p>

# ComplainSense

**Evidence-backed triage for consumer financial complaints.** ComplainSense recommends **banking**, **credit reporting**, or **debt collection**, points to text in the original complaint that supports the recommendation, and shows why a case should be routed or sent to human review.

**Aymane Khoulali** · **Ghizlane Chahid**<br>
Fourth-year Artificial Intelligence project at UIR · **Supervised by Pr. Youness ELMARHRAOUI**

[Live demo screenshot](#live-demo) · [Portfolio report (PDF)](report/ComplainSense-portfolio-report.pdf) · [Colab notebook](notebooks/defence/ComplainSense.ipynb) · [Experimental results](docs/final-experimental-results.md)

## Live demo

![Evidence desk showing a fictional unauthorized withdrawal, Banking as the suggested category, a Banking route preview, and a supported evidence verdict](docs/assets/evidence-desk-preview.png)

*In this live run on a fictional complaint, the agent quotes “checking account” to support the Banking recommendation. The evidence checks pass and the local preview shows **ROUTE · Banking**. The standard policy still requires human review, so no complaint is sent.*

[Run the evidence desk locally](demo/README.md)

## From complaint to decision

A single complaint can mention a bank, a collector, and a credit report. The analyst needs a defensible recommendation and a way to see why the system might hand the case back for review.

| Step | What the analyst can inspect |
| --- | --- |
| **Classify** | TF-IDF and logistic regression score the three complaint categories and surface influential terms. |
| **Retrieve** | When the agent calls retrieval, MiniLM embeddings find similar historical complaints for context. |
| **Explain** | Gemini produces a rationale and identifies supporting quotes from the current complaint. |
| **Verify** | Python checks the quotes against the source text. Gemini assesses whether the rationale is supported. |
| **Decide** | Deterministic Python rules decide whether the case is eligible for routing or requires human review. |

**Stack** · Python · scikit-learn · Sentence Transformers · Gemini · Google Colab

## What the experiments showed

### Frozen comparison

We evaluated four systems on the same **20 adjudicated complaints** drawn from the CFPB Consumer Complaint Database. **15** had a reference category and **5** required human review. The recorded run covered **80 system–case evaluations** and **235 application-level Gemini request attempts**.

| System | Correct category · 15 cases | Correct final decision · 20 cases |
| --- | ---: | ---: |
| Gemini only | **14/15 (93.3%)** | **14/20** |
| Non-agent hybrid | 12/15 (80.0%) | 5/20 |
| Full agent | 12/15 (80.0%) | 5/20 |
| Agent without retrieval | 11/15 (73.3%) | 5/20 |

Gemini-only led on category accuracy and incorrectly routed all five cases that required human review. Automatic routing was disabled for the hybrids, so they escalated all 20 cases. The original **16/20** final-decision target was missed. The no-retrieval variant had one processing failure, counted as a missing category prediction.

![Archived category accuracy for all four systems on the 15 category-labeled cases](report/figures/category_accuracy.png)

[Confusion matrices](report/figures/confusion_matrices.png) · [Routing and reliability chart](report/figures/routing_reliability.png) · [Evaluation methodology](docs/experimental-analysis-methodology.md)

### What changed in the routing follow-up

The first follow-up enabled the full agent’s **local routing preview** on 20 fictional complaints. A global **0.85** cutoff yielded **12/20** correct final decisions. Several complaints with the correct category recommendation still went to review.

In a separate study, we selected category-specific cutoffs and a minimum gap between the top two scores on **36 development cases**. The selected rule used **0.90 for banking**, **0.50 for credit reporting**, **0.80 for debt collection**, and a **0.10 score gap**. We locked it before evaluating both policies on the same **20 fresh fictional cases**, with shared evidence checks in the direct pipeline.

| Policy on the same 20 fresh cases | Correct routes | Correct reviews | Correct final decisions |
| --- | ---: | ---: | ---: |
| Global cutoff of 0.85 | 7 | 5 | 12/20 |
| Category cutoffs with a minimum score gap | **13** | 5 | **18/20** |

Both policies made zero wrong routes in this test. The fictional cases had provisional reference labels, and all routing decisions were scored locally. [Follow-up protocol and results](docs/routing-followup.md)

## Explore the project

| Start here | What you’ll find |
| --- | --- |
| [Comprehensive report](report/README.md) · [PDF](report/ComplainSense-portfolio-report.pdf) | How the system evolved, which development runs failed, and what the final comparisons support. |
| [Google Colab notebook](notebooks/defence/ComplainSense.ipynb) | Three figures reconstructed from archived aggregates, the saved follow-up comparison, and a fictional live example for authorized users. |
| [Local evidence desk](demo/README.md) | An interactive workspace for category scores, retrieval, exact quotes, verification, and routing preview. |

### Regenerate the three evaluation figures

From the repository root, in a Python environment with Matplotlib and NumPy:

```bash
python -m pip install matplotlib numpy
python report/make_figures.py
```

The script reads [saved aggregate results](report/aggregate_results.json) and writes the figures to `report/figures/`. It makes no model calls and needs no API key or private data. The full live demo requires trusted private runtime artifacts and a Gemini key for full-agent mode. [Local setup](demo/README.md)
