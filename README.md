# ComplainSense

**Intelligent Consumer Complaint Analysis and Routing System**

Artificial Intelligence Course Project — 4th Year, UIR

**Supervisor:** Pr. Youness ELMARHRAOUI

## Team

- **Aymane Khoulali** — Technical Lead, Infrastructure, Data Engineering, Classification, Retrieval, and Integration
- **Ghizlane Chahid** — LLM Engineering, Evidence Verification, Routing, and Evaluation

Both members collaborate on evaluation annotations, documentation, testing, and the final defence.

## Overview

ComplainSense is an AI-assisted system that analyzes consumer financial complaints and recommends appropriate routing decisions.

The system combines traditional machine learning, semantic retrieval, and a large language model to produce explainable recommendations.

It is a decision-support prototype, not an autonomous financial complaint resolution system.

## Dataset

Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database.

https://www.consumerfinance.gov/data-research/consumer-complaints/

Target categories:
- Credit reporting
- Debt collection
- Checking or savings accounts

Ambiguous and out-of-scope complaints are candidates for human review.

## Architecture

1. Logistic Regression — complaint classification
2. Sentence-Transformer — similar complaint retrieval
3. Gemini — grounded complaint analysis
4. Evidence verification — supporting evidence checks
5. Routing — classification or human escalation

## Scientific Hypothesis

On 20 predefined evaluation complaints, ComplainSense will correctly classify or appropriately escalate at least 16 cases (80%).

This is a hypothesis, not an achieved result.

## Evaluation

- 20 manually reviewed cases, frozen before full-system testing
- Gemini-only baseline
- Full ComplainSense pipeline
- Retrieval ablation
- Primary metric: correct routing/escalation decisions
- Secondary metrics: macro-F1, escalation recall, and explanation grounding

Negative results and limitations will be reported honestly.

## Development

- Python 3.12
- Google Colab
- scikit-learn
- Sentence-Transformers
- Gemini API
- Git and GitHub

The final notebook must execute from top to bottom in a clean Google Colab runtime.

## Status

Frozen four-way evaluation and comprehensive report completed.
Local defence demo, three aggregate evaluation figures, and a Colab notebook are available.
A fresh Google Colab run completed all cells on Python 3.13.18. Setup reported package-version conflicts with preinstalled libraries.

- [Comprehensive portfolio report](report/README.md)
- [LaTeX report sources](report/latex/README.md)
- [Portfolio PDF](report/ComplainSense-portfolio-report.pdf)
- [Colab notebook](notebooks/defence/ComplainSense.ipynb)
- [Local evidence desk](demo/README.md)
- [Routing follow-up experiments](docs/routing-followup.md)
- [Defence runbook](docs/defence-runbook.md)

## Security

Never commit API keys, local environment files, or sensitive data.
