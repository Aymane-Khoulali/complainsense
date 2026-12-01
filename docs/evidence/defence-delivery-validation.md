# Defence delivery validation - 30 November 2026

Authors: Aymane Khoulali and Ghizlane Chahid.

Local validation performed against the e76fd41 checkout plus new delivery files:

- Existing regression suite: 413 passed in 7.36 seconds.
- New server request boundaries: six rejection checks passed (origin, host,
  short input, oversized input, unsupported mode and malformed payload shape).
- Notebook schema and every code-cell syntax check passed.
- Browser: fictional banking input completed actual classifier and semantic
  retrieval in 6.07 seconds, with zero Gemini calls. Explanation/verification
  were correctly marked not executed in this mode.
- Full live fictional case: 10.31 seconds, five Gemini application attempts,
  agent FINISHED, downstream pipeline completed, final HUMAN_REVIEW.
- Frozen ground-truth and exclusion manifest match their recorded SHA-256 values.
- Derived confusion matrices sum to 15 and reproduce correct counts 14/12/12/11.
- Professor PDF contains six A4 pages, all rendered and visually reviewed.

No training, tuning, frozen evaluation rerun, label changes, automatic-routing
enablement or archived-result replacement was performed. Existing untracked
colab_transfer/ and tools/ were left alone. No new Git staging, commit or push
was performed; repository publication is handled by Aymane.

A fresh Google Colab run on Python 3.13.18 rendered all three figures, loaded
the saved comparison, validated the private artifacts and passed both regression
suites. The fictional full-agent example previewed a route to banking. Setup
reported dependency conflicts with preinstalled packages. The published
notebook has cleared outputs. Aggregate charts are a
transcription of the documented archived result tables, not new measurements.
The original private evidence exports remain the source of the final evaluation.

Professor-brief conflict to clarify: live jury-selected evaluation-set case versus
the instruction not to rerun frozen cases. Current rehearsal uses fictional inputs.

## LaTeX revision

Both reports were rebuilt with the locally installed TeX Live 2026 distribution,
using latexmk and pdflatex. Both identify Pr. Youness ELMARHRAOUI as supervisor.
Editable sources are in report/latex/; the report build runs no model inference.
The professor PDF remains six pages, including the architecture and three evaluation
figures. The portfolio report preserves the comprehensive text and adds the figures.
Compiled PDFs were rendered and visually checked. GitHub actions remain with Aymane.
