# Defence runbook

Aymane Khoulali & Ghizlane Chahid · UIR

## Ten minutes, live
- 0:00–3:45: Explain the hypothesis, development timeline, workflow and safeguards.
- 3:45–6:00: Run the fictional Banking preset in Full agent mode. Show the quote, verdict and local routing preview.
- 6:00–8:37: Present the original frozen comparison, denominators and retrieval ablation.
- 8:37–9:27: Present the follow-ups. Round 2 reached 12/20. The later paired study reached 18/20 vs. 12/20 on the same cases.
- 9:27–10:00: Explain the limits and move to Q&A.

The brief's rubric requests a live case selected by the jury from the evaluation set.
Project instructions prohibit rerunning the frozen experiment. Ask the instructor before
the defence whether a fictional jury-authored case is acceptable. Until clarified,
do not run frozen cases or modify the evaluation notebook to do so.

## Evidence desk rehearsal

At http://127.0.0.1:8765, select **Full agent**. Use the fictional **Banking**
preset for the local routing preview. Read the suggested category and preview
outcome together. When checks pass, the preview displays the destination.
If they fail, it displays human review and the reason. Remove the preview check
to demonstrate the conservative policy from the frozen experiment. Use the
**Ambiguous** preset if you want to show a case that may trigger retrieval. Point to the exact
complaint quote and automated verdict, then show the closest historical match if
the planner called retrieval. Open the classifier scores or execution record only
if you need more detail. Tool choices can vary from run to run.

If the full agent fails to finish or the page times out after 28 seconds, click
**Run ML-only fallback**. This uses the same complaint to show the classifier and
retrieval. The results mark explanation and verification as unavailable in this mode.

## Routing follow-ups

The original frozen evaluation remains the primary academic result. Full agent matched 5/20 final decisions with routing disabled, and Gemini-only matched 14/20. None reached 16/20 in that configuration.

- **Round 2, full-agent preview:** 12/20 on 20 new fictional cases with the 0.85 cutoff, including seven correct routes, five correct escalations and zero wrong routes. The classifier selected the right category on 14/15 in-scope cases, while eight in-scope cases went to review.
- **Paired study:** the category-and-gap rule won 26/36 vs. 22/36 on development. Its cutoffs were locked at banking 0.90, credit reporting 0.50 and debt collection 0.80, with a minimum score gap of 0.10. On the same 20 fresh cases it scored **18/20 vs. 12/20** with 13 vs. seven correct routes, five correct escalations each, zero wrong routes and zero technical failures. Both policies shared live evidence checks in the direct pipeline without agent planning or retrieval.

The 16/20 target was met within this separate synthetic test. The fictional reference labels were provisional and had no independent review. This evaluated local routing outcomes and dispatched no complaints.

## Ten-minute Q&A preparation
- Did the agent beat the baseline? No: 12/15 vs Gemini-only 14/15, same 12/15 as non-agent.
- Was the claim met? No. Correct final decisions were 14/20 for Gemini and 5/20 for each hybrid.
- Why all human review? Automatic routing and independent approval were disabled by policy.
- Does retrieval help? One extra full-agent success coincided with a missing ablation prediction;
  this does not establish a causal category-accuracy improvement.
- Are probabilities calibrated? No such claim is established here.
- Are explanations independently verified? Automated verdicts only; final-case human review is pending.
- Why 235 requests for 80 runs? Architectures perform multiple planning/explanation/verification calls;
  attempts are not successful completions, token counts, or monetary cost.
- Is retrieval evidence proof? No. Similar historical complaints provide context; original-text
  span validation and semantic checks are separate capabilities.
- Is this production ready? No: small imbalanced holdout, asymmetric routing policy,
  automated verification and one processing failure.

## Submission and rehearsal
Submit report (six pages maximum) and code 48 hours before the defence slot.
The slot is unknown; calculate the deadline once assigned. Both names must appear.
Run the notebook from a fresh Colab runtime with trusted source/runtime uploads and
Colab Secrets configured. Record runtime versions, completion, figure generation,
and one fictional live success. A fresh Colab run on Python 3.13.18 completed all four checks. Setup reported conflicts with some preinstalled package versions. Repeat the run the day before the defence.
Keep an executed private notebook for the instructor and an output-cleared public copy.
Do not claim a recording, archived result or API failure is a successful live run.
Do not publish the runtime ZIP, .env, complaint data, caches, or private evidence exports.
GitHub actions are performed by Aymane after reviewing the explicit file list.
