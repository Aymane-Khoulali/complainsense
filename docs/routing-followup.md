# Routing follow-up experiments

## Routing follow-ups

The original frozen evaluation remains the primary academic result. Full agent matched 5/20 final decisions with routing disabled, and Gemini-only matched 14/20. None reached 16/20 in that configuration.

- **Round 2, full-agent preview:** 12/20 on 20 new fictional cases with the 0.85 cutoff, including seven correct routes, five correct escalations and zero wrong routes. The classifier selected the right category on 14/15 in-scope cases, while eight in-scope cases went to review.
- **Paired study:** the category-and-gap rule won 26/36 vs. 22/36 on development. Its cutoffs were locked at banking 0.90, credit reporting 0.50 and debt collection 0.80, with a minimum score gap of 0.10. On the same 20 fresh cases it scored **18/20 vs. 12/20** with 13 vs. seven correct routes, five correct escalations each, zero wrong routes and zero technical failures. Both policies shared live evidence checks in the direct pipeline without agent planning or retrieval.

The 16/20 target was met within this separate synthetic test. The fictional reference labels were provisional and had no independent review. This evaluated local routing outcomes and dispatched no complaints.
