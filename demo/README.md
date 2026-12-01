# ComplainSense evidence desk

Authors: Aymane Khoulali and Ghizlane Chahid · UIR

From the repository root, run `.venv/bin/python -m demo.server`, then open
http://127.0.0.1:8765. Keep the service on loopback; this is a local demo, not a hosted API.

The default mode uses the existing classifier and retrieval index, without Gemini.
Full-agent mode uses the existing factory (three tool calls, one retrieval attempt),
and sends the entered complaint to Gemini. Full-agent mode enables **local
routing preview** by default. It shows the destination when the existing score,
case consistency, source quote and semantic checks all pass. Otherwise it shows
human review and the checks that did not pass. This does not dispatch complaints
or stand in for independent approval. Turn off the preview to show the original
policy decision used in the frozen experiment. ML-only mode does not run the preview.
There is no fabricated fallback. Errors are displayed as unavailable analysis.
The service does not log or save complaint text; Gemini's existing response cache is
disabled for this interface. The existing client may read the local `.env`.

Required private local artifacts: `models/classifier/logreg_tfidf.joblib`,
`models/retrieval/{cases.csv,embeddings.npy,metadata.json}` and
`data/evaluation/exclusion_manifest.csv`. Retrieval validates its recorded checksums
and the protected-ID exclusion. The encoder may need an initial network download.
Install the project's dependencies in the existing environment before running.
Use fictional cases for rehearsal. Never publish local artifacts or complaint exports.

Live full-agent execution requires GEMINI_API_KEY and a model available to your account.
Its successful execution must be rehearsed; archived metrics on the screen are fixed
historical results and are not recomputed by the interface.
